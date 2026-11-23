# ── Task partitioning ───────────────────────────────────────────────────────────

# Tasks a loop over independent FFTs can split into: one per thread on the host,
# one on a device (whose FFTs are already parallel).
_n_fft_tasks(::Array) = Threads.nthreads()
_n_fft_tasks(::AbstractArray) = 1

# Items of the `t`-th of `nt` contiguous, balanced chunks of `1:n`.
_chunk(n::Int, nt::Int, t::Int) = (div((t - 1) * n, nt) + 1):div(t * n, nt)

"""
    even_chunks(n::Integer, k::Integer) -> Vector{UnitRange{Int}}

Split `1:n` into the fewest contiguous ranges of at most `k` items each, with
lengths that differ by at most one; empty when `n == 0`.  `k` is clamped to
`1:n`; `n` must be nonnegative.

Batched FFT paths use this to cut a stack of `n` outputs into chunks whose
largest member sets the size of the batched plan.

```jldoctest
julia> using MultiscaleFilterBanks: even_chunks

julia> even_chunks(10, 4)
3-element Vector{UnitRange{Int64}}:
 1:3
 4:6
 7:10
```
"""
function even_chunks(n::Integer, k::Integer)
    n, k = Int(n), Int(k)
    n >= 0 || throw(ArgumentError("even_chunks: n must be ≥ 0, got $(n)"))
    n == 0 && return UnitRange{Int}[]
    nc = cld(n, clamp(k, 1, n))
    return [_chunk(n, nc, q) for q in 1:nc]
end

"""
    leading_slices(A::AbstractArray, l::Integer) -> SubArray

A view of the first `l` slices of `A` along its last axis.  Batched FFT plans
made for a chunk of `l` outputs run on this view of a stack sized for the
largest chunk.
"""
function leading_slices(A::AbstractArray, l::Integer)
    ax = axes(A, ndims(A))
    return selectdim(A, ndims(A), first(ax):(first(ax) + Int(l) - 1))
end

# Measured on an A100: at 256² one chunk of all 61 of Shearlets' band-limited
# subbands is 9–13× faster than one subband at a time, at 512² and 64³ chunks of
# about 16 are 3–4× faster, and at 1024² and 96³ chunks of 3–4 are 1.3–1.6×
# faster; larger chunks gain little and cost memory.
"""
    DEFAULT_CHUNK_SAMPLES

The default number of spectrum samples a device transform batched over a stack
of outputs holds per stack: the `chunk_samples` default of
[`MaskBankEngine`](@ref).  Downstream engines with their own batching divide it
by the samples per output to pick a chunk length.
"""
const DEFAULT_CHUNK_SAMPLES = 2^21

"""
    n_tasks(X::AbstractArray, n::Integer) -> Int

The number of tasks a loop over `n` independent FFTs on arrays like `X` splits
into: one per Julia thread for an `Array`, one for any other array type (a device
array, whose FFTs are already parallel), and never more than `n`.  Allocate one
set of per-task buffers for each.
"""
n_tasks(X::AbstractArray, n::Integer) = max(1, min(_n_fft_tasks(X), Int(n)))

"""
    foreach_chunk(f, n::Integer, nt::Integer; threaded::Bool = true) -> nothing

The threaded loop over independent work items, such as the FFTs of a filter
bank's subbands.  Calls `f(range, t)` for each of `nt` contiguous, balanced chunks
of `1:n` in parallel when `threaded` and `nt > 1`, otherwise `f(1:n, 1)` once.  Index per-task
buffers by the chunk number `t`, never by thread id: they then need no locks and
the tasks may migrate.  An exception thrown by `f` is rethrown after all chunks
finish.  Call it with `threaded = loop_threaded(...)` (see [`loop_threaded`](@ref)).
It may be called from a task of a caller's own threaded loop.  FFT plans run in
`f` must be single-threaded ([`with_fftw_threads`](@ref)).
Polyester's workers may go on spinning on Julia's threads after it returns, which
delays a garbage collection; a threaded call that ends with this loop should end
with `NestedThreading.quiesce_foreign_pools()`, as the engine's calls do.
"""
function foreach_chunk end

# Splitting the FFTs scales better than FFTW's own threads at these sizes.
#
# Polyester's `@batch` starts tasks faster than `Threads.@threads`, but its
# workers are pinned to threads 2…nthreads(): called from inside a caller's own
# threaded loop it is orders of magnitude slower, and a busy second interactive
# thread stalls it.  So `@batch` runs only where `_batch_safe()`, `@threads`
# everywhere else.
#
# An exception escaping a `@batch` body leaves Polyester's workers unusable (every
# later `@batch` in the process silently runs serially), so the body catches it
# and the first one is rethrown once all tasks are done.
function foreach_chunk(f::F, n::Integer, nt::Integer; threaded::Bool = true) where {F}
    n, nt = Int(n), Int(nt)
    if threaded && nt > 1
        failed = Ref{Any}(nothing)
        if _batch_safe()
            @batch for t in 1:nt
                _guarded_chunk(f, failed, n, nt, t)
            end
        else
            Threads.@threads :dynamic for t in 1:nt
                _guarded_chunk(f, failed, n, nt, t)
            end
        end
        # Either way the caller sees the task's own exception, not a wrapper.
        failed[] === nothing || throw(failed[])
    else
        f(1:n, 1)
    end
    return nothing
end

# Thread budget of these loops, registered with NestedThreading as the counted
# pool `:multiscalefilterbanks` (`__init__`).  A caller's `@budgeted_threads` loop
# or `with_threads_disabled` scope lowers it to 1 and the loops run serially,
# the fastest option when nested.  A transform reads it once per call
# (`loop_threaded`), so a budget changing mid-call cannot split the call.
const _LOOP_THREADS = Threads.Atomic{Int}(1)

_get_loop_threads() = _LOOP_THREADS[]
_set_loop_threads(n::Integer) = (_LOOP_THREADS[] = max(1, Int(n)); nothing)

_register_loop_pool() = NestedThreading.register_pool!(
    :multiscalefilterbanks; get = _get_loop_threads, set = _set_loop_threads
)

"""
    loop_threaded(threaded::Bool) -> Bool

Whether a call that asked to thread may: `threaded`, and no enclosing
NestedThreading.jl restriction (a caller's `@budgeted_threads` loop or
`with_threads_disabled` scope) has lowered this package's thread budget to one.
Read it once per transform call and pass the answer to every loop of the call.
"""
loop_threaded(threaded::Bool) = threaded && _LOOP_THREADS[] > 1

# Whether `@batch` may run: the caller is on the interactive pool (the main task
# from Julia 1.12, not a task of a caller's threaded loop) and that pool has one
# thread, so Polyester's workers (threads 2…nthreads()) are all default threads.
_batch_safe() = Threads.nthreads(:interactive) == 1 && Threads.threadpool() === :interactive

# Chunk `t`, recording the first exception in `failed` instead of letting it reach
# Polyester.  (A function of its own: `@batch` mis-captures a `catch` variable.)
function _guarded_chunk(f::F, failed::Ref{Any}, n::Int, nt::Int, t::Int) where {F}
    try
        f(_chunk(n, nt, t), t)
    catch err
        @lock _CHUNK_ERROR_LOCK (failed[] === nothing && (failed[] = err))
    end
    return nothing
end

const _CHUNK_ERROR_LOCK = ReentrantLock()

# Polyester's workers spin on Julia's threads for milliseconds after a `@batch`
# loop ends, and a garbage collection cannot start until every thread reaches a
# safepoint, which a spinning worker never does.  A threaded transform parks them
# once, at its end: the loops inside one call still find the workers awake, and a
# collection triggered by the caller's next allocation does not wait.
_park_workers(threaded::Bool) = (threaded && NestedThreading.quiesce_foreign_pools(); nothing)

"""
    chunked_sum!(f, acc, partials, n::Integer; threaded::Bool = true) -> acc

A sum over `1:n` split like [`foreach_chunk`](@ref) into `length(partials) + 1`
tasks: `f(a, range, t)` adds the terms of its chunk into `a`, which is `acc` for
the first task and the zeroed `partials[t - 1]` for the others.  The partials are
then added into `acc` ([`add_partials!`](@ref)) on the same number of tasks, so
`length(partials) + 1` bounds the tasks of the whole call.  With `threaded = false`
`f(acc, 1:n, 1)` runs once and the partials are not touched.
"""
function chunked_sum!(f::F, acc::AbstractArray, partials::AbstractVector, n::Integer; threaded::Bool = true) where {F}
    nt = length(partials) + 1
    foreach_chunk(n, nt; threaded) do range, t
        a = t == 1 ? acc : fill!(partials[t - 1], zero(eltype(acc)))
        f(a, range, t)
    end
    threaded && nt > 1 && add_partials!(acc, partials; tasks = nt)
    return acc
end

"""
    add_partials!(acc, partials; threaded::Bool = true, tasks::Integer = Threads.nthreads()) -> acc

`acc .+= sum(partials)`; every partial must have the size of `acc` (a
`DimensionMismatch` otherwise, checked for host arrays).  For host arrays each task takes a contiguous slice
of `acc` and adds every partial into it one cache-sized block at a time, so `acc`
is read and written once, on at most `tasks` tasks (`tasks ≥ 1`); `threaded = false`
keeps it on one task.  Other arrays add one partial at a time by broadcast.
"""
function add_partials!(acc::AbstractArray, partials::AbstractVector; threaded::Bool = true, tasks::Integer = Threads.nthreads())
    tasks >= 1 || throw(ArgumentError("add_partials!: tasks must be ≥ 1, got $(tasks)"))
    return _add_partials!(acc, partials, threaded, Int(tasks))
end

_add_partials!(acc::AbstractArray, partials::AbstractVector, ::Bool, ::Int) = (foreach(a -> (acc .+= a), partials); acc)

function _add_partials!(acc::Array, partials::AbstractVector{<:Array}, threaded::Bool, tasks::Int)
    isempty(partials) && return acc
    # The loop below indexes the partials by acc's indices without bounds checks.
    for a in partials
        size(a) == size(acc) ||
            throw(DimensionMismatch("add_partials!: a partial of size $(size(a)) does not match acc of size $(size(acc))"))
    end
    n = length(acc)
    nt = threaded ? max(1, min(tasks, Threads.nthreads(), n >> 13)) : 1
    foreach_chunk(n, nt; threaded) do range, _
        for lo in first(range):_ADD_BLOCK:last(range)
            block = lo:min(lo + _ADD_BLOCK - 1, last(range))
            for a in partials
                @inbounds @simd for i in block
                    acc[i] += a[i]
                end
            end
        end
    end
    return acc
end

const _ADD_BLOCK = 2048

# ── FFTW thread budget ──────────────────────────────────────────────────────────

"""
    with_fftw_threads(f, n::Integer)

Run `f()`, which makes FFTW plans, with FFTW on `n` threads, and return its
result; a plan keeps the thread count it was made with.  Unlike
`FFTW.set_num_threads`, it restores the caller's count afterwards and lets an
enclosing NestedThreading.jl restriction win, so plans made inside a caller's
threaded loop do not oversubscribe it.  Without FFTW loaded it just runs `f()`.
"""
function with_fftw_threads end

# `with_thread_limit` infers as `Any`, so the result goes through a `Ref` typed
# by `f`'s inferred return type to keep the plans typed downstream.
function with_fftw_threads(f::F, n::Integer) where {F}
    out = Ref{Base.promote_op(f)}()
    NestedThreading.with_thread_limit(n; only = (:fftw,)) do
        out[] = f()
        nothing
    end
    return out[]
end
