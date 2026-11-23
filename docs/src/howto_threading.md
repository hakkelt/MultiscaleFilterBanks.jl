```@meta
CurrentModule = MultiscaleFilterBanks
```

# [Thread a transform](@id howto-threading)

The outputs of a filter bank are independent, so a transform can compute them
in parallel. This package provides the threaded loop that the downstream
transforms use. Start Julia with several threads (`julia --threads=auto`).
This page was built with `Threads.nthreads() = $(Threads.nthreads())`.

```@example threading
using MultiscaleFilterBanks: foreach_chunk, chunked_sum!, n_tasks, loop_threaded, with_fftw_threads
using FFTW, NestedThreading
Threads.nthreads()
```

## Split a loop into chunks

[`foreach_chunk`](@ref)`(f, n, nt; threaded)` splits `1:n` into `nt`
contiguous chunks and calls `f(range, t)` for each, in parallel. Give each
task its own buffers and index them by the chunk number `t`, not by thread id;
then no locks are needed. [`n_tasks`](@ref) gives a sensible `nt`: one per
thread for host arrays, one for device arrays, at most `n`.

The FFT plans run inside the threaded loop, so make them single-threaded with
[`with_fftw_threads`](@ref). Unlike `FFTW.set_num_threads`, it restores
FFTW's thread count afterwards.

```@example threading
stack = randn(64, 64, 20)
out = similar(stack)
nt = n_tasks(stack, size(stack, 3))
plan = with_fftw_threads(1) do
    plan_fft(zeros(ComplexF64, 64, 64))
end
buffers = [zeros(ComplexF64, 64, 64) for _ in 1:nt]

threaded = loop_threaded(true)
foreach_chunk(size(stack, 3), nt; threaded) do range, t
    buf = buffers[t]
    for k in range
        buf .= view(stack, :, :, k)
        out[:, :, k] .= abs.(plan * buf)
    end
end
out[:, :, 7] ≈ abs.(fft(stack[:, :, 7]))
```

An exception thrown by `f` is rethrown once every chunk has finished.
`foreach_chunk` may be called from inside a caller's own threaded loop.

## Respect the caller's thread budget

[`loop_threaded`](@ref)`(threaded)` returns `false` when an enclosing
NestedThreading.jl scope has limited this package to one thread, for example
when the caller already runs one transform per thread. Read it once at the start
of a transform call and pass the result to every loop of the call:

```@example threading
NestedThreading.with_threads_disabled() do
    loop_threaded(true)
end
```

The transforms built on this package take a `threaded` keyword and pass it
through `loop_threaded`.

## Sum over chunks

[`chunked_sum!`](@ref) runs a sum the same way: the first task adds into the
result, the others into zeroed partial arrays, which are then added to the
result ([`add_partials!`](@ref)). One partial per extra task:

```@example threading
acc = zeros(64, 64)
partials = [zeros(64, 64) for _ in 2:nt]
chunked_sum!(acc, partials, size(stack, 3); threaded) do a, range, t
    for k in range
        a .+= view(stack, :, :, k) .^ 2
    end
end
acc ≈ dropdims(sum(stack .^ 2; dims = 3); dims = 3)
```

## The engine

[`mask_bank_forward!`](@ref) and [`mask_bank_inverse!`](@ref) thread over
their outputs this way unless called with `threaded = false`. The
`tasks` keyword of [`MaskBankEngine`](@ref) caps the number of tasks, and with
it the number of per-task FFT buffers the engine allocates.
