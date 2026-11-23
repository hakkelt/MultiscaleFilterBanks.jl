# The mask-bank engine: a nonsubsampled pyramid followed by nonsubsampled
# directional banks, run as pointwise products on the DFT grid of the input, in
# any dimension.  With X the input spectrum,
#
#     subband = ifft(bank.ana[k] · (pyramid_ana[g] · X)),    lowpass = ifft(coarse_ana · X),
#
# and the synthesis is
#
#     X = Σ_g pyramid_syn[g] · (Σ_k bank.syn[k] · fft(subband)) + coarse_syn · fft(lowpass).
#
# The items of one pyramid mask g are consecutive, so the bandpass spectrum
# pyramid_ana[g] · X is formed once per group, and the synthesis applies
# pyramid_syn[g] once to the group's directional sum.  Both loops run in the
# threaded chunks of `threading.jl`.  A chunk that starts inside a group forms
# that group's bandpass again, so the result does not depend on the chunking.
#
# Every mask goes through `mask_apply!` / `mask_accumulate!` (`masks.jl`), so the
# pyramid, coarse and bank masks may each be dense, sparse or a product.  An
# optional post-factor multiplies the synthesis sum once before its inverse FFT
# (the normalization of a dual frame).
#
# The 1/N of the inverse FFT can ride on the bandpass and lowpass products
# (`pbwd`, `scale`): a normalized inverse plan scales in a pass of its own, which
# on a device is a kernel per subband.  The synthesis takes it in its
# post-factor, or else in each term of its sum, where those masks have the
# scaled methods (`mask_scale!(A, M, s)`, `mask_accumulate!(A, M, F, s)`).
#
# On a device the loop over outputs is bound by launches: a subband is two small
# kernels and one FFT too small to fill the device.  An engine built with a
# `planner` runs its analysis in chunks instead (`_MaskBankBatch`): the bank masks
# of a chunk's outputs are consecutive columns of one stack, so one product
# kernel forms all their spectra and one batched FFT transforms them, straight
# into the coefficients when the container stores the chunk's subbands as one
# array (`mask_bank_storage`).  With a `forward_planner` too, the synthesis runs in
# the same chunks: one batched FFT of a chunk's outputs and one broadcast that
# masks and sums their spectra.
#
# The bank paths are broadcasts and FFTs only and allocate nothing on the
# device, which CUDA graph capture of a transform built on the engine relies on.
# A downstream package supplies the plans, the masks and `mask_bank_subband`
# methods for its coefficient container.

"""
    MaskItem(index::NTuple{N, Int}, pyramid::Int, bank::Int, channel::Int)

One output of a [`MaskBankEngine`](@ref): where it sits in the coefficient
container (`index`, passed to [`mask_bank_subband`](@ref)), the pyramid mask that
feeds it (or, in an engine without pyramid analysis masks, the group whose
synthesis mask it shares), and the bank and channel that split that mask.
"""
struct MaskItem{N}
    index::NTuple{N, Int}
    pyramid::Int
    bank::Int
    channel::Int
end

"""
    MaskBank(ana, syn = ana)

A nonsubsampled directional bank of a [`MaskBankEngine`](@ref): the analysis
masks `ana[k]` and synthesis masks `syn[k]` of its channels, as vectors of
equal length.  Each mask is a dense array on the engine's grid, a
[`SparseMask`](@ref), a [`ProductMask`](@ref) or any mask kind with
[`mask_apply!`](@ref) and [`mask_accumulate!`](@ref) methods.  The engine
keeps the vectors (not copies) and may replace dense masks in them by views of
its stacks.  Pyramid masks are given as a `MaskBank` too, one channel per
pyramid bandpass.
"""
struct MaskBank{A <: AbstractVector, S <: AbstractVector}
    ana::A
    syn::S
    function MaskBank{A, S}(ana, syn) where {A <: AbstractVector, S <: AbstractVector}
        length(ana) == length(syn) ||
            throw(DimensionMismatch("a MaskBank needs a synthesis mask per analysis mask: $(length(ana)) and $(length(syn))"))
        return new{A, S}(ana, syn)
    end
end

MaskBank(ana::AbstractVector, syn::AbstractVector) = MaskBank{typeof(ana), typeof(syn)}(ana, syn)
MaskBank(ana::AbstractVector) = MaskBank(ana, ana)

Base.length(b::MaskBank) = length(b.ana)

"""
    MaskBankEngine(banks, items, X; pfwd, pinv, pyramid, groups, lowpass, post,
        split_complex, pbwd, scale, planner, forward_planner, output,
        chunk_samples, tasks)

The precomputed masks, FFT plans and buffers of a nonsubsampled pyramid followed by
nonsubsampled directional banks, all on one DFT grid (the `rfft` half-space for
real data), in any dimension.

- `banks`: the directional banks, a vector of [`MaskBank`](@ref)s.
- `items`: every output as a [`MaskItem`](@ref), in ascending order of pyramid
  mask (or group), so the items of one pyramid mask are consecutive.
- `X`: the spectrum buffer.
- `pfwd`, `pinv` (required): single-threaded plans from data to spectrum and back.
- `pyramid`: a [`MaskBank`](@ref) of the analysis and synthesis masks of the
  pyramid bandpasses, channel `g` for the items whose `pyramid` is `g`; or
  `nothing` (the default): the bank masks then apply to the input spectrum
  itself, each output with one analysis mask.
- `groups`: without `pyramid`, a vector of synthesis masks, one per group of
  items (their `pyramid` numbers), each applied once to its group's sum; or
  `nothing` (the default): every output adds into the synthesis sum directly.
  A group (or pyramid mask) whose outputs all have the bank synthesis mask
  [`IdentityMask`](@ref)`()` is summed in space and costs one FFT per task
  instead of one per output (on the one-output-at-a-time paths).
- `lowpass`: the analysis and synthesis masks `(ana, syn)` of the lowpass, or
  `nothing` (the default) for an engine without a lowpass, which then never
  reads `mask_bank_coarse`.

Each mask is a dense array with the axes of `X`, a [`SparseMask`](@ref), a
[`ProductMask`](@ref), or any mask kind with [`mask_apply!`](@ref) and
[`mask_accumulate!`](@ref) methods; the constructor checks that every mask fits
the grid of `X`, and that the items name existing pyramid masks, banks and
channels.  The data and every output the engine reads or writes must be indexed
from 1 (an `ArgumentError` otherwise): the plans and the buffers are, so an
array with offset axes is rejected rather than read as if it were 1-based.

With `X̂` the input spectrum, output `(g, b, k)` is
`ifft(banks[b].ana[k] · pyramid.ana[g] · X̂)` and the lowpass is
`ifft(lowpass[1] · X̂)`; the synthesis sums the outputs back with the `syn` masks.
[`mask_bank_forward!`](@ref) and [`mask_bank_inverse!`](@ref) run the engine.
An engine's buffers serve one call at a time: tasks that run transforms
concurrently need an engine each.  The constructor allocates one FFT buffer per task: [`n_tasks`](@ref) tasks, or
at most `tasks` when that keyword is given, which bounds the buffers' memory
(and the threads a call uses) on a machine with many threads.

Other keywords:
- `split_complex`: `true` for complex data with plans of real data
  (`plan_rfft`, …): the real and imaginary parts run as two real channels, so
  the masks live on the half spectrum and the transform is exactly
  real-linear, `T(a + ib) == T(a) + i·T(b)` bit for bit with an engine of the
  same plans.  The engine then holds a real buffer like the data per task, and
  its outputs and lowpass are complex arrays.  Without `pyramid`, the
  analysis forms both channels' spectra first and writes each output once
  from both channels, and the synthesis reads each output once into both
  channels' sums (except the chunked synthesis, which runs the channels one
  after the other); that engine holds a second spectrum, a second real buffer
  and partial sum per task (and group buffer, with `groups`).  With `pyramid`
  the threaded paths run the channels one after the other, and the streaming
  paths both channels of an output together, with a second spectrum, group
  buffer and real buffer: those of task 2 when the engine has two tasks or
  more, else three more arrays.  The chunked paths plan from stacks of real
  outputs.
- `chunk_samples`: with `planner`, the most spectrum samples in a chunk of outputs
  (default [`DEFAULT_CHUNK_SAMPLES`](@ref)).
- `post`: a mask with a [`mask_scale!`](@ref) method (dense, [`SparseMask`](@ref),
  [`ProductMask`](@ref) or [`IdentityMask`](@ref)) multiplying the synthesis sum
  before its inverse FFT, or `nothing` (the default) for none.  With analysis
  masks `Aᵢ` and synthesis masks `Aᵢ`, `post = 1 / Σᵢ Aᵢ²` makes the
  synthesis invert the analysis (the canonical dual frame).
- `pbwd`, `scale`: an unnormalized inverse plan (`plan_brfft`, `plan_bfft`) and
  its normalization `1 / N` (`N` the number of data samples; `scale` is valid
  only with `pbwd`); the analysis then
  folds `scale` into its masked products instead of calling `pinv`, which saves
  a pass per output.  The synthesis folds it into the post-factor, or without
  one into every mask whose terms add to its sum (the bank synthesis masks,
  or with `pyramid` or `groups` the group synthesis masks, and the lowpass
  synthesis mask), and ends with `pbwd`, when each of those masks has the
  method with a scale ([`mask_scale!`](@ref), [`mask_accumulate!`](@ref));
  else it ends with `pinv`.
- `planner`, `output`: analysis in chunks of outputs, for devices (needs `pbwd`).
  `planner(B, R)` returns the unnormalized plan `pbwd` would be for a stack `B`
  of spectra like `X` to a stack `R` of outputs like the array `output`, both
  with the chunk's outputs along a trailing axis.  The plan is also applied to
  slices of `mask_bank_storage(coeffs)`, which need not share `R`'s memory
  alignment (with FFTW, plan with `FFTW.UNALIGNED`).  A chunk is at most
  `chunk_samples` spectrum samples, outputs of one pyramid mask whose masks are
  of one kind: dense masks stacked consecutively (one broadcast per chunk),
  [`SparseMask`](@ref)s (one gather per chunk), or others (one product per
  output).  The engine stacks the distinct dense masks of the banks once and,
  where the array type allows, replaces the banks' masks with views of the
  stack, so they take no more memory.  A planner returns `nothing` for arrays
  without batched plans; the engine then runs one output at a time, as it does
  when a pyramid analysis mask is not a dense array.
- `forward_planner`: with `planner`, the synthesis in chunks too.
  `forward_planner(R, B)` returns the forward plan `pfwd` would be from a stack
  `R` of outputs to a stack `B` of spectra (also applied to slices of
  `mask_bank_storage(coeffs)`).  The chunk's spectra are masked and summed in
  one broadcast (dense masks), a scatter-add per layer of distinct grid points
  (sparse masks) or a product per output; none allocates.  The engine stacks
  dense synthesis masks with the analysis masks.  [`mask_bank_tune`](@ref)
  measures the best chunk length on the device.
  Leave `planner` unset for host arrays, where the threaded loop over outputs
  is faster.

# Examples
A one-dimensional engine for real data of length 8, on the half spectrum of
`rfft`: one directional bank with a single channel and a lowpass whose squared
masks sum to one, so the synthesis returns the input.  The coefficient container
is any type with a [`mask_bank_subband`](@ref) method; the lowpass is its
`coarse` field.

```jldoctest
julia> using MultiscaleFilterBanks: MaskBankEngine, MaskBank, MaskItem, mask_bank_forward!, mask_bank_inverse!

julia> using FFTW

julia> struct Bands
           band::Vector{Float64}
           coarse::Vector{Float64}
       end

julia> MultiscaleFilterBanks.mask_bank_subband(c::Bands, index) = c.band;

julia> x = Float64.(1:8); X = zeros(ComplexF64, 5);

julia> θ = [π / 2 * (k - 1) / 4 for k in 1:5];

julia> engine = MaskBankEngine(
           [MaskBank([sin.(θ)])], [MaskItem((1,), 1, 1, 1)], X;
           pfwd = plan_rfft(x), pinv = plan_irfft(X, 8), lowpass = (cos.(θ), cos.(θ)),
       );

julia> coeffs = Bands(zeros(8), zeros(8));

julia> mask_bank_forward!(coeffs, x, engine);

julia> y = mask_bank_inverse!(zeros(8), coeffs, engine);

julia> y ≈ x
true
```
"""
struct MaskBankEngine{C <: AbstractArray, GA, GS, KA, KS, B, N, P, Q, R, S <: Real, SB <: Ref{S}, PO, RB, X2T, RB2, SP, SBT, TU, BT}
    pyramid_ana::GA             # pyramid masks, input spectrum → bandpass g, or `nothing`
    pyramid_syn::GS             # group synthesis masks, or `nothing`
    coarse_ana::KA              # input spectrum → lowpass, or `nothing`
    coarse_syn::KS
    banks::Vector{B}            # `MaskBank`s (shared between groups where equal)
    items::Vector{MaskItem{N}}  # grouped by pyramid mask
    X::C                        # input spectrum / synthesis accumulator
    buffers::Vector{C}          # per task: FFT buffer (consumed by the inverse FFT)
    groups::Vector{C}           # per task: bandpass spectrum / directional sum of a group
    partials::Vector{C}         # per task ≥ 2: partial synthesis sum
    pfwd::P                     # single-threaded plans between data and spectrum
    pinv::Q
    pbwd::R                     # the analysis' inverse plan, normalized by `scale`
    scale::S
    sbox::SB                    # `scale`, boxed once (a `Ref`)
    fold::Bool                  # the synthesis folds `scale` into its masks and ends with `pbwd`
    post::PO                    # post-factor of the synthesis sum, or `nothing`
    rbufs::RB                   # per task: a real array like the data, or `nothing` (one channel)
    X2::X2T                     # split-complex engines: channel 2's spectrum,
    rbufs2::RB2                 # and per task (one task with pyramid analysis masks) a second real array; else `nothing`
    partials2::Vector{C}        # flat split-complex engines: per task ≥ 2, channel 2's partial synthesis sum;
    groups2::Vector{C}          # split-complex engines with group synthesis masks: per task (as `rbufs2`) channel 2's group sum
    space::SP                   # per group: whether its outputs are summed in space (`IdentityMask`), or `nothing`
    sbufs::SBT                  # one-channel engines with such groups: per task an array like the plan's input; else empty
    tuning::TU                  # (planner, forward_planner, output) of the chunked paths, or `nothing`
    batch::BT                   # `_MaskBankBatch`: the analysis in chunks, or `nothing`
    schunks::Vector{UnitRange{Int}}  # when every group is summed in space: the synthesis' chunks of items, each in one group; else empty
end

# Constant propagation of `split_complex` (and of the keywords' types) makes the
# engine's type inferable for callers that pass it as a constant.
Base.@constprop :aggressive function MaskBankEngine(
        banks::AbstractVector{<:MaskBank}, items::AbstractVector{MaskItem{N}}, X::C;
        pfwd, pinv, pyramid::Union{MaskBank, Nothing} = nothing, groups::Union{AbstractVector, Nothing} = nothing,
        lowpass::Union{Tuple{Any, Any}, Nothing} = nothing, post = nothing, split_complex::Bool = false,
        pbwd = nothing, scale::Real = 1, planner = nothing, forward_planner = nothing,
        output::Union{AbstractArray, Nothing} = nothing, chunk_samples::Integer = DEFAULT_CHUNK_SAMPLES,
        tasks::Union{Integer, Nothing} = nothing
    ) where {C <: AbstractArray, N}
    _check_engine_options(X, tasks, pyramid, groups, post, pbwd, scale, planner, output)
    pyramid_ana = pyramid === nothing ? nothing : pyramid.ana
    pyramid_syn = pyramid === nothing ? groups : pyramid.syn
    coarse_ana, coarse_syn = something(lowpass, (nothing, nothing))
    banks = collect(banks)
    items = convert(Vector{MaskItem{N}}, items)
    _check_items(items, pyramid_ana, pyramid_syn, banks)
    _check_masks_fit(X, pyramid_ana, pyramid_syn, lowpass, banks)
    s = real(eltype(X))(scale)
    fold = pbwd !== nothing && _folds_scale(X, s, post, pyramid_syn, coarse_syn, banks)
    nt = tasks === nothing ? n_tasks(X, length(items)) : min(Int(tasks), n_tasks(X, length(items)))
    chunked = planner !== nothing
    # Group buffers: read by the pyramid analysis, the group synthesis and the
    # chunked paths only.
    grouped = pyramid_ana !== nothing || pyramid_syn !== nothing || chunked
    gbufs = C[similar(X) for _ in 1:(grouped ? nt : 0)]
    partials = C[similar(X) for _ in 2:nt]
    rbuf() = similar(X, real(eltype(X)), size(pfwd))
    rbufs = split_complex ? [rbuf() for _ in 1:nt] : nothing
    both = split_complex && pyramid_ana === nothing
    space = _space_groups(items, pyramid_syn, banks)
    spaced = space !== nothing && any(space)
    tuning = chunked ? (planner, forward_planner, output) : nothing
    X2, rbufs2, groups2 = _split_buffers(X, partials, gbufs, rbufs, rbuf, nt, split_complex, both, pyramid_syn !== nothing)
    batch = chunked ? _mask_bank_batch(banks, pyramid_ana, items, X, gbufs[1], output, planner, forward_planner, Int(chunk_samples); split = split_complex, X2) : nothing
    return MaskBankEngine(
        pyramid_ana, pyramid_syn, coarse_ana, coarse_syn, banks, items, X,
        C[similar(X) for _ in 1:nt], gbufs, partials,
        pfwd, pinv, something(pbwd, pinv), s, Ref(s), fold, post, rbufs,
        X2, rbufs2, C[similar(X) for _ in 2:(both ? nt : 1)], groups2,
        space, [similar(X, _input_eltype(pfwd, X), size(pfwd)) for _ in 1:(spaced && !split_complex ? nt : 0)], tuning, batch,
        spaced && all(space) ? _synthesis_chunks(items, nt) : UnitRange{Int}[]
    )
end

function _check_engine_options(X, tasks, pyramid, groups, post, pbwd, scale, planner, output)
    tasks === nothing || tasks >= 1 || throw(ArgumentError("tasks must be ≥ 1, got $(tasks)"))
    pyramid === nothing || groups === nothing ||
        throw(ArgumentError("give `pyramid` or `groups`, not both: the pyramid's synthesis masks are the groups' masks"))
    post === nothing || (_fits_grid(post, X) && applicable(mask_scale!, X, post)) ||
        throw(ArgumentError("the post-factor must be a mask with a mask_scale! method on the grid of size $(size(X))"))
    pbwd === nothing && scale != 1 &&
        throw(ArgumentError("`scale` applies only with `pbwd` (the synthesis' unnormalized inverse FFT); got scale = $(scale) without it"))
    planner === nothing || (pbwd !== nothing && output !== nothing) ||
        throw(ArgumentError("an engine with a planner needs `pbwd` and `output`"))
    return nothing
end

# Every mask of the engine (pyramid, lowpass, banks) fits the grid of `X`.
function _check_masks_fit(X, pyramid_ana, pyramid_syn, lowpass, banks::Vector)
    masks = Any[]
    pyramid_ana === nothing || append!(masks, pyramid_ana)
    pyramid_syn === nothing || append!(masks, pyramid_syn)
    lowpass === nothing || push!(masks, lowpass...)
    for bank in banks
        append!(masks, bank.ana)
        append!(masks, bank.syn)
    end
    for M in masks
        _fits_grid(M, X) || throw(DimensionMismatch("a mask does not fit the grid of size $(size(X)): $(summary(M))"))
    end
    return nothing
end

# Channel 2's buffers of a split-complex engine `(X2, rbufs2, groups2)`:
# `(nothing, nothing, C[])` for one channel.  `both`: the engine has no pyramid
# analysis masks and runs both channels at once, with a full set per task.
# Otherwise the threaded paths run one channel at a time, and channel 2's
# buffers serve only the streaming paths, which run on task 1: with two tasks or
# more they are task 2's partial sum, group buffer and real array, idle
# meanwhile.
Base.@constprop :aggressive function _split_buffers(
        X::C, partials::Vector{C}, gbufs::Vector{C}, rbufs, rbuf::F, nt::Int, split_complex::Bool, both::Bool, grouped::Bool
    ) where {C, F}
    if both
        return similar(X), [rbuf() for _ in 1:nt], C[similar(X) for _ in 1:(grouped ? nt : 0)]
    elseif split_complex
        idle = nt >= 2
        return idle ? partials[1] : similar(X), [idle ? rbufs[2] : rbuf()], C[idle ? gbufs[2] : similar(X)]
    else
        return nothing, nothing, C[]
    end
end

# The synthesis' chunks of items when every group is summed in space: the runs of
# items of one group, the longest split in two until there is one per task.  A
# chunk sums its outputs in space and pays one FFT and one group mask, so a chunk
# that crossed a group boundary would pay them once per group it touches.  Where
# outputs take an FFT each, chunks of equal length balance the tasks better.
function _synthesis_chunks(items::Vector{<:MaskItem}, nt::Int)
    chunks = UnitRange{Int}[]
    for n in eachindex(items)
        if n == firstindex(items) || items[n].pyramid != items[n - 1].pyramid
            push!(chunks, n:n)
        else
            chunks[end] = first(chunks[end]):n
        end
    end
    while length(chunks) < nt
        i = argmax(map(length, chunks))
        r = chunks[i]
        length(r) < 2 && break
        h = first(r) + length(r) ÷ 2
        splice!(chunks, i, [first(r):(h - 1), h:last(r)])
    end
    return chunks
end

# The items are in ascending order of pyramid mask (group), and those exist, as do their banks
# and channels.
function _check_items(items::Vector{<:MaskItem}, pyramid_ana, pyramid_syn, banks::Vector)
    issorted(items; by = it -> it.pyramid) ||
        throw(ArgumentError("the items must be in ascending order of pyramid mask (their `pyramid` numbers)"))
    pyramid_ana === nothing || pyramid_syn === nothing || length(pyramid_ana) == length(pyramid_syn) ||
        throw(DimensionMismatch("$(length(pyramid_ana)) pyramid analysis masks but $(length(pyramid_syn)) synthesis masks"))
    np = length(something(pyramid_ana, pyramid_syn, ()))
    for it in items
        (np == 0 || 1 <= it.pyramid <= np) ||
            throw(ArgumentError("item $(it.index) names pyramid mask $(it.pyramid) of $(np)"))
        1 <= it.bank <= length(banks) || throw(ArgumentError("item $(it.index) names bank $(it.bank) of $(length(banks))"))
        bank = banks[it.bank]
        1 <= it.channel <= min(length(bank.ana), length(bank.syn)) ||
            throw(ArgumentError("item $(it.index) names channel $(it.channel) of bank $(it.bank)"))
    end
    return nothing
end

# Complex data runs as two real channels (`split_complex`): its real and its
# imaginary part, one after the other.
_n_channels(e::MaskBankEngine) = e.rbufs === nothing ? 1 : 2

# The spectrum of channel c of the data x into e.X.
_spectrum!(e::MaskBankEngine, x, c::Int) = _spectrum!(e, e.rbufs, x, c)
_spectrum!(e::MaskBankEngine, ::Nothing, x, c::Int) = mul!(e.X, e.pfwd, x)

function _spectrum!(e::MaskBankEngine, rbufs::Vector, x, c::Int)
    R = rbufs[1]
    _get_channel!(R, x, c)
    return mul!(e.X, e.pfwd, R)
end

# F = the spectrum of channel c of the output A, with the task's real buffer.
_load!(F, e::MaskBankEngine, t::Int, c::Int, A) = _load!(F, e, e.rbufs, t, c, A)
_load!(F, e::MaskBankEngine, ::Nothing, t::Int, c::Int, A) = mul!(F, e.pfwd, A)

function _load!(F, e::MaskBankEngine, rbufs::Vector, t::Int, c::Int, A)
    R = rbufs[t]
    _get_channel!(R, A, c)
    return mul!(F, e.pfwd, R)
end

# Channel c of the output `out` = the inverse FFT of Z, with the analysis' plan.
_store!(out, e::MaskBankEngine, t::Int, c::Int, Z) = _store!(out, e, e.rbufs, t, c, Z)
_store!(out, e::MaskBankEngine, ::Nothing, t::Int, c::Int, Z) = mul!(out, e.pbwd, Z)

function _store!(out, e::MaskBankEngine, rbufs::Vector, t::Int, c::Int, Z)
    R = rbufs[t]
    mul!(R, e.pbwd, Z)
    return _set_channel!(out, R, c)
end

# Channel c of x: `real(x)` (1) or `imag(x)` (2).
_get_channel!(R, x, c::Int) = c == 1 ? (@.. R = real(x)) : (@.. R = imag(x))

# Channel c of the complex array `out` = R; channel 1 also clears channel 2.
_set_channel!(out, R, c::Int) = c == 1 ? (@.. out = complex(R, zero(R))) : (@.. out = complex(real(out), R))

_n_engine_tasks(e::MaskBankEngine) = length(e.buffers)

# Every array the engine reads or writes must be indexed from 1: the plans check
# only sizes, and the channel copies (`@..`) index linearly, so an offset array
# would be read as if it were 1-based.
_on_grid(e::MaskBankEngine, A) = (Base.require_one_based_indexing(A); A)

_subband(e::MaskBankEngine, coeffs, index) = _on_grid(e, mask_bank_subband(coeffs, index))
_coarse(e::MaskBankEngine, coeffs) = _on_grid(e, mask_bank_coarse(coeffs))

"""
    mask_bank_subband(coeffs, index)

The array of the output `index` (a [`MaskItem`](@ref)'s `index`) in the
coefficient container `coeffs`.  A package built on [`MaskBankEngine`](@ref) adds
methods for its containers.
"""
function mask_bank_subband end

"""
    mask_bank_coarse(coeffs)

The lowpass array of the coefficient container `coeffs`: its `coarse` field,
unless a method for the container says otherwise.
"""
mask_bank_coarse(coeffs) = coeffs.coarse

"""
    mask_bank_storage(coeffs) -> Union{AbstractArray, Nothing}

The array whose slices along its last axis are the outputs of the coefficient
container `coeffs`, in the order of the engine's items, when the container
stores them so; else `nothing` (the default).  The chunked analysis of a
[`MaskBankEngine`](@ref) then writes a chunk's outputs with one FFT instead of a
copy per output.  An output the user has replaced by another array is detected
([`mask_bank_subband`](@ref) is no longer the slice) and written through a copy.
"""
mask_bank_storage(coeffs) = nothing

"""
    is_last_axis_slice(storage::AbstractArray, A::AbstractArray, i::Integer) -> Bool

Whether `A` occupies the memory of the `i`-th slice (counting from 1) of
`storage` along its last axis: same size as a slice and the same first element
address.  Both arrays must support `pointer` (dense host or device arrays).
A batched path uses it to write a chunk of outputs straight into their storage,
and falls back to a copy when an output has been replaced by another array.
"""
function is_last_axis_slice(storage::AbstractArray, A::AbstractArray, i::Integer)
    lead = ntuple(d -> size(storage, d), Val(ndims(storage) - 1))
    size(A) == lead || return false
    _is_slice_view(storage, A, i) && return true
    return pointer(A) == pointer(storage, (i - 1) * prod(lead) + 1)
end

# A view of `storage` that is its slice i, recognized without `pointer`, which
# on a device array costs a stream query.
_is_slice_view(storage, A::SubArray, i) =
    parent(A) === storage && parentindices(A) == parentindices(selectdim(storage, ndims(storage), i))
_is_slice_view(storage, A, i) = false

# The slices `items` of `storage`, if the outputs of those items are them.
function _stored(storage, coeffs, e::MaskBankEngine, items::UnitRange{Int})
    storage === nothing && return nothing
    for i in items
        is_last_axis_slice(storage, _subband(e, coeffs, e.items[i].index), i) || return nothing
    end
    return selectdim(storage, ndims(storage), items)
end

"""
    mask_bank_forward!(coeffs, x, e::MaskBankEngine; threaded::Bool = true) -> coeffs

Analysis of the dense input `x` (an array of the size the engine's plans were made
for) into the subbands and lowpass of `coeffs`, a coefficient container whose
arrays are reached through [`mask_bank_subband`](@ref) and
[`mask_bank_coarse`](@ref).  With
`threaded`, the outputs are split between tasks ([`foreach_chunk`](@ref)) unless
an enclosing NestedThreading budget forbids it ([`loop_threaded`](@ref)).
Allocates nothing.
"""
function mask_bank_forward!(coeffs, x::AbstractArray, e::MaskBankEngine; threaded::Bool = true)
    _on_grid(e, x)
    threaded = loop_threaded(threaded)
    _mask_bank_forward!(coeffs, x, e, threaded)
    _park_workers(threaded)
    return coeffs
end

function _mask_bank_forward!(coeffs, x::AbstractArray, e::MaskBankEngine, threaded::Bool)
    e.batch === nothing || e.batch.X2 === nothing || return _mask_bank_forward_split!(coeffs, x, e, e.batch)
    _flat_split(e) && return _mask_bank_forward_both!(coeffs, x, e, threaded)
    for c in 1:_n_channels(e)
        _spectrum!(e, x, c)
        if e.batch === nothing
            foreach_chunk(length(e.items), _n_engine_tasks(e); threaded) do range, t
                _mask_bank_forward_items!(coeffs, e, range, t, c)
            end
        else
            _mask_bank_forward_batched!(coeffs, e, e.batch, c)
        end
        if e.coarse_ana !== nothing
            Z = e.buffers[1]
            mask_apply!(Z, e.coarse_ana, e.X, e.scale)
            _store!(_coarse(e, coeffs), e, 1, c, Z)
        end
    end
    return coeffs
end

# Z = scale · H · X.  The scale goes in the box `e.sbox`: a call that dispatches
# at run time (banks of mixed mask kinds) would box a bare number on every call.
_scaled_apply!(Z, H, X, sbox::Ref) = mask_apply!(Z, H, X, sbox[])

# Y = scale · (bandpass spectrum of pyramid mask g)
_bandpass!(Y, e::MaskBankEngine, g::Int) = mask_apply!(Y, e.pyramid_ana[g], e.X, e.scale)

# Channel c of the outputs `e.items[range]`, with task t's group buffer Y (the
# bandpass spectrum, formed when the group changes) and FFT buffer Z.  Without
# pyramid analysis masks the bank masks apply to the spectrum itself.
function _mask_bank_forward_items!(coeffs, e::MaskBankEngine, range, t::Int, c::Int)
    Z = e.buffers[t]
    if e.pyramid_ana === nothing
        for n in range
            it = e.items[n]
            _scaled_apply!(Z, e.banks[it.bank].ana[it.channel], e.X, e.sbox)
            _emit(coeffs, it.index, _store!(_subband(e, coeffs, it.index), e, t, c, Z))
        end
        return coeffs
    end
    Y = e.groups[t]
    g = 0
    for n in range
        it = e.items[n]
        if it.pyramid != g
            g = it.pyramid
            _bandpass!(Y, e, g)
        end
        mask_apply!(Z, e.banks[it.bank].ana[it.channel], Y)
        _emit(coeffs, it.index, _store!(_subband(e, coeffs, it.index), e, t, c, Z))
    end
    return coeffs
end

# The analysis of a flat split-complex engine without a planner: the spectra of
# both channels first, then per output both channels' inverse FFTs and one pass
# that writes the complex output.  The output is written once, and its two
# channels are the real transforms of real(x) and imag(x) bit for bit.
function _mask_bank_forward_both!(coeffs, x, e::MaskBankEngine, threaded::Bool)
    _spectra_both!(e, x)
    foreach_chunk(length(e.items), _n_engine_tasks(e); threaded) do range, t
        _forward_both_items!(coeffs, e, range, t)
    end
    e.coarse_ana === nothing || _coarse_both!(_coarse(e, coeffs), e)
    return coeffs
end

# e.X, e.X2 = the spectra of the real and the imaginary part of x.
function _spectra_both!(e::MaskBankEngine, x)
    R = e.rbufs[1]
    _get_channel!(R, x, 2)
    mul!(e.X2, e.pfwd, R)
    return _spectrum!(e, x, 1)
end

# Whether the threaded paths run both channels of an output together: a
# split-complex engine without pyramid analysis masks.
_flat_split(e::MaskBankEngine) = e.X2 !== nothing && e.pyramid_ana === nothing

# Both channels of the outputs `e.items[range]`, with task t's buffers.  With
# pyramid analysis masks the bank masks apply to both channels' bandpass
# spectra, formed in the group buffers when the group changes.
function _forward_both_items!(coeffs, e::MaskBankEngine, range, t::Int)
    Z, R1, R2 = e.buffers[t], e.rbufs[t], e.rbufs2[t]
    g = 0
    for n in range
        it = e.items[n]
        H = e.banks[it.bank].ana[it.channel]
        if e.pyramid_ana === nothing
            _scaled_apply!(Z, H, e.X, e.sbox)
            mul!(R1, e.pbwd, Z)
            _scaled_apply!(Z, H, e.X2, e.sbox)
        else
            Y1, Y2 = e.groups[t], e.groups2[t]
            if it.pyramid != g
                g = it.pyramid
                _bandpass!(Y1, e, g)
                mask_apply!(Y2, e.pyramid_ana[g], e.X2, e.scale)
            end
            mask_apply!(Z, H, Y1)
            mul!(R1, e.pbwd, Z)
            mask_apply!(Z, H, Y2)
        end
        mul!(R2, e.pbwd, Z)
        out = _subband(e, coeffs, it.index)
        @.. out = complex(R1, R2)
        _emit(coeffs, it.index, out)
    end
    return coeffs
end

# The lowpass of both channels, written once.  A function of its own: the
# closure above must not share variables with its caller.
function _coarse_both!(out, e::MaskBankEngine)
    Z, R1, R2 = e.buffers[1], e.rbufs[1], e.rbufs2[1]
    mask_apply!(Z, e.coarse_ana, e.X, e.scale)
    mul!(R1, e.pbwd, Z)
    mask_apply!(Z, e.coarse_ana, e.X2, e.scale)
    mul!(R2, e.pbwd, Z)
    return @.. out = complex(R1, R2)
end

"""
    mask_bank_inverse!(x, coeffs, e::MaskBankEngine; threaded::Bool = true) -> x

Synthesis of the subbands and lowpass of `coeffs` into the dense output `x` (an
array like the analysis input, overwritten), the inverse of [`mask_bank_forward!`](@ref) for masks that sum to one.  Threaded like
the analysis, with one partial sum per task ([`chunked_sum!`](@ref)), and
multiplied by the engine's `post` factor, if any, before the inverse FFT.
Allocates nothing.
"""
function mask_bank_inverse!(x::AbstractArray, coeffs, e::MaskBankEngine; threaded::Bool = true)
    _on_grid(e, x)
    threaded = loop_threaded(threaded)
    _mask_bank_inverse!(x, coeffs, e, threaded)
    _park_workers(threaded)
    return x
end

function _mask_bank_inverse!(x::AbstractArray, coeffs, e::MaskBankEngine, threaded::Bool)
    _flat_split(e) && !_chunked_synthesis(e.batch) && return _mask_bank_inverse_both!(x, coeffs, e, threaded)
    acc = e.X
    for c in 1:_n_channels(e)
        fill!(acc, zero(eltype(acc)))
        if e.batch !== nothing && e.batch.smasks !== nothing
            _mask_bank_inverse_batched!(acc, coeffs, e, e.batch, c)
        else
            _synthesis_sum!(acc, e, threaded) do a, r, t
                _mask_bank_inverse_items!(a, coeffs, e, r, t, c)
            end
        end
        if e.coarse_syn !== nothing
            F = e.buffers[1]
            _load!(F, e, 1, c, _coarse(e, coeffs))
            _accumulate!(acc, e.coarse_syn, F, _sum_scale(e))
        end
        _post!(acc, e.post, e)
        _finish!(x, e, e.rbufs, c, acc)
    end
    return x
end

_finish!(x, e::MaskBankEngine, ::Nothing, c::Int, acc) = _inverse_fft!(x, e, acc)

function _finish!(x, e::MaskBankEngine, rbufs::Vector, c::Int, acc)
    R = rbufs[1]
    _inverse_fft!(R, e, acc)
    return _set_channel!(x, R, c)
end

# The synthesis' inverse FFT: unnormalized where the masks took its scale.
_inverse_fft!(R, e::MaskBankEngine, acc) = e.fold ? mul!(R, e.pbwd, acc) : mul!(R, e.pinv, acc)

# The scale of each term added to the synthesis sum: `e.sbox` where the engine
# folds it there (no post-factor, which takes it otherwise), else `nothing`.
_sum_scale(e::MaskBankEngine) = e.fold && e.post === nothing ? e.sbox : nothing

# A += s · M · F with s = `sbox[]`, or A += M · F.
_accumulate!(A, M, F, ::Nothing) = mask_accumulate!(A, M, F)
_accumulate!(A, M, F, sbox::Ref) = mask_accumulate!(A, M, F, sbox[])

# Whether the synthesis can take the scale `s`: in the post-factor, if any,
# else in every mask whose terms add to the synthesis sum.
function _folds_scale(X, s, post, pyramid_syn, coarse_syn, banks)
    post === nothing || return applicable(mask_scale!, X, post, s)
    takes(M) = applicable(mask_accumulate!, X, M, X, s)
    coarse_syn === nothing || takes(coarse_syn) || return false
    pyramid_syn === nothing || return all(takes, pyramid_syn)
    return all(b -> all(takes, b.syn), banks)
end

# acc += the synthesis of channel c of the outputs `e.items[range]`, with task
# t's FFT buffer F and group buffer Y.  Without group synthesis masks every output
# adds into acc itself.
function _mask_bank_inverse_items!(acc, coeffs, e::MaskBankEngine, range, t::Int, c::Int)
    F = e.buffers[t]
    if e.pyramid_syn === nothing
        for n in range
            it = e.items[n]
            _load!(F, e, t, c, _subband(e, coeffs, it.index))
            _accumulate!(acc, e.banks[it.bank].syn[it.channel], F, _sum_scale(e))
        end
        return acc
    end
    Y = e.groups[t]
    S = _space_buffer(e, t)
    for r in _group_runs(e, range)
        g = e.items[first(r)].pyramid
        P = e.pyramid_syn[g]
        if _in_space(e, g)
            _space_sum!(S, coeffs, e, r, _n_channels(e) == 1 ? 0 : c)
            _add_masked!(acc, P, mul!(F, e.pfwd, S), e)
        else
            fill!(Y, zero(eltype(Y)))
            for n in r
                it = e.items[n]
                _load!(F, e, t, c, _subband(e, coeffs, it.index))
                mask_accumulate!(Y, e.banks[it.bank].syn[it.channel], F)
            end
            _add_masked!(acc, P, Y, e)
        end
    end
    return acc
end

_add_masked!(acc, P, Y, e::MaskBankEngine) = _accumulate!(acc, P, Y, _sum_scale(e))

# ── Streaming ─────────────────────────────────────────────────────────────────

# A coefficient container that is one buffer handed to `f` after each write.
struct _Sink{F, A}
    f::F
    out::A
end

mask_bank_subband(s::_Sink, index) = s.out
mask_bank_coarse(s::_Sink) = s.out

# Called after the analysis wrote output `index` into `out`.
_emit(coeffs, index, out) = nothing
_emit(s::_Sink, index, out) = (s.f(index, out); nothing)

# A coefficient container whose outputs come from `f`.
struct _Source{F}
    f::F
end

mask_bank_subband(s::_Source, index) = s.f(index)
mask_bank_coarse(s::_Source) = s.f(nothing)

"""
    mask_bank_stream_forward!(f, out, x, e::MaskBankEngine) -> nothing

Analysis of `x` one output at a time: for every item, in order, the output is
written into `out` (an array like an output) and `f(index, out)` is called with
the item's `index`; then the lowpass, with `index = nothing`, if the engine has
one.  `out` is overwritten by the next output, so `f` copies or reduces it.
Runs in the calling task, one output at a time also on an engine with a
`planner`.  A split-complex engine runs both channels of each output together,
so `out` is written once per output.  Allocates nothing.
"""
function mask_bank_stream_forward!(f, out::AbstractArray, x::AbstractArray, e::MaskBankEngine)
    _on_grid(e, out)
    _on_grid(e, x)
    sink = _Sink(f, out)
    n = length(e.items)
    if e.X2 !== nothing
        _spectra_both!(e, x)
        _forward_both_items!(sink, e, 1:n, 1)
        e.coarse_ana === nothing || (_coarse_both!(out, e); f(nothing, out))
    else
        _spectrum!(e, x, 1)
        _mask_bank_forward_items!(sink, e, 1:n, 1, 1)
        if e.coarse_ana !== nothing
            Z = e.buffers[1]
            mask_apply!(Z, e.coarse_ana, e.X, e.scale)
            f(nothing, _store!(out, e, 1, 1, Z))
        end
    end
    return nothing
end

"""
    mask_bank_stream_inverse!(source, x, e::MaskBankEngine) -> x

Synthesis into `x` of outputs given one at a time: `source(index)` returns the
output of each item's `index`, in order, and `source(nothing)` the lowpass if
the engine has one.  Each is read once, before the next call, so `source` may
reuse one buffer.  Runs in the calling task; a split-complex engine reads both
channels of each output together.  Allocates nothing beyond what `source` does.
"""
function mask_bank_stream_inverse!(source, x::AbstractArray, e::MaskBankEngine)
    _on_grid(e, x)
    e.X2 === nothing || return _mask_bank_inverse_both!(x, _Source(source), e, false)
    return mask_bank_inverse!(x, _Source(source), e; threaded = false)
end

# Whether the synthesis splits `e.schunks` between tasks: when every group is
# summed in space and the call is threaded.  Otherwise it splits the items into
# runs of equal length, so that a serial call sums each group once, in the order
# of the streaming synthesis.  The number of units split.
_split_synthesis(e::MaskBankEngine, threaded::Bool) = threaded && !isempty(e.schunks)
_n_synthesis_chunks(e::MaskBankEngine, threaded::Bool) = _split_synthesis(e, threaded) ? length(e.schunks) : length(e.items)

# acc += the synthesis sum: `f(a, r, t)` adds the outputs `e.items[r]` of each
# synthesis chunk into task t's accumulator `a` (`chunked_sum!`), on at most one
# task per chunk.
function _synthesis_sum!(f::F, acc, e::MaskBankEngine, threaded::Bool) where {F}
    _split_synthesis(e, threaded) || return chunked_sum!(f, acc, e.partials, length(e.items); threaded)
    n = length(e.schunks)
    partials = view(e.partials, 1:(min(length(e.partials) + 1, n) - 1))
    return chunked_sum!(acc, partials, n; threaded) do a, range, t
        for k in range
            f(a, e.schunks[k], t)
        end
    end
end

# The items of `range` cut where their pyramid mask (group) changes.
function _group_runs(e::MaskBankEngine, range::UnitRange{Int})
    return Iterators.map(Iterators.filter(n -> n == first(range) || e.items[n].pyramid != e.items[n - 1].pyramid, range)) do n
        m = n
        while m < last(range) && e.items[m + 1].pyramid == e.items[n].pyramid
            m += 1
        end
        n:m
    end
end

# S = channel c of the sum of the outputs `e.items[r]` (c = 0: the whole values).  On a device, outputs
# stored as consecutive slices of the container's storage are summed by one
# broadcast over the grid that loops over them, which pays from about 512² on
# (Shearlets' NSST levels on an A100: 0.35 → 0.60 ms at 256², 0.51 → 0.28 ms
# at 512², 1.04 → 0.63 ms at 1024²); else one broadcast per output.
function _space_sum!(S, coeffs, e::MaskBankEngine, r::UnitRange{Int}, c::Int)
    if !(S isa Array) && length(S) >= _SPACE_REDUCE_SAMPLES
        src = _stored(mask_bank_storage(coeffs), coeffs, e, r)
        if src !== nothing
            B = reshape(src, length(S), length(r))
            if c == 0
                vec(S) .= _row_sum.(Ref(B), axes(B, 1))
            else
                vec(S) .= _channel_row_sum.(Ref(B), axes(B, 1), c)
            end
            return S
        end
    end
    for n in r
        _sum_channel!(S, _subband(e, coeffs, e.items[n].index), c, n == first(r))
    end
    return S
end

const _SPACE_REDUCE_SAMPLES = 2^18

# Both channels' sums, R1 and R2, reading each output once.
function _space_sum_both!(R1, R2, coeffs, e::MaskBankEngine, r::UnitRange{Int})
    if !(R1 isa Array) && length(R1) >= _SPACE_REDUCE_SAMPLES && _stored(mask_bank_storage(coeffs), coeffs, e, r) !== nothing
        _space_sum!(R1, coeffs, e, r, 1)
        return _space_sum!(R2, coeffs, e, r, 2)
    end
    for n in r
        out = _subband(e, coeffs, e.items[n].index)
        _sum_channel!(R1, out, 1, n == first(r))
        _sum_channel!(R2, out, 2, n == first(r))
    end
    return R2
end

# Σⱼ channel c of B[i, j]; the row i lies in B (it is one of its axes).
function _channel_row_sum(B, i, c::Int)
    s = zero(real(eltype(B)))
    for j in axes(B, 2)
        v = @inbounds B[i, j]
        s += c == 1 ? real(v) : imag(v)
    end
    return s
end

# Σⱼ B[i, j]; the row i lies in B.
function _row_sum(B, i)
    s = zero(eltype(B))
    for j in axes(B, 2)
        s += @inbounds B[i, j]
    end
    return s
end

_in_space(e::MaskBankEngine, g::Int) = _in_space(e.space, g)
_in_space(::Nothing, g::Int) = false
_in_space(space::Vector{Bool}, g::Int) = space[g]

# Task t's real array for the sums in space: its channel buffer when the engine
# splits complex data, else its own one (`nothing` without such groups).
_space_buffer(e::MaskBankEngine, t::Int) = e.rbufs !== nothing ? e.rbufs[t] : isempty(e.sbufs) ? nothing : e.sbufs[t]

# S = channel c of A (`fresh`), else S += it; c = 0 takes A whole.
_sum_channel!(S, A, c::Int, fresh::Bool) =
    c == 0 ? (fresh ? (@.. S = A) : (@.. S += A)) :
    fresh ? _get_channel!(S, A, c) : c == 1 ? (@.. S += real(A)) : (@.. S += imag(A))

# The element type of the plan p's input: `eltype(p)` for an AbstractFFTs plan,
# else that of real data.
function _input_eltype(p, X)
    T = eltype(p)
    return T <: Number ? T : real(eltype(X))
end

# Per group, whether all its outputs have the synthesis mask `IdentityMask()`:
# their spectra are then summed in space, one FFT per group and task; `nothing`
# without group synthesis masks.
_space_groups(items::Vector{<:MaskItem}, ::Nothing, banks::Vector) = nothing

function _space_groups(items::Vector{<:MaskItem}, pyramid_syn, banks::Vector)
    space = fill(true, length(pyramid_syn))
    for it in items
        banks[it.bank].syn[it.channel] isa IdentityMask || (space[it.pyramid] = false)
    end
    return space
end

# The synthesis of a flat split-complex engine without a planner: per output,
# both channels into the two accumulators (e.X, e.X2), so each output is read
# once; then both channels' inverse FFTs and one pass that writes x.
function _mask_bank_inverse_both!(x, coeffs, e::MaskBankEngine, threaded::Bool)
    n = _n_synthesis_chunks(e, threaded)
    nt = min(length(e.partials) + 1, n)
    fill!(e.X, zero(eltype(e.X)))
    fill!(e.X2, zero(eltype(e.X2)))
    foreach_chunk(n, nt; threaded) do range, t
        a1 = t == 1 ? e.X : fill!(e.partials[t - 1], zero(eltype(e.X)))
        a2 = t == 1 ? e.X2 : fill!(e.partials2[t - 1], zero(eltype(e.X)))
        if _split_synthesis(e, threaded)
            for k in range
                _inverse_both_items!(a1, a2, coeffs, e, e.schunks[k], t)
            end
        else
            _inverse_both_items!(a1, a2, coeffs, e, range, t)
        end
    end
    if threaded && nt > 1
        add_partials!(e.X, view(e.partials, 1:(nt - 1)); tasks = nt)
        add_partials!(e.X2, view(e.partials2, 1:(nt - 1)); tasks = nt)
    end
    return _finish_both!(x, coeffs, e)
end

# Both channels of the outputs `e.items[range]` into task t's accumulators a1, a2.
function _inverse_both_items!(a1, a2, coeffs, e::MaskBankEngine, range, t::Int)
    F, R1, R2 = e.buffers[t], e.rbufs[t], e.rbufs2[t]
    if e.pyramid_syn === nothing
        _accumulate_both!(a1, a2, coeffs, e, range, F, R1, R2, _sum_scale(e))
        return nothing
    end
    Y1, Y2 = e.groups[t], e.groups2[t]
    for r in _group_runs(e, range)
        P = e.pyramid_syn[e.items[first(r)].pyramid]
        if _in_space(e, e.items[first(r)].pyramid)
            _space_sum_both!(R1, R2, coeffs, e, r)
            _add_masked!(a1, P, mul!(F, e.pfwd, R1), e)
            _add_masked!(a2, P, mul!(F, e.pfwd, R2), e)
        else
            fill!(Y1, zero(eltype(Y1)))
            fill!(Y2, zero(eltype(Y2)))
            _accumulate_both!(Y1, Y2, coeffs, e, r, F, R1, R2, nothing)
            _add_masked!(a1, P, Y1, e)
            _add_masked!(a2, P, Y2, e)
        end
    end
    return nothing
end

# Y1, Y2 += the bank synthesis of both channels of the outputs `e.items[r]`,
# scaled by `sbox[]` unless `nothing`.
function _accumulate_both!(Y1, Y2, coeffs, e::MaskBankEngine, r, F, R1, R2, sbox)
    for n in r
        it = e.items[n]
        out = _subband(e, coeffs, it.index)
        H = e.banks[it.bank].syn[it.channel]
        _get_channel!(R1, out, 1)
        _accumulate!(Y1, H, mul!(F, e.pfwd, R1), sbox)
        _get_channel!(R2, out, 2)
        _accumulate!(Y2, H, mul!(F, e.pfwd, R2), sbox)
    end
    return nothing
end

# The lowpass, post-factor and inverse FFTs of both channels, written once.
function _finish_both!(x, coeffs, e::MaskBankEngine)
    F, R1, R2 = e.buffers[1], e.rbufs[1], e.rbufs2[1]
    if e.coarse_syn !== nothing
        low = _coarse(e, coeffs)
        _get_channel!(R1, low, 1)
        _accumulate!(e.X, e.coarse_syn, mul!(F, e.pfwd, R1), _sum_scale(e))
        _get_channel!(R2, low, 2)
        _accumulate!(e.X2, e.coarse_syn, mul!(F, e.pfwd, R2), _sum_scale(e))
    end
    _post!(e.X, e.post, e)
    _post!(e.X2, e.post, e)
    _inverse_fft!(R1, e, e.X)
    _inverse_fft!(R2, e, e.X2)
    return @.. x = complex(R1, R2)
end

_post!(acc, ::Nothing, e::MaskBankEngine) = acc
_post!(acc, post, e::MaskBankEngine) = e.fold ? mask_scale!(acc, post, e.sbox[]) : mask_scale!(acc, post)

# A sparse post-factor goes through buffer 1, idle once the lowpass is loaded:
# `mask_scale!` would allocate for it.
function _post!(acc, post::SparseMask, e::MaskBankEngine)
    Z = e.buffers[1]
    e.fold ? mask_apply!(Z, post, acc, e.sbox[]) : mask_apply!(Z, post, acc)
    return copyto!(acc, Z)
end

# ── Chunked analysis and synthesis ───────────────────────────────────────────

# One chunk: consecutive outputs `items` of one pyramid mask, whose bank masks
# are consecutive columns of one stack, transformed with plan `plan`.  A `fused`
# chunk forms its bandpass inside its product, `masks · (s · P · X)`: that reads
# P and X per chunk instead of writing and reading the group buffer, which pays
# for groups of at most two chunks (on an A100, 5–11 % of the NSCT/TICT analysis
# at 256² and 512², where groups are one or two chunks; 2 % lost at 1024², where
# they are three to five).
struct _MaskChunk
    items::UnitRange{Int}
    plan::Int
    fused::Bool
end

"""
    _MaskBankBatch

The chunked paths of a [`MaskBankEngine`](@ref): the distinct bank masks as the
columns of stacks, the chunks, per chunk length a batched inverse plan (and,
for the chunked synthesis, a forward plan) with the leading columns of the
stacks `B` (spectra) and `R` (outputs) it runs on.
"""
struct _MaskBankBatch{M <: AbstractMatrix, MV <: AbstractVector, SV, BL <: AbstractArray, BM <: AbstractMatrix, RL <: AbstractArray, P, F, BV <: AbstractVector, X2T, R2T, V <: AbstractVector, PV}
    stacks::Vector{M}
    chunks::Vector{_MaskChunk}
    masks::MV           # per chunk: its analysis masks (`_chunk_masks`)
    smasks::SV          # per chunk: its synthesis masks, or `nothing` (synthesis not chunked)
    B::Vector{BL}       # per plan: the leading columns of the spectrum stack
    Bm::Vector{BM}      # the same, as (spectrum samples, outputs)
    R::Vector{RL}       # per plan: the leading columns of the output stack
    plans::Vector{P}    # inverse: B → R
    fplans::F           # forward: R → B, or `nothing`
    Bv::BV              # the whole spectrum stack as a vector
    X2::X2T             # flat split-complex engines: the engine's channel-2 spectrum, and
    R2::R2T             # a second output stack (leading columns per plan); else `nothing`
    Yv::V               # the group buffer as a vector
    Xv::V               # the input spectrum as a vector
    Pv::PV              # the pyramid masks as vectors, or `nothing`
end

_chunk_length(bt::_MaskBankBatch) = size(first(bt.Bm), 2)
_chunk_length(::Nothing) = 1

function _mask_bank_batch(
        banks::Vector, pyramid_ana, items::Vector{<:MaskItem}, X::AbstractArray, Y::AbstractArray,
        output::AbstractArray, planner, forward_planner, chunk_samples::Int; adopt::Bool = true, split::Bool = false, X2 = nothing
    )
    L = length(X)
    kmax = clamp(chunk_samples ÷ L, 1, length(items))
    kmax < 2 && return nothing
    # The fused bandpass takes dense pyramid masks only.
    all(P -> P isa AbstractArray, something(pyramid_ana, ())) || return nothing
    synthesis = forward_planner !== nothing
    stacks, where = _stack_masks(banks, synthesis, X)
    # Chunks: the runs of outputs whose masks are applied together, cut into
    # near-equal pieces of at most kmax.
    pieces = _chunk_pieces(_chunk_runs(banks, items, where, synthesis, pyramid_ana === nothing && !synthesis), kmax)
    lens = sort!(unique!([length(p[1]) for p in pieces]); rev = true)
    k = first(lens)
    B = fill!(similar(X, (size(X)..., k)), zero(eltype(X)))
    To = split ? real(eltype(output)) : eltype(output)
    R = fill!(similar(output, To, (size(output)..., k)), zero(To))
    Bl = [leading_slices(B, l) for l in lens]
    Rl = [leading_slices(R, l) for l in lens]
    plans = [planner(b, r) for (b, r) in zip(Bl, Rl)]
    any(isnothing, plans) && return nothing
    fplans = synthesis ? _forward_plans(forward_planner, Bl, Rl) : nothing
    synthesis = fplans !== nothing
    adopt && _adopt_masks!(banks, stacks, where)
    Bm = reshape(B, L, k)
    group(r) = items[first(r)].pyramid
    # Without pyramid analysis masks every chunk reads the spectrum itself; a
    # chunk of other than dense analysis masks reads the group buffer.
    fused(r) = pyramid_ana === nothing ||
        (_chunk_kind(_ana_mask(banks, items[first(r)])) === :dense && count(p -> group(p[1]) == group(r), pieces) <= 2)
    chunk_masks(r, (sk, cols), masks) = _chunk_masks(masks, r, sk == 0 ? nothing : view(stacks[sk], :, cols), L, X)
    return _MaskBankBatch(
        stacks, [_MaskChunk(r, findfirst(==(length(r)), lens), fused(r)) for (r, _, _) in pieces],
        [chunk_masks(r, a, [_ana_mask(banks, items[i]) for i in r]) for (r, a, _) in pieces],
        synthesis ? [chunk_masks(r, s, [_syn_mask(banks, items[i]) for i in r]) for (r, _, s) in pieces] : nothing,
        Bl, [view(Bm, :, 1:l) for l in lens], Rl, plans, fplans, vec(B),
        split && pyramid_ana === nothing ? X2 : nothing,
        split && pyramid_ana === nothing ? [leading_slices(fill!(similar(R), zero(To)), l) for l in lens] : nothing,
        vec(Y), vec(X),
        pyramid_ana === nothing ? nothing : [vec(P) for P in pyramid_ana]
    )
end

# The runs of consecutive items `(items, (stack, first column) of the analysis
# masks, of the synthesis masks)`, a stack of 0 for masks not stacked: the
# outputs of one pyramid mask (of any, with `flat`) whose masks are of one kind
# (dense, sparse, other), cut where the next dense mask is not the next column
# of the same stack.
function _chunk_runs(banks::Vector, items::Vector{<:MaskItem}, where::IdDict, synthesis::Bool, flat::Bool)
    place(m) = get(where, m, (0, 0))
    runs = Tuple{UnitRange{Int}, Tuple{Int, Int}, Tuple{Int, Int}}[]
    for (n, it) in enumerate(items)
        a = place(_ana_mask(banks, it))
        s = synthesis ? place(_syn_mask(banks, it)) : (0, 0)
        if !isempty(runs) && _extends_run(banks, items, runs[end], it, (a, s), synthesis, flat)
            r, ra, rs = runs[end]
            runs[end] = (first(r):n, ra, rs)
        else
            push!(runs, (n:n, a, s))
        end
    end
    return runs
end

# Whether the item `it`, with its masks at the places `(a, s)`, continues the run.
function _extends_run(banks::Vector, items::Vector{<:MaskItem}, (r, ra, rs), it::MaskItem, (a, s), synthesis::Bool, flat::Bool)
    prev = items[last(r)]
    # A flat analysis need not cut at groups; the chunked synthesis does.
    prev.pyramid == it.pyramid || flat || return false
    _item_kinds(banks, prev, synthesis) == _item_kinds(banks, it, synthesis) || return false
    next(p, q) = p[1] == q[1] && (p[1] == 0 || p[2] + length(r) == q[2])
    return next(ra, a) && next(rs, s)
end

_item_kinds(banks::Vector, it::MaskItem, synthesis::Bool) =
    (_chunk_kind(_ana_mask(banks, it)), synthesis ? _chunk_kind(_syn_mask(banks, it)) : :none)

# The runs cut into near-equal pieces of at most `kmax` items, each with its
# columns of the stacks.
function _chunk_pieces(runs::Vector, kmax::Int)
    pieces = Tuple{UnitRange{Int}, Tuple{Int, UnitRange{Int}}, Tuple{Int, UnitRange{Int}}}[]
    for (r, (ak, a0), (sk, s0)) in runs, sub in even_chunks(length(r), kmax)
        push!(pieces, (r[sub], (ak, (a0 - 1) .+ sub), (sk, (s0 - 1) .+ sub)))
    end
    return pieces
end

# The forward plans of the chunk lengths, or `nothing` if the planner has none.
function _forward_plans(forward_planner, Bl::Vector, Rl::Vector)
    fplans = [forward_planner(r, b) for (b, r) in zip(Bl, Rl)]
    return any(isnothing, fplans) ? nothing : fplans
end

_ana_mask(banks::Vector, it::MaskItem) = banks[it.bank].ana[it.channel]
_syn_mask(banks::Vector, it::MaskItem) = banks[it.bank].syn[it.channel]

_chunk_kind(::AbstractArray) = :dense
_chunk_kind(::SparseMask) = :sparse
_chunk_kind(_) = :other

# The masks of a chunk, as the chunked paths apply them:
# - dense masks: their columns of a stack (`stacked`), one broadcast;
# - `_SparseChunk`: the supports of sparse masks, `pts` on the grid and `src` in
#   the spectrum stack (offset to the output's column), one gather or scatter.
#   The entries are sorted into layers of distinct grid points, so the synthesis
#   scatter-adds a layer per broadcast without collisions; overlapping supports
#   make only a few layers.
# - `_MaskRange`: other masks, one product per output.
struct _SparseChunk{I <: AbstractVector{<:Integer}, V <: AbstractVector}
    pts::I
    src::I
    val::V
    layers::Vector{UnitRange{Int}}
end

struct _MaskRange{M <: AbstractVector}
    masks::M
end

_chunk_masks(masks::Vector, r, stacked::AbstractMatrix, L::Int, X) = stacked

function _chunk_masks(masks::Vector, r, ::Nothing, L::Int, X)
    all(m -> m isa SparseMask, masks) || return _MaskRange([m for m in masks])
    host(a) = a isa Array ? a : Array(a)
    pts = reduce(vcat, [host(m.idx) for m in masks])
    src = reduce(vcat, [host(m.idx) .+ (j - 1) * L for (j, m) in enumerate(masks)])
    val = reduce(vcat, [host(m.val) for m in masks])
    # An entry's layer: how many entries before it share its grid point.
    seen = zeros(Int, L)
    layer = [seen[p] += 1 for p in pts]
    perm = sortperm(layer)
    sorted = layer[perm]
    layers = [searchsortedfirst(sorted, l):searchsortedlast(sorted, l) for l in 1:maximum(sorted; init = 0)]
    m1 = first(masks)
    like(a, v) = copyto!(similar(a, eltype(v), length(v)), v)
    I = eltype(m1.idx)
    return _SparseChunk(like(m1.idx, I.(pts[perm])), like(m1.idx, I.(src[perm])), like(m1.val, val[perm]), layers)
end

# The distinct dense bank masks (by identity), as the columns of one stack per
# bank: its analysis masks in channel order, then (`synthesis`) its synthesis
# masks not stacked already; and where each mask landed.  Banks share mask
# arrays where their channels are equal (TICT's half trees share the full tree's
# and the depth-1 tree's), so this is what keeps them shared once stacked.
function _stack_masks(banks::Vector, synthesis::Bool, X::AbstractArray)
    where = IdDict{Any, Tuple{Int, Int}}()
    dense = [m for bank in banks for masks in (synthesis ? (bank.ana, bank.syn) : (bank.ana,)) for m in masks if m isa AbstractArray]
    m0 = isempty(dense) ? similar(X, real(eltype(X)), 0) : first(dense)
    L = length(X)
    stacks = typeof(similar(m0, (L, 0)))[]
    for bank in banks
        fresh = Any[]
        for masks in (synthesis ? (bank.ana, bank.syn) : (bank.ana,)), m in masks
            m isa AbstractArray || continue
            get(where, m, nothing) === nothing || continue
            push!(fresh, m)
            where[m] = (length(stacks) + 1, length(fresh))
        end
        isempty(fresh) && continue
        S = similar(m0, (L, length(fresh)))
        for (j, m) in enumerate(fresh)
            copyto!(view(S, :, j), vec(m))
        end
        push!(stacks, S)
    end
    return stacks, where
end

# The banks' masks replaced by views of their stack columns, where a view has
# the masks' type; the masks are then held once.
function _adopt_masks!(banks::Vector, stacks::Vector, where::IdDict)
    for bank in banks, masks in (bank.ana, bank.syn), i in eachindex(masks)
        m = masks[i]
        place = get(where, m, nothing)
        place === nothing && continue
        sk, col = place
        v = reshape(view(stacks[sk], :, col), size(m))
        v isa eltype(masks) && (masks[i] = v)
    end
    return banks
end

# The analysis of channel c in chunks: per chunk the masked spectra of its
# outputs in the leading columns of the stack and one batched FFT into the
# coefficients, or into `R` and copied out.
function _mask_bank_forward_batched!(coeffs, e::MaskBankEngine, bt::_MaskBankBatch, c::Int)
    Y = e.groups[1]
    storage = mask_bank_storage(coeffs)
    g = 0
    for (q, ch) in enumerate(bt.chunks)
        it = e.items[first(ch.items)]
        M = bt.masks[q]
        if bt.Pv === nothing
            _chunk_apply!(bt, ch, M, bt.Xv, e.X, e.sbox)
        elseif ch.fused
            P, s = bt.Pv[it.pyramid], e.scale
            bt.Bm[ch.plan] .= M .* (s .* P .* bt.Xv)
        else
            if it.pyramid != g
                g = it.pyramid
                _bandpass!(Y, e, g)
            end
            _chunk_apply!(bt, ch, M, bt.Yv, Y, nothing)
        end
        p, Bn, Rn = bt.plans[ch.plan], bt.B[ch.plan], bt.R[ch.plan]
        dst = _stored(storage, coeffs, e, ch.items)
        if e.rbufs === nothing && dst !== nothing
            mul!(dst, p, Bn)
            continue
        end
        mul!(Rn, p, Bn)
        if dst !== nothing
            _set_channel!(dst, Rn, c)
        else
            for (j, i) in enumerate(ch.items)
                _put!(_subband(e, coeffs, e.items[i].index), selectdim(Rn, ndims(Rn), j), e.rbufs, c)
            end
        end
    end
    return coeffs
end

# The analysis of a flat split-complex engine in chunks: the spectra of both
# channels first, then per chunk both channels' batched FFTs and one pass that
# writes the complex outputs.
function _mask_bank_forward_split!(coeffs, x, e::MaskBankEngine, bt::_MaskBankBatch)
    R = e.rbufs[1]
    _get_channel!(R, x, 2)
    mul!(bt.X2, e.pfwd, R)
    _spectrum!(e, x, 1)
    storage = mask_bank_storage(coeffs)
    X2v = vec(bt.X2)
    for (q, ch) in enumerate(bt.chunks)
        p, Bn, R1, R2 = bt.plans[ch.plan], bt.B[ch.plan], bt.R[ch.plan], bt.R2[ch.plan]
        _chunk_apply!(bt, ch, bt.masks[q], bt.Xv, e.X, e.sbox)
        mul!(R1, p, Bn)
        _chunk_apply!(bt, ch, bt.masks[q], X2v, bt.X2, e.sbox)
        mul!(R2, p, Bn)
        dst = _stored(storage, coeffs, e, ch.items)
        if dst !== nothing
            @.. dst = complex(R1, R2)
        else
            for (j, i) in enumerate(ch.items)
                out = _subband(e, coeffs, e.items[i].index)
                a, b = selectdim(R1, ndims(R1), j), selectdim(R2, ndims(R2), j)
                @.. out = complex(a, b)
            end
        end
    end
    if e.coarse_ana !== nothing
        Z = e.buffers[1]
        for (c, S) in ((1, e.X), (2, bt.X2))
            mask_apply!(Z, e.coarse_ana, S, e.scale)
            _store!(_coarse(e, coeffs), e, 1, c, Z)
        end
    end
    return coeffs
end

_put!(out, R, ::Nothing, c::Int) = copyto!(out, R)
_put!(out, R, ::Vector, c::Int) = _set_channel!(out, R, c)

# The leading columns of the spectrum stack = the chunk's masks · the source
# (scaled by `sbox[]` unless `nothing`), given as a vector and as a grid.
_chunk_apply!(bt, ch, M::AbstractMatrix, src::AbstractVector, grid, ::Nothing) = (bt.Bm[ch.plan] .= M .* src; nothing)
_chunk_apply!(bt, ch, M::AbstractMatrix, src::AbstractVector, grid, sbox::Ref) = (s = sbox[]; bt.Bm[ch.plan] .= M .* (s .* src); nothing)

function _chunk_apply!(bt, ch, M::_SparseChunk, src::AbstractVector, grid, sbox)
    s = sbox === nothing ? true : sbox[]
    fill!(bt.Bm[ch.plan], zero(eltype(bt.Bv)))
    # Unchecked: the supports lie in the grid (`SparseMask`) and their offsets
    # in the stack by construction; a checked indexed view on a device reduces
    # the index array and reads the result back, a synchronization per chunk.
    @inbounds view(bt.Bv, M.src) .= (s .* M.val) .* view(src, M.pts)
    return nothing
end

function _chunk_apply!(bt, ch, M::_MaskRange, src::AbstractVector, grid, sbox)
    B = parent(bt.B[1])
    for (j, m) in enumerate(M.masks)
        Z = selectdim(B, ndims(B), j)
        sbox === nothing ? mask_apply!(Z, m, grid) : mask_apply!(Z, m, grid, sbox[])
    end
    return nothing
end

# The synthesis of channel c in chunks, into acc: per chunk one batched FFT of
# its outputs (read in place when they are the slices of the container's
# storage) and the masked sum of their spectra into the group buffer, or into
# acc directly without group synthesis masks.
function _mask_bank_inverse_batched!(acc, coeffs, e::MaskBankEngine, bt::_MaskBankBatch, c::Int)
    Y = e.groups[1]
    storage = mask_bank_storage(coeffs)
    target, grid = e.pyramid_syn === nothing ? (bt.Xv, e.X) : (bt.Yv, Y)
    sbox = e.pyramid_syn === nothing ? _sum_scale(e) : nothing
    g = 0
    for (q, ch) in enumerate(bt.chunks)
        it = e.items[first(ch.items)]
        if e.pyramid_syn !== nothing && it.pyramid != g
            g == 0 || _add_masked!(acc, e.pyramid_syn[g], Y, e)
            fill!(Y, zero(eltype(Y)))
            g = it.pyramid
        end
        src = _stored(storage, coeffs, e, ch.items)
        if e.rbufs !== nothing || src === nothing
            Rn = bt.R[ch.plan]
            if src !== nothing
                _get_channel!(Rn, src, c)
            else
                for (j, i) in enumerate(ch.items)
                    _take!(selectdim(Rn, ndims(Rn), j), _subband(e, coeffs, e.items[i].index), e.rbufs, c)
                end
            end
            src = Rn
        end
        mul!(bt.B[ch.plan], bt.fplans[ch.plan], src)
        _chunk_accumulate!(target, grid, bt, ch, bt.smasks[q], sbox)
    end
    g == 0 || _add_masked!(acc, e.pyramid_syn[g], Y, e)
    return acc
end

_take!(R, out, ::Nothing, c::Int) = copyto!(R, out)
_take!(R, out, ::Vector, c::Int) = _get_channel!(R, out, c)

# The chunk's masked spectra added into a (as a vector) and grid, scaled by
# `sbox[]` unless `nothing`.
_chunk_accumulate!(a, grid, bt, ch, M::AbstractMatrix, sbox) = _masked_column_sum!(a, bt.Bm[ch.plan], M, sbox)

function _chunk_accumulate!(a, grid, bt, ch, M::_SparseChunk, sbox)
    s = sbox === nothing ? true : sbox[]
    # Unchecked, as in `_chunk_apply!`; within a layer the grid points are distinct.
    for l in M.layers
        pts, src, val = view(M.pts, l), view(M.src, l), view(M.val, l)
        @inbounds view(a, pts) .+= (s .* val) .* view(bt.Bv, src)
    end
    return a
end

function _chunk_accumulate!(a, grid, bt, ch, M::_MaskRange, sbox)
    B = parent(bt.B[1])
    for (j, m) in enumerate(M.masks)
        _accumulate!(grid, m, selectdim(B, ndims(B), j), sbox)
    end
    return a
end

# a .+= s .* Σⱼ M[:, j] .* B[:, j] (s = `sbox[]`; 1 for `nothing`), as one
# broadcast over the rows: one kernel on a device, with no temporary (a matrix-vector product with a vector of ones
# allocates a scalar on the device per call, which a CUDA graph cannot capture,
# and is 2–4× slower on an A100).
function _masked_column_sum!(a::AbstractVector, B::AbstractMatrix, M::AbstractMatrix, sbox = nothing)
    axes(B) == axes(M) && axes(B, 1) == axes(a, 1) ||
        throw(DimensionMismatch("column sum of $(size(B)) and $(size(M)) into $(size(a))"))
    if sbox === nothing
        a .+= _masked_row_sum.(Ref(B), Ref(M), axes(a, 1))
    else
        s = sbox[]
        a .+= s .* _masked_row_sum.(Ref(B), Ref(M), axes(a, 1))
    end
    return a
end

# Σⱼ M[i, j] · B[i, j]; the row i lies in both by the check above.
function _masked_row_sum(B, M, i)
    s = zero(eltype(B))
    for j in axes(B, 2)
        s += @inbounds M[i, j] * B[i, j]
    end
    return s
end

# ── Chunk size ────────────────────────────────────────────────────────────────

# The largest stack the tuner tries, in spectrum samples.
const _TUNE_MAX_SAMPLES = 2^23

"""
    mask_bank_tune(e::MaskBankEngine, coeffs, x) -> MaskBankEngine

The engine `e`, with the chunk length of its chunked paths measured fastest on
this device; `e` itself if it was built without a `planner` (a host engine,
which threads over its outputs instead).  The default chunk length follows from
`chunk_samples` and the grid size alone.  This times a forward and an inverse
transform of `x` through `coeffs` (both overwritten) one output at a time and
with chunks of powers of two outputs up to `$(_TUNE_MAX_SAMPLES)` spectrum samples,
each with the synthesis chunked or not (when `e` has a `forward_planner`), and
keeps the current setting unless another is 5 % faster.  Meanwhile it
holds the stacks of one more chunk length.  The returned engine shares its
banks with `e`; use it in place of `e`.
"""
function mask_bank_tune(e::MaskBankEngine, coeffs, x::AbstractArray)
    e.tuning === nothing && return e
    planner, forward_planner, output = e.tuning
    L = length(e.X)
    kmax = min(length(e.items), _TUNE_MAX_SAMPLES ÷ L)
    y = similar(x)
    current = (_chunk_length(e.batch), _chunked_synthesis(e.batch))
    best, tbest = current, _time_round(e, coeffs, x, y)
    build(k, synthesis; adopt) = k < 2 ? nothing : _mask_bank_batch(
            e.banks, e.pyramid_ana, e.items, e.X, e.groups[1], output, planner,
            synthesis ? forward_planner : nothing, k * L; adopt, split = e.rbufs !== nothing, X2 = e.X2
        )
    # Each chunk length with and (when the engine has a forward planner)
    # without the chunked synthesis, which loses to the loop on large grids.
    for k in unique!([1; filter(<(kmax), 2 .^ (1:30)); kmax]), synthesis in (forward_planner === nothing || k < 2 ? (false,) : (true, false))
        candidate = (k, synthesis)
        candidate == current && continue
        bt = build(k, synthesis; adopt = false)
        k >= 2 && bt === nothing && continue
        t = _time_round(_with_batch(e, bt), coeffs, x, y)
        _release!(bt)
        t < 0.95 * tbest && ((best, tbest) = (candidate, t))
    end
    best == current && return e
    return _with_batch(e, build(best...; adopt = true))
end

_chunked_synthesis(bt::_MaskBankBatch) = bt.smasks !== nothing
_chunked_synthesis(::Nothing) = false

_with_batch(e::MaskBankEngine, bt) = MaskBankEngine(
    e.pyramid_ana, e.pyramid_syn, e.coarse_ana, e.coarse_syn, e.banks, e.items, e.X, e.buffers, e.groups,
    e.partials, e.pfwd, e.pinv, e.pbwd, e.scale, e.sbox, e.fold, e.post, e.rbufs, e.X2, e.rbufs2,
    e.partials2, e.groups2, e.space, e.sbufs, e.tuning, bt, e.schunks
)

# The shortest of a few forward-and-inverse rounds, in seconds, after a warm-up.
function _time_round(e::MaskBankEngine, coeffs, x, y)
    round!() = (mask_bank_forward!(coeffs, x, e; threaded = false); mask_bank_inverse!(y, coeffs, e; threaded = false); _sync(y))
    round!()
    return minimum(_ -> (t = time_ns(); round!(); (time_ns() - t) / 1.0e9), 1:5)
end

# Waits for the device: reads one element of `a` back to the host.
_sync(a::AbstractArray) = (copyto!(Vector{eltype(a)}(undef, 1), 1, vec(a), 1, 1); nothing)

# Frees the device memory of a chunked path that is not kept (built without
# adopting its stacks, so nothing else refers to them).
function _release!(bt::_MaskBankBatch)
    foreach(_free, bt.stacks)
    # B, R and R2 hold views of one stack each: free the stacks they view.
    for s in (bt.B, bt.R, bt.R2)
        s === nothing || isempty(s) || _free(parent(first(s)))
    end
    return nothing
end

_free(a) = (ismutable(a) && finalize(a); nothing)

_release!(::Nothing) = nothing
