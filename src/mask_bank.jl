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
# (the normalisation of a dual frame).
#
# The 1/N of the inverse FFT can ride on the bandpass and lowpass products
# (`pbwd`, `scale`): a normalised inverse plan scales in a pass of its own, which
# on a device is a kernel per subband.
#
# On a device the loop over outputs is bound by launches: a subband is two small
# kernels and one FFT too small to fill the device.  An engine built with a
# `planner` runs its analysis in chunks instead (`_MaskBankBatch`): the bank masks
# of a chunk's outputs are consecutive columns of one stack, so one product
# kernel forms all their spectra and one batched FFT transforms them, straight
# into the coefficients when the container stores the chunk's subbands as one
# array (`mask_bank_storage`).  The synthesis keeps the loop: there the batch gains
# little, and its column sum would allocate.
#
# The bank paths are broadcasts and FFTs only and allocate nothing on the
# device, which CUDA graph capture of a transform built on the engine relies on.
# A downstream package supplies the plans, the masks and `mask_bank_subband`
# methods for its coefficient container.

"""
    MaskItem(index::NTuple{N, Int}, pyramid::Int, bank::Int, channel::Int)

One output of a [`MaskBankEngine`](@ref): where it sits in the coefficient
container (`index`, passed to [`mask_bank_subband`](@ref)), the pyramid mask that
feeds it, and the bank and channel that split that mask.
"""
struct MaskItem{N}
    index::NTuple{N, Int}
    pyramid::Int
    bank::Int
    channel::Int
end

"""
    MaskBankEngine(pyramid_ana, pyramid_syn, coarse_ana, coarse_syn, banks, items, X, pfwd, pinv)

The precomputed masks, FFT plans and buffers of a nonsubsampled pyramid followed by
nonsubsampled directional banks, all on one DFT grid (the `rfft` half-space for
real data), in any dimension.

- `pyramid_ana[g]`, `pyramid_syn[g]`: the analysis and synthesis masks of pyramid
  bandpass `g`; `coarse_ana`, `coarse_syn` those of the lowpass.
- `banks`: directional banks, anything with `ana` and `syn` vectors of channel
  masks.

Each mask is a dense array the size of `X`, a [`SparseMask`](@ref), a
[`ProductMask`](@ref), or any mask kind with [`mask_apply!`](@ref) and
[`mask_accumulate!`](@ref) methods; the constructor checks that every mask fits
the grid of `X`.
- `items`: every output as a [`MaskItem`](@ref), with the items of one pyramid
  mask consecutive.
- `X`: the spectrum buffer; `pfwd` / `pinv`: single-threaded plans from data to
  spectrum and back.

With `X̂` the input spectrum, output `(g, b, k)` is
`ifft(banks[b].ana[k] · pyramid_ana[g] · X̂)` and the lowpass is
`ifft(coarse_ana · X̂)`; the synthesis sums the outputs back with the `syn` masks.
[`mask_bank_forward!`](@ref) and [`mask_bank_inverse!`](@ref) run the engine.
The constructor allocates one FFT buffer per task ([`n_tasks`](@ref)).

Keywords:
- `post`: a mask (dense or [`ProductMask`](@ref)) multiplying the synthesis sum
  before its inverse FFT, or `nothing` (the default) for none.  With analysis
  masks `Aᵢ` and synthesis masks `Aᵢ`, `post = 1 / Σᵢ Aᵢ²` makes the
  synthesis invert the analysis (the canonical dual frame).
- `pbwd`, `scale`: an unnormalised inverse plan (`plan_brfft`, `plan_bfft`) and
  its normalisation `1 / N` (`N` the number of data samples); the analysis then
  folds `scale` into its masked products instead of calling `pinv`, which saves
  a pass per output.  The synthesis keeps `pinv`.
- `planner`, `output`: analysis in chunks of outputs, for devices (needs `pbwd`).
  `planner(B, R)` returns the unnormalised plan `pbwd` would be for a stack `B`
  of spectra like `X` to a stack `R` of outputs like the array `output`, both
  with the chunk's outputs along a trailing axis.  The plan is also applied to
  slices of `mask_bank_storage(coeffs)`, which need not share `R`'s memory
  alignment (with FFTW, plan with `FFTW.UNALIGNED`).  A chunk is at most
  `chunk_samples` spectrum samples, outputs of one pyramid mask whose bank masks
  are stacked consecutively.  The engine stacks the distinct analysis masks of
  the banks once and, where the array type allows, replaces the banks' masks
  with views of the stack, so they take no more memory.  A planner returns
  `nothing` for arrays without batched plans; the engine then runs one output at
  a time, as it does when a pyramid or bank analysis mask is not a dense array.
  Leave `planner` unset for host arrays, where the threaded loop over outputs
  is faster.
"""
struct MaskBankEngine{C <: AbstractArray, GA <: AbstractVector, GS <: AbstractVector, KA, KS, B, N, P, Q, R, S <: Real, PO, BT}
    pyramid_ana::GA             # pyramid masks, input spectrum → bandpass g
    pyramid_syn::GS             # and back
    coarse_ana::KA              # input spectrum → lowpass
    coarse_syn::KS
    banks::Vector{B}            # directional banks (shared between groups where equal)
    items::Vector{MaskItem{N}}  # grouped by pyramid mask
    X::C                        # input spectrum / synthesis accumulator
    buffers::Vector{C}          # per task: FFT buffer (consumed by the inverse FFT)
    groups::Vector{C}           # per task: bandpass spectrum / directional sum of a group
    partials::Vector{C}         # per task ≥ 2: partial synthesis sum
    pfwd::P                     # single-threaded plans between data and spectrum
    pinv::Q
    pbwd::R                     # the analysis' inverse plan, normalised by `scale`
    scale::S
    post::PO                    # post-factor of the synthesis sum, or `nothing`
    batch::BT                   # `_MaskBankBatch`: the analysis in chunks, or `nothing`
end

function MaskBankEngine(
        pyramid_ana::AbstractVector, pyramid_syn::AbstractVector, coarse_ana, coarse_syn,
        banks::Vector{B}, items::Vector{MaskItem{N}}, X::C, pfwd, pinv;
        post = nothing, pbwd = nothing, scale::Real = 1, planner = nothing, output::Union{AbstractArray, Nothing} = nothing,
        chunk_samples::Int = DEFAULT_CHUNK_SAMPLES
    ) where {C <: AbstractArray, B, N}
    issorted(items; by = it -> it.pyramid) ||
        throw(ArgumentError("the items of one pyramid mask must be consecutive"))
    masks = Any[pyramid_ana..., pyramid_syn..., coarse_ana, coarse_syn]
    for bank in banks
        append!(masks, bank.ana)
        append!(masks, bank.syn)
    end
    for M in masks
        _fits_grid(M, X) || throw(DimensionMismatch("a mask does not fit the grid of size $(size(X)): $(summary(M))"))
    end
    post === nothing || (_fits_grid(post, X) && applicable(mask_scale!, X, post)) ||
        throw(ArgumentError("the post-factor must be a dense array or a ProductMask on the grid of size $(size(X))"))
    planner === nothing || (pbwd !== nothing && output !== nothing) ||
        throw(ArgumentError("an engine with a planner needs `pbwd` and `output`"))
    s = real(eltype(X))(pbwd === nothing ? 1 : scale)
    nt = n_tasks(X, length(items))
    groups = C[similar(X) for _ in 1:nt]
    batch = planner === nothing ? nothing : _mask_bank_batch(banks, pyramid_ana, items, X, groups[1], output, planner, chunk_samples)
    return MaskBankEngine(
        pyramid_ana, pyramid_syn, coarse_ana, coarse_syn, banks, items, X,
        C[similar(X) for _ in 1:nt], groups, C[similar(X) for _ in 2:nt],
        pfwd, pinv, something(pbwd, pinv), s, post, batch
    )
end

_n_engine_tasks(e::MaskBankEngine) = length(e.buffers)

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
    return size(A) == lead && pointer(A) == pointer(storage, (i - 1) * prod(lead) + 1)
end

# The slices `items` of `storage`, if the outputs of those items are them.
function _stored(storage, coeffs, e::MaskBankEngine, items::UnitRange{Int})
    storage === nothing && return nothing
    for i in items
        is_last_axis_slice(storage, mask_bank_subband(coeffs, e.items[i].index), i) || return nothing
    end
    return selectdim(storage, ndims(storage), items)
end

"""
    mask_bank_forward!(coeffs, x, e::MaskBankEngine, threaded::Bool) -> coeffs

Analysis of the dense input `x` into the subbands and lowpass of `coeffs`.  With
`threaded`, the outputs are split between tasks ([`foreach_chunk`](@ref)) unless
an enclosing NestedThreading budget forbids it ([`loop_threaded`](@ref)).
Allocates nothing.
"""
function mask_bank_forward!(coeffs, x::AbstractArray, e::MaskBankEngine, threaded::Bool)
    threaded = loop_threaded(threaded)
    X = e.X
    mul!(X, e.pfwd, x)
    if e.batch === nothing
        foreach_chunk(length(e.items), _n_engine_tasks(e), threaded) do range, t
            _mask_bank_forward_items!(coeffs, e, range, e.groups[t], e.buffers[t])
        end
    else
        _mask_bank_forward_batched!(coeffs, e, e.batch)
    end
    Z = e.buffers[1]
    mask_apply!(Z, e.coarse_ana, X, e.scale)
    mul!(mask_bank_coarse(coeffs), e.pbwd, Z)
    return coeffs
end

# Y = scale · (bandpass spectrum of pyramid mask g)
_bandpass!(Y, e::MaskBankEngine, g::Int) = mask_apply!(Y, e.pyramid_ana[g], e.X, e.scale)

# The outputs `e.items[range]`, with the task's group buffer Y (the bandpass
# spectrum, formed when the group changes) and FFT buffer Z.
function _mask_bank_forward_items!(coeffs, e::MaskBankEngine, range, Y, Z)
    g = 0
    for n in range
        it = e.items[n]
        if it.pyramid != g
            g = it.pyramid
            _bandpass!(Y, e, g)
        end
        mask_apply!(Z, e.banks[it.bank].ana[it.channel], Y)
        mul!(mask_bank_subband(coeffs, it.index), e.pbwd, Z)
    end
    return coeffs
end

"""
    mask_bank_inverse!(x, coeffs, e::MaskBankEngine, threaded::Bool) -> x

Synthesis of the subbands and lowpass of `coeffs` into the dense output `x`, the
inverse of [`mask_bank_forward!`](@ref) for masks that sum to one.  Threaded like
the analysis, with one partial sum per task ([`chunked_sum!`](@ref)), and
multiplied by the engine's `post` factor, if any, before the inverse FFT.
Allocates nothing.
"""
function mask_bank_inverse!(x::AbstractArray, coeffs, e::MaskBankEngine, threaded::Bool)
    threaded = loop_threaded(threaded)
    acc = e.X
    fill!(acc, zero(eltype(acc)))
    chunked_sum!(acc, e.partials, length(e.items), threaded) do a, range, t
        _mask_bank_inverse_items!(a, coeffs, e, range, e.buffers[t], e.groups[t])
    end
    F = e.buffers[1]
    mul!(F, e.pfwd, mask_bank_coarse(coeffs))
    mask_accumulate!(acc, e.coarse_syn, F)
    _post!(acc, e.post)
    mul!(x, e.pinv, acc)
    return x
end

# acc += the synthesis of the outputs `e.items[range]`, with the task's FFT buffer F
# and group buffer Y.
function _mask_bank_inverse_items!(acc, coeffs, e::MaskBankEngine, range, F, Y)
    g = 0
    for n in range
        it = e.items[n]
        if it.pyramid != g
            g == 0 || _add_masked!(acc, e.pyramid_syn[g], Y)
            fill!(Y, zero(eltype(Y)))
            g = it.pyramid
        end
        mul!(F, e.pfwd, mask_bank_subband(coeffs, it.index))
        mask_accumulate!(Y, e.banks[it.bank].syn[it.channel], F)
    end
    g == 0 || _add_masked!(acc, e.pyramid_syn[g], Y)
    return acc
end

_add_masked!(acc, P, Y) = mask_accumulate!(acc, P, Y)

_post!(acc, ::Nothing) = acc
_post!(acc, post) = mask_scale!(acc, post)

# ── Chunked analysis ──────────────────────────────────────────────────────────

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

The chunked analysis of a [`MaskBankEngine`](@ref): the distinct analysis masks
of its banks as the columns of stacks, the chunks, and per chunk length a
batched plan with the leading columns of the stacks `B` (spectra) and `R`
(outputs) it runs on.
"""
struct _MaskBankBatch{M <: AbstractMatrix, MV <: AbstractMatrix, BL <: AbstractArray, BM <: AbstractMatrix, RL <: AbstractArray, P, V <: AbstractVector}
    stacks::Vector{M}
    chunks::Vector{_MaskChunk}
    masks::Vector{MV}   # per chunk: its columns of its stack
    B::Vector{BL}       # per plan: the leading columns of the spectrum stack
    Bm::Vector{BM}      # the same, as (spectrum samples, outputs)
    R::Vector{RL}       # per plan: the leading columns of the output stack
    plans::Vector{P}
    Yv::V               # the group buffer as a vector
    Xv::V               # the input spectrum as a vector
    Pv::Vector{V}       # the pyramid masks as vectors
end

function _mask_bank_batch(
        banks::Vector, pyramid_ana::Vector, items::Vector{<:MaskItem}, X::AbstractArray, Y::AbstractArray, output::AbstractArray, planner, chunk_samples::Int
    )
    L = length(X)
    kmax = clamp(chunk_samples ÷ L, 1, length(items))
    kmax < 2 && return nothing
    # The stacks and the fused bandpass take dense masks only.
    all(P -> P isa AbstractArray, pyramid_ana) || return nothing
    all(bank -> all(m -> m isa AbstractArray, bank.ana), banks) || return nothing
    stacks, where = _stack_masks(banks)
    # Chunks: the outputs of one pyramid mask, cut where the next mask is not the
    # next column of the same stack, then into near-equal pieces of at most kmax.
    runs = Tuple{UnitRange{Int}, Int, Int}[]    # (items, stack, first column)
    for (n, it) in enumerate(items)
        sk, col = where[_ana_mask(banks, it)]
        if !isempty(runs)
            r, sr, cr = runs[end]
            if items[last(r)].pyramid == it.pyramid && sr == sk && cr + length(r) == col
                runs[end] = (first(r):n, sr, cr)
                continue
            end
        end
        push!(runs, (n:n, sk, col))
    end
    pieces = Tuple{UnitRange{Int}, Int, UnitRange{Int}}[]
    for (r, sk, c0) in runs, sub in even_chunks(length(r), kmax)
        push!(pieces, (r[sub], sk, (c0 - 1) .+ sub))
    end
    lens = sort!(unique!([length(p[1]) for p in pieces]); rev = true)
    k = first(lens)
    B = fill!(similar(X, (size(X)..., k)), zero(eltype(X)))
    R = fill!(similar(output, (size(output)..., k)), zero(eltype(output)))
    Bl = [leading_slices(B, l) for l in lens]
    Rl = [leading_slices(R, l) for l in lens]
    plans = [planner(b, r) for (b, r) in zip(Bl, Rl)]
    any(isnothing, plans) && return nothing
    _adopt_masks!(banks, stacks, where)
    Bm = reshape(B, L, k)
    group(r) = items[first(r)].pyramid
    per_group = [count(p -> group(p[1]) == group(r), pieces) for (r, _, _) in pieces]
    return _MaskBankBatch(
        stacks, [_MaskChunk(r, findfirst(==(length(r)), lens), m <= 2) for ((r, _, _), m) in zip(pieces, per_group)],
        [view(stacks[sk], :, cols) for (_, sk, cols) in pieces],
        Bl, [view(Bm, :, 1:l) for l in lens], Rl, plans, vec(Y), vec(X), [vec(P) for P in pyramid_ana]
    )
end

_ana_mask(banks::Vector, it::MaskItem) = banks[it.bank].ana[it.channel]

# The distinct analysis masks of the banks (by identity), as the columns of one
# stack per bank in channel order, and where each mask landed.  Banks share mask
# arrays where their channels are equal (TICT's half trees share the full tree's
# and the depth-1 tree's), so this is what keeps them shared once stacked.
function _stack_masks(banks::Vector)
    where = IdDict{Any, Tuple{Int, Int}}()
    m0 = first(first(banks).ana)
    stacks = typeof(similar(m0, (length(m0), 0)))[]
    for bank in banks
        fresh = eltype(bank.ana)[]
        for m in bank.ana
            get(where, m, nothing) === nothing || continue
            push!(fresh, m)
            where[m] = (length(stacks) + 1, length(fresh))
        end
        isempty(fresh) && continue
        S = similar(m0, (length(m0), length(fresh)))
        for (j, m) in enumerate(fresh)
            copyto!(view(S, :, j), vec(m))
        end
        push!(stacks, S)
    end
    return stacks, where
end

# The banks' analysis masks (and synthesis masks that are the same arrays)
# replaced by views of their stack columns, where a view has the masks' type;
# the masks are then held once.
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

# The analysis in chunks: per chunk one masked product of its stacked bank
# masks and one batched FFT into the coefficients, or into `R` and copied out.
function _mask_bank_forward_batched!(coeffs, e::MaskBankEngine, bt::_MaskBankBatch)
    Y = e.groups[1]
    storage = mask_bank_storage(coeffs)
    g = 0
    for (q, ch) in enumerate(bt.chunks)
        it = e.items[first(ch.items)]
        if ch.fused
            P, s = bt.Pv[it.pyramid], e.scale
            bt.Bm[ch.plan] .= bt.masks[q] .* (s .* P .* bt.Xv)
        else
            if it.pyramid != g
                g = it.pyramid
                _bandpass!(Y, e, g)
            end
            bt.Bm[ch.plan] .= bt.masks[q] .* bt.Yv
        end
        p, Bn = bt.plans[ch.plan], bt.B[ch.plan]
        dst = _stored(storage, coeffs, e, ch.items)
        if dst === nothing
            Rn = bt.R[ch.plan]
            mul!(Rn, p, Bn)
            for (j, i) in enumerate(ch.items)
                copyto!(mask_bank_subband(coeffs, e.items[i].index), selectdim(Rn, ndims(Rn), j))
            end
        else
            mul!(dst, p, Bn)
        end
    end
    return coeffs
end
