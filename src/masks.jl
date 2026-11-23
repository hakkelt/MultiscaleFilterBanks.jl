# Masks on the DFT grid of the mask-bank engine.  The engine reaches a mask only
# through `mask_apply!`, `mask_accumulate!` and `mask_scale!`, so a mask is
# anything with methods for them: a dense array (any `AbstractArray` the size of
# the grid), a `SparseMask` stored on its support, a `ProductMask` of factors
# that broadcast over the grid, or the `IdentityMask`.  The last two hold masks whose dense arrays would
# not fit in memory: band-limited masks with small supports, and separable or
# partly separable masks in 3-D.

"""
    SparseMask(dims, idx, val)

A mask on a grid of size `dims` that is zero off its support: the values `val`
at the linear indices `idx` (distinct, within the grid); `dims` is a tuple of
integers.  The grid is 1-based: the mask applies only to arrays with one-based
axes.  `idx` and `val` may be device arrays; the indices are checked once,
here.  `SparseMask{N, I, V}(dims, idx, val)` converts the arguments to those
types.

A [`MaskBankEngine`](@ref) applies it as a gather and a scatter over the
support, so a mask with a small support costs memory and time in proportion to
it.
"""
struct SparseMask{N, I <: AbstractVector{<:Integer}, V <: AbstractVector{<:Number}}
    dims::NTuple{N, Int}
    idx::I
    val::V
    function SparseMask{N, I, V}(dims, idx, val) where {N, I <: AbstractVector{<:Integer}, V <: AbstractVector{<:Number}}
        length(dims) == N || throw(DimensionMismatch("a SparseMask{$(N)} needs $(N) grid sizes, got $(dims)"))
        dims = NTuple{N, Int}(dims)
        length(idx) == length(val) ||
            throw(DimensionMismatch("a SparseMask needs a value per index: $(length(idx)) indices, $(length(val)) values"))
        host = idx isa Array ? idx : Array(idx)
        all(i -> 1 <= i <= prod(dims), host) ||
            throw(ArgumentError("the indices of a SparseMask must lie in the grid of size $(dims)"))
        allunique(host) || throw(ArgumentError("the indices of a SparseMask must be distinct"))
        return new{N, I, V}(dims, idx, val)
    end
end

SparseMask(dims::Tuple{Vararg{Integer, N}}, idx::AbstractVector{<:Integer}, val::AbstractVector{<:Number}) where {N} =
    SparseMask{N, typeof(idx), typeof(val)}(dims, idx, val)

Base.size(M::SparseMask) = M.dims

"""
    ProductMask(factors::AbstractArray...)

The pointwise product of `factors` (a tuple of arrays, or the arrays as separate
arguments), arrays that broadcast to the grid (each may have singleton axes; at
least one, an `ArgumentError` otherwise): a separable or partly separable mask
held as its factors, never formed at full size.  A [`MaskBankEngine`](@ref) applies it as one fused
broadcast.
"""
struct ProductMask{F <: Tuple{Vararg{AbstractArray}}}
    factors::F
    function ProductMask{F}(factors) where {F <: Tuple{Vararg{AbstractArray}}}
        isempty(factors) && throw(ArgumentError("ProductMask needs at least one factor"))
        return new{F}(factors)
    end
end

ProductMask(factors::Tuple{Vararg{AbstractArray}}) = ProductMask{typeof(factors)}(factors)

"""
    IdentityMask()

The mask that is one everywhere on the grid.  As the synthesis mask of every
output of a group of a [`MaskBankEngine`](@ref) (`groups`, or `pyramid`
synthesis masks), it lets the engine sum the group's outputs in space and pay
one FFT per group instead of one per output.
"""
struct IdentityMask end

# The factors are a tuple of statically known length.
# lint-disable-next-line: Splatting
ProductMask(factors::AbstractArray...) = ProductMask(factors)


"""
    mask_apply!(Z, M, X[, s]) -> Z

`Z = M · X` on the grid, or `Z = s · M · X` with the scalar `s`, for the
mask `M` and arrays `Z`, `X` of the grid's size; zero off the support of a
[`SparseMask`](@ref).  `Z` and `X` may not be the same array.  Allocates
nothing on a device.  A mask kind of a downstream package adds methods for
this, [`mask_accumulate!`](@ref) and, to be a synthesis post-factor,
[`mask_scale!`](@ref), each with and without `s`; a [`MaskBankEngine`](@ref)
reaches a mask through these alone.  The engine checks that dense, sparse and
product masks fit its grid but cannot check a kind it does not know, whose
methods must handle arrays of the grid's size.
"""
function mask_apply! end

"""
    mask_accumulate!(A, M, F[, s]) -> A

`A += M · F` on the grid for the mask `M`, or `A += s · M · F` with the scalar
`s`; see [`mask_apply!`](@ref).  A [`MaskBankEngine`](@ref) whose synthesis
masks all have the method with `s` folds the normalization of the inverse
FFT into them; without it the engine scales in a pass of its own.
"""
function mask_accumulate! end

"""
    mask_scale!(A, M[, s]) -> A

`A = M · A` on the grid for the mask `M`, or `A = s · M · A` with the scalar
`s`; zero off the support of a [`SparseMask`](@ref), for which it allocates a
vector the size of the support (a [`MaskBankEngine`](@ref) whose post-factor is
a `SparseMask` applies it through one of its buffers instead).  This is how the
engine applies the post-factor of its synthesis.
"""
function mask_scale! end

# Dense masks.  The products are `@..` (FastBroadcast): Base's broadcast checks
# every axis for a singleton at run time, which keeps these same-size products
# from vectorizing.  Device arrays fall back to Base's broadcast.
# `@..` checks sizes but not axes: an offset array would be read as if it were 1-based.
mask_apply!(Z, M::AbstractArray, X) = (_check_axes(Z, M, X); @.. Z = M * X; Z)
mask_apply!(Z, M::AbstractArray, X, s) = (_check_axes(Z, M, X); @.. Z = s * M * X; Z)
mask_accumulate!(A, M::AbstractArray, F) = (_check_axes(A, M, F); @.. A += M * F; A)
mask_accumulate!(A, M::AbstractArray, F, s) = (_check_axes(A, M, F); @.. A += s * M * F; A)
mask_scale!(A, M::AbstractArray) = (_check_axes(A, M, A); @.. A = M * A; A)
mask_scale!(A, M::AbstractArray, s) = (_check_axes(A, M, A); @.. A = s * M * A; A)

_check_axes(A, M, B) = axes(A) == axes(M) == axes(B) ||
    throw(DimensionMismatch("a dense mask with axes $(axes(M)) applied to arrays with axes $(axes(A)) and $(axes(B))"))

mask_apply!(Z, ::IdentityMask, X) = (@.. Z = X; Z)
mask_apply!(Z, ::IdentityMask, X, s) = (@.. Z = s * X; Z)
mask_accumulate!(A, ::IdentityMask, F) = (@.. A += F; A)
mask_accumulate!(A, ::IdentityMask, F, s) = (@.. A += s * F; A)
mask_scale!(A, ::IdentityMask) = A
mask_scale!(A, ::IdentityMask, s) = (@.. A = s * A; A)

# Product masks: Base's broadcast, which expands the singleton axes.
mask_apply!(Z, M::ProductMask, X) = (Z .= (*).(M.factors...) .* X; Z)
mask_apply!(Z, M::ProductMask, X, s) = (Z .= s .* (*).(M.factors...) .* X; Z)
mask_accumulate!(A, M::ProductMask, F) = (A .+= (*).(M.factors...) .* F; A)
mask_accumulate!(A, M::ProductMask, F, s) = (A .+= s .* (*).(M.factors...) .* F; A)
mask_scale!(A, M::ProductMask) = (A .= (*).(M.factors...) .* A; A)
mask_scale!(A, M::ProductMask, s) = (A .= s .* (*).(M.factors...) .* A; A)

# Sparse masks.
mask_apply!(Z, M::SparseMask, X) = mask_apply!(Z, M, X, true)

function mask_apply!(Z, M::SparseMask, X, s)
    _check_grid(M, Z, X)
    fill!(Z, zero(eltype(Z)))
    _gather!(Z, M, X, s)
    return Z
end

mask_accumulate!(A, M::SparseMask, F) = mask_accumulate!(A, M, F, true)

function mask_accumulate!(A, M::SparseMask, F, s)
    _check_grid(M, A, F)
    _scatter_add!(A, M, F, s)
    return A
end

mask_scale!(A, M::SparseMask) = mask_scale!(A, M, true)

# The support's values are kept aside while A is zeroed.  The views are unchecked
# for the reason given at `_gather!` below.
function mask_scale!(A, M::SparseMask, s)
    _check_grid(M, A, A)
    v = @inbounds (s .* M.val) .* view(vec(A), M.idx)
    fill!(A, zero(eltype(A)))
    @inbounds view(vec(A), M.idx) .= v
    return A
end

# The support holds linear positions on the 1-based grid `M.dims`.
function _check_grid(M::SparseMask, A, B)
    Base.require_one_based_indexing(A, B)
    size(A) == size(B) == M.dims ||
        throw(DimensionMismatch("a SparseMask on a grid of size $(M.dims) applied to arrays of size $(size(A)) and $(size(B))"))
    return nothing
end

# On the host, loops over the support.
function _gather!(Z::Array, M::SparseMask{<:Any, <:Array, <:Array}, X::Array, s)
    idx, val = M.idx, M.val
    for k in eachindex(idx, val)
        i = idx[k]
        Z[i] = s * val[k] * X[i]
    end
    return Z
end

function _scatter_add!(A::Array, M::SparseMask{<:Any, <:Array, <:Array}, F::Array, s)
    idx, val = M.idx, M.val
    for k in eachindex(idx, val)
        i = idx[k]
        A[i] += s * val[k] * F[i]
    end
    return A
end

# On a device, one broadcast over indexed views.  The views skip their bounds
# check, which on a device reduces the index array and reads the result back, a
# synchronization per mask: the indices were checked against the grid when the
# mask was built, and the arrays against the grid above.
function _gather!(Z, M::SparseMask, X, s)
    @inbounds view(vec(Z), M.idx) .= (s .* M.val) .* view(vec(X), M.idx)
    return Z
end

function _scatter_add!(A, M::SparseMask, F, s)
    @inbounds view(vec(A), M.idx) .+= (s .* M.val) .* view(vec(F), M.idx)
    return A
end

# Whether the mask `M` fits the grid of `X` (a mask kind of another package
# passes unchecked).
_fits_grid(M::AbstractArray, X) = axes(M) == axes(X)
_fits_grid(M::SparseMask, X) = M.dims == size(X)
_fits_grid(M::ProductMask, X) =
    all(f -> ndims(f) <= ndims(X) && all(d -> size(f, d) in (1, size(X, d)), 1:ndims(f)), M.factors)
_fits_grid(M, X) = true
