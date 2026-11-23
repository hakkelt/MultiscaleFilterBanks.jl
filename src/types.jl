"""
    data_eltype(x::AbstractArray)
    data_eltype(T::Type{<:Number})

The element type a transform computes in for data `x` (or of element type `T`):
`float(T)`, so complex stays complex and integers become `Float64`.

Filters are always real; transforms take `Td = data_eltype(x)` for the data and
`Tf = filter_eltype(Td)` for the filters, so complex data is filtered by real
kernels (complex × real, never complex × complex).  That keeps every transform
exactly real-linear.
"""
data_eltype(x::AbstractArray) = float(eltype(x))
data_eltype(::Type{T}) where {T <: Number} = float(T)

"""
    filter_eltype(Td::Type{<:Number})

The real filter precision for data of element type `Td`: `real(float(Td))`
(`ComplexF32` → `Float32`).  See [`data_eltype`](@ref).

```jldoctest
julia> using MultiscaleFilterBanks: data_eltype, filter_eltype

julia> Td = data_eltype(rand(ComplexF32, 4, 4))
ComplexF32 (alias for Complex{Float32})

julia> filter_eltype(Td)
Float32
```
"""
filter_eltype(::Type{Td}) where {Td <: Number} = real(float(Td))

"""
    ReadOnlyTaps(v::AbstractVector)
    ReadOnlyTaps{T}(v::AbstractVector)

A copy of the vector `v` (with element type `T`, default `eltype(v)`) that cannot
be written to: the filter taps of a [`FilterPair`](@ref), so a pair, the shared
[`CDF97`](@ref) and the other filters downstream packages share cannot change
after they are built.  Assigning to an element throws an `ArgumentError`.  It is
an ordinary `AbstractVector` otherwise; `copy` or `collect` gives a mutable
`Vector`.  `v` must be indexed from 1 (an `ArgumentError` otherwise), so a
filter's taps and its center tap are placed by position.

```jldoctest
julia> using MultiscaleFilterBanks: ReadOnlyTaps

julia> t = ReadOnlyTaps([0.25, 0.5, 0.25]);

julia> sum(t), copy(t) isa Vector{Float64}
(1.0, true)

julia> t[1] = 1.0
ERROR: ArgumentError: a ReadOnlyTaps vector (such as the taps of a FilterPair) is read-only; build a new object from a modified copy instead
[...]
```
"""
struct ReadOnlyTaps{T} <: AbstractVector{T}
    data::Vector{T}
    ReadOnlyTaps{T}(v::AbstractVector) where {T} = (Base.require_one_based_indexing(v); new{T}(Vector{T}(v)))
end

ReadOnlyTaps(v::AbstractVector) = ReadOnlyTaps{eltype(v)}(v)

Base.size(t::ReadOnlyTaps) = size(t.data)
Base.IndexStyle(::Type{<:ReadOnlyTaps}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(t::ReadOnlyTaps, i::Int) = t.data[i]
Base.setindex!(::ReadOnlyTaps, v, i::Int) =
    throw(ArgumentError("a ReadOnlyTaps vector (such as the taps of a FilterPair) is read-only; build a new object from a modified copy instead"))
Base.copy(t::ReadOnlyTaps) = copy(t.data)

"""
    FilterPair(h::AbstractVector, g::AbstractVector)
    FilterPair{T}(h, g)

A 1-D biorthogonal filter pair holding an analysis (`h`) and synthesis (`g`) low-pass
filter vector.  Both filters are stored as coefficient vectors whose center tap is at
index `ceil(Int, length/2)` (1-based Julia indexing).  `T <: AbstractFloat` is the
element type, by default `float` of the promoted element types of `h` and `g`;
the fields `h` and `g` are [`ReadOnlyTaps`](@ref).  Empty filters, and filters
not indexed from 1, throw an `ArgumentError`.

Give odd, symmetric filters, so that the pyramid does not shift the image.  By
the convention of [`CDF97`](@ref), `h` has DC gain 1 (its taps sum to 1) and
`g` has DC gain 2, which compensates the ×2 upsampling of the decimated
pyramid; [`nsp_atrous_filters`](@ref) halves `g` for the nonsubsampled one.

The pair drives the pyramid stage of the downstream transforms: `h` produces the
coarse approximation, and `g` predicts the input from it, so that the difference
is a bandpass (the Laplacian pyramid of Burt and Adelson [1]).  Adding the
prediction back reconstructs the input for any pair.  Do and Vetterli [2] show
that the pyramid is a frame, tight for orthogonal filters, and give a projection
reconstruction that is more robust to noise than the usual one.  Its nonsubsampled (à trous)
form is the pyramid of the nonsubsampled contourlet transform [3].

# Examples
```jldoctest
julia> using MultiscaleFilterBanks: FilterPair

julia> spline = FilterPair([1, 2, 1] ./ 4, [1, 2, 1] ./ 2);   # linear spline pair

julia> sum(spline.h), sum(spline.g), eltype(spline)
(1.0, 2.0, Float64)
```

The pair copies the filters into [`ReadOnlyTaps`](@ref) vectors: it cannot be
changed after it is built, and two pairs are `==` (and hash alike) when their
taps are equal.

# References
1. P. J. Burt and E. H. Adelson, "The Laplacian Pyramid as a Compact Image Code",
   *IEEE Transactions on Communications*, 31(4):532–540, 1983.
   [doi:10.1109/TCOM.1983.1095851](https://doi.org/10.1109/TCOM.1983.1095851)
2. M. N. Do and M. Vetterli, "Framing Pyramids", *IEEE Transactions on Signal
   Processing*, 51(9):2329–2342, 2003.
   [doi:10.1109/TSP.2003.815389](https://doi.org/10.1109/TSP.2003.815389)
3. A. L. da Cunha, J. Zhou, and M. N. Do, "The Nonsubsampled Contourlet Transform:
   Theory, Design, and Applications", *IEEE Transactions on Image Processing*,
   15(10):3089–3101, 2006.
   [doi:10.1109/TIP.2006.877507](https://doi.org/10.1109/TIP.2006.877507)
"""
struct FilterPair{T <: AbstractFloat}
    h::ReadOnlyTaps{T}   # analysis (low-pass)
    g::ReadOnlyTaps{T}   # synthesis (low-pass)
    function FilterPair{T}(h, g) where {T <: AbstractFloat}
        isempty(h) && throw(ArgumentError("FilterPair: the analysis filter h is empty"))
        isempty(g) && throw(ArgumentError("FilterPair: the synthesis filter g is empty"))
        return new{T}(ReadOnlyTaps{T}(h), ReadOnlyTaps{T}(g))
    end
end

FilterPair(h::AbstractVector, g::AbstractVector) = FilterPair{float(promote_type(eltype(h), eltype(g)))}(h, g)

Base.eltype(::FilterPair{T}) where {T} = T

Base.:(==)(a::FilterPair, b::FilterPair) = a.h == b.h && a.g == b.g
Base.hash(fp::FilterPair, h::UInt) = hash(fp.g, hash(fp.h, hash(FilterPair, h)))
