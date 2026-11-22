# ── Host or device ─────────────────────────────────────────────────────────────

"""
    storage_array(x::AbstractArray) -> AbstractArray

The array that holds the data of `x`: `x` itself, or for a wrapper (a view,
reshape, transpose, `PermutedDimsArray`, …) the innermost array its `parent`
chain reaches.
"""
storage_array(x::AbstractArray) = (p = parent(x)) === x ? x : storage_array(p)

"""
    is_device_array(x::AbstractArray) -> Bool

Whether the data of `x` lives on a device: its [`storage_array`](@ref) is a
`GPUArraysCore.AbstractGPUArray` (`CuArray`, `ROCArray`, `MtlArray`,
`CLArray`, `JLArray`, …).  Every other array, `BitArray`s, ranges and sparse
arrays included, is a host array.

```jldoctest
julia> using MultiscaleFilterBanks: is_device_array

julia> is_device_array(view(reshape(1.0:16.0, 4, 4), 1:2, :))
false
```
"""
is_device_array(x::AbstractArray) = storage_array(x) isa AbstractGPUArray

"""
    is_device_array(A::Type{<:AbstractArray}) -> Bool

Whether arrays of type `A` are device arrays: `A <: AbstractGPUArray`.  A
wrapper type is not unwrapped; pass an instance to follow the parent chain.
"""
is_device_array(::Type{A}) where {A <: AbstractArray} = A <: AbstractGPUArray

"""
    storage_type(x::AbstractArray) -> Type

The array type of the [`storage_array`](@ref) of `x` without its parameters
(`CuArray` for a view of a `CuArray{Float32, 3}`): the destination to give
`Adapt.adapt` when moving tables of several element types and dimensions to
the device of `x`.
"""
storage_type(x::AbstractArray) = typeof(storage_array(x)).name.wrapper
