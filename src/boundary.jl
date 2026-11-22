"""
    clamp_idx(i, n, Val(mode)) -> Int

Fold the index `i` into `1:n` for the boundary extension `mode` of a signal of
length `n`:

- `:symmetric`: whole-sample symmetric, the edge sample is not repeated
  (`x[2], x[1], x[2], x[3], …`);
- `:periodic`: `mod1(i, n)`;
- `:zero`: `i` unchanged; the caller treats indices outside `1:n` as zeros.

The mode is a `Val` so each caller is specialized, with no per-sample dispatch.
`i` and `n` are `Int`; any other mode, or other index types, throw an
`ArgumentError`.

```jldoctest
julia> using MultiscaleFilterBanks: clamp_idx

julia> [clamp_idx(i, 4, Val(:symmetric)) for i in -1:6]
8-element Vector{Int64}:
 3
 2
 1
 2
 3
 4
 3
 2
```
"""
function clamp_idx end

@inline function clamp_idx(i::Int, n::Int, ::Val{:symmetric})::Int
    1 <= i <= n && return i
    n == 1 && return 1
    p = 2 * (n - 1)
    m = mod(i - 1, p)
    return n - abs(m - (n - 1))
end

@inline function clamp_idx(i::Int, n::Int, ::Val{:periodic})::Int
    return mod(i - 1, n) + 1
end

@inline function clamp_idx(i::Int, n::Int, ::Val{:zero})::Int
    return i
end

function clamp_idx(i, n, ::Val{B}) where {B}
    B in (:symmetric, :periodic, :zero) &&
        throw(ArgumentError("clamp_idx: i and n must be `Int`, got $(typeof(i)) and $(typeof(n))"))
    throw(ArgumentError("unknown boundary mode $(repr(B)); use :symmetric, :periodic or :zero"))
end
