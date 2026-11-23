```@meta
CurrentModule = MultiscaleFilterBanks
```

# [Work with filter pairs](@id howto-filters)

A [`FilterPair`](@ref) holds two 1-D low-pass filters: the analysis filter `h`
and the synthesis filter `g` of a Laplacian pyramid. The pyramid filters the
input with `h` to get a coarse approximation, predicts the input from it with
`g`, and keeps the prediction error as the bandpass. [Filter pairs and
pyramids](@ref theory) explains the method.

## Make a pair

```@example filters
using MultiscaleFilterBanks: FilterPair, CDF97, nsp_atrous_filters, nsp_responses, centered_dtft,
    clamp_idx, data_eltype, filter_eltype

spline = FilterPair([1, 2, 1] ./ 4, [1, 2, 1] ./ 2)   # linear spline pair
```

The center tap of a filter is at index `(length + 1) ÷ 2`. For a pyramid
that does not shift the image, give odd, symmetric filters. Following the
convention of [`CDF97`](@ref), `h` has DC gain 1 (its taps sum to 1) and `g`
has DC gain 2, which compensates the ×2 upsampling of the decimated pyramid.
The pair copies the taps into read-only vectors, so it cannot change after it
is built; two pairs with equal taps are `==`.

The downstream transforms take a pair as a keyword, for example
`NSCT(; lp_filters = spline)` in Contourlets.jl and
`NSSTShearlets(; pyramid = spline)` in Shearlets.jl.

## Get the filters of a pyramid level

The nonsubsampled pyramid does not decimate. Instead, level `j` uses the
filters upsampled by `2^(j - 1)` (zeros between the taps) and the synthesis
filter halved, since there is no upsampling to compensate.
[`nsp_atrous_filters`](@ref) returns both, in the precision you ask for:

```@example filters
h3, g3 = nsp_atrous_filters(Float32, CDF97, 3)
length(h3), sum(g3)
```

To filter in the signal domain, extend the input beyond its borders.
[`clamp_idx`](@ref) maps an index outside `1:n` back into it for symmetric
or periodic extension; for `:zero` it leaves the index unchanged and the caller
reads zeros outside `1:n`. One level of the nonsubsampled pyramid in 1-D, applied
to a linear ramp, which has no bandpass content away from the borders:

```@example filters
function filter_symmetric(x, f)
    c = (length(f) + 1) ÷ 2
    return [sum(f[l] * x[clamp_idx(i + l - c, length(x), Val(:symmetric))] for l in eachindex(f))
        for i in eachindex(x)]
end

x = collect(range(0.0, 1.0; length = 64))
h1, g1 = nsp_atrous_filters(CDF97, 1)
coarse = filter_symmetric(x, h1)
bandpass = x - filter_symmetric(coarse, g1)
maximum(abs, bandpass[10:55])
```

## Get frequency responses

[`centered_dtft`](@ref) evaluates the frequency response of a filter at one
frequency, with the phase of a centered filter. [`nsp_responses`](@ref) gives
the products of these responses that make up the masks of a `J`-level
nonsubsampled pyramid on the bins of an `n`-point DFT axis:

```@example filters
abs(centered_dtft(CDF97.h, 0.0)), abs(centered_dtft(CDF97.h, π))
```

```@example filters
a, gh, s = nsp_responses(spline, 2, 8)
length(a), length(gh), length(s)
```

[Build a transform on the mask-bank engine](@ref howto-engine) turns them into
2-D masks.

## Choose element types

Filters are real; data may be real or complex. Compute in
[`data_eltype`](@ref) of the data and build the filters in its
[`filter_eltype`](@ref), so complex data is filtered by real filters at the
data's precision:

```@example filters
z = rand(ComplexF32, 4, 4)
Td = data_eltype(z)
Td, filter_eltype(Td)
```
