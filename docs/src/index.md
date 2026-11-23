```@meta
CurrentModule = MultiscaleFilterBanks
```

# MultiscaleFilterBanks.jl

The shared core of a family of multiscale, multidirectional transforms:
[Contourlets.jl](https://github.com/hakkelt/Contourlets.jl) (2-D),
[Surfacelets.jl](https://github.com/hakkelt/Surfacelets.jl) (3-D) and
[Shearlets.jl](https://github.com/hakkelt/Shearlets.jl) (2-D and 3-D). Such a
transform splits an image or volume by scale, like a wavelet transform, and
splits each scale further by direction, so that one subband holds the edges of
one scale and one orientation.

This package is for authors of such transforms. It provides:

- biorthogonal low-pass filter pairs ([`FilterPair`](@ref), [`CDF97`](@ref)) and the
  filters and frequency responses of the nonsubsampled pyramid built from them;
- the mask-bank engine ([`MaskBankEngine`](@ref)), which runs a pyramid and
  directional filter banks as products on the DFT grid, in any dimension, on CPU
  or GPU arrays;
- a threaded loop over independent work items ([`foreach_chunk`](@ref)) that
  respects an enclosing NestedThreading.jl thread budget;
- element-type rules, boundary extension and host-or-device checks.

## Installation

MultiscaleFilterBanks.jl is not registered. Clone it and develop it into your
environment:

```bash
git clone https://github.com/hakkelt/MultiscaleFilterBanks.jl MultiscaleFilterBanks
```

```julia
using Pkg
Pkg.develop(path = "MultiscaleFilterBanks")
```

## Example

The package exports nothing; import the names you use:

```jldoctest
julia> using MultiscaleFilterBanks: CDF97, nsp_atrous_filters

julia> length(CDF97.h), length(CDF97.g)   # analysis and synthesis low-pass taps
(9, 7)

julia> h, g = nsp_atrous_filters(CDF97, 2);   # filters of pyramid level 2

julia> length(h), sum(g) ≈ 1                 # one zero between taps; g has unit DC gain
(17, true)
```

## Contents

- How-to guides: [build a transform on the engine](@ref howto-engine),
  [choose and write mask kinds](@ref howto-masks),
  [work with filter pairs](@ref howto-filters),
  [thread a transform](@ref howto-threading),
  [run on a GPU](@ref howto-gpu).
- Explanation: [filter pairs and pyramids](@ref theory),
  [how the engine computes](@ref engine-explained).
- Reference: [API](@ref api).
