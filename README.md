# MultiscaleFilterBanks.jl

[![CI](https://github.com/hakkelt/MultiscaleFilterBanks.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/hakkelt/MultiscaleFilterBanks.jl/actions/workflows/CI.yml)
[![Lint](https://github.com/hakkelt/MultiscaleFilterBanks.jl/actions/workflows/lint.yml/badge.svg?branch=master)](https://github.com/hakkelt/MultiscaleFilterBanks.jl/actions/workflows/lint.yml)
[![Documentation (stable)](https://img.shields.io/badge/docs-stable-blue.svg)](https://hakkelt.github.io/MultiscaleFilterBanks.jl/stable/)
[![Documentation (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://hakkelt.github.io/MultiscaleFilterBanks.jl/dev/)
[![Coverage](https://codecov.io/gh/hakkelt/MultiscaleFilterBanks.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/hakkelt/MultiscaleFilterBanks.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)
[![Runic](https://img.shields.io/badge/code%20style-runic-blue.svg)](https://github.com/fredrikekre/Runic.jl)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/hakkelt/Shearlets.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/hakkelt/Shearlets.jl/actions/workflows/CI.yml)
[![Lint](https://github.com/hakkelt/Shearlets.jl/actions/workflows/lint.yml/badge.svg?branch=master)](https://github.com/hakkelt/Shearlets.jl/actions/workflows/lint.yml)
[![Documentation (stable)](https://img.shields.io/badge/docs-stable-blue.svg)](https://hakkelt.github.io/Shearlets.jl/stable/)
[![Documentation (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://hakkelt.github.io/Shearlets.jl/dev/)
[![Coverage](https://codecov.io/gh/hakkelt/Shearlets.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/hakkelt/Shearlets.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)
[![Runic](https://img.shields.io/badge/code%20style-runic-blue.svg)](https://github.com/fredrikekre/Runic.jl)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

The shared core of a family of multiscale, multidirectional transforms for
images and volumes: [Contourlets.jl](https://github.com/hakkelt/Contourlets.jl)
(2-D), [Surfacelets.jl](https://github.com/hakkelt/Surfacelets.jl) (3-D) and
[Shearlets.jl](https://github.com/hakkelt/Shearlets.jl) (2-D and 3-D). Such a
transform splits an image by scale, like a wavelet transform, and splits each
scale further by direction.

This package is for writing such transforms. It provides biorthogonal filter
pairs and the nonsubsampled pyramid built from them, an engine that runs a
pyramid and directional filter banks as products on the DFT grid (any dimension,
CPU or GPU), and threading helpers. Users of the transforms do not need to load
it: Contourlets.jl and Shearlets.jl re-export its filter types.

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

```julia
using MultiscaleFilterBanks: CDF97, nsp_atrous_filters

h, g = nsp_atrous_filters(CDF97, 2)   # filters of level 2 of the nonsubsampled pyramid
length(h)                             # 17: the 9 taps of CDF97.h with zeros between them
```

The [documentation](https://hakkelt.github.io/MultiscaleFilterBanks.jl/stable/)
has how-to guides (building a transform on the engine, mask kinds, threading,
GPUs), explanations of the pyramid and the engine, and the API reference.

## License

MIT; see [`LICENSE`](LICENSE). Third-party notices are in [`NOTICE`](NOTICE).

## Disclaimer

This package was created by [Claude](https://claude.com/claude-code), Anthropic's
AI model, under the direction of the author.
