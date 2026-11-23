```@meta
CurrentModule = MultiscaleFilterBanks
```

# [Choose and write mask kinds](@id howto-masks)

A [`MaskBankEngine`](@ref) multiplies spectra by masks: arrays of weights on the
DFT grid of the input (the `rfft` half grid for real data). A mask can be any
of the kinds below, and the kinds can be mixed within one engine. The examples
use FFTW.jl and a small 1-D engine without a pyramid: every output is the
inverse FFT of the input spectrum times one mask.

```@example masks
using MultiscaleFilterBanks: MultiscaleFilterBanks, MaskBankEngine, MaskBank, MaskItem, SparseMask, ProductMask,
    IdentityMask, mask_bank_forward!, mask_bank_inverse!
using FFTW

n = 64
m = n ÷ 2 + 1                                # rfft bins
ω = range(0, π; length = m)
triangle(c) = max.(0, 1 .- abs.(ω .- c) ./ (π / 3))
ana = [triangle(c) for c in range(0, π; length = 4)]

struct Outputs
    o::Vector{Vector{Float64}}
end
MultiscaleFilterBanks.mask_bank_subband(c::Outputs, (k,)) = c.o[k]

x = randn(n)
X = zeros(ComplexF64, m)
plans = (pfwd = plan_rfft(x), pinv = plan_irfft(X, n))
nothing # hide
```

## Dense, sparse and separable masks

- A **dense** mask is an array with the axes of the spectrum buffer.
- A [`SparseMask`](@ref) stores only the nonzero values and their linear
  indices. It costs memory and time in proportion to its support, which suits
  band-limited masks.
- A [`ProductMask`](@ref) stores the factors of a separable or partly
  separable mask, arrays that broadcast to the grid (for example a column and a
  row in 2-D). The engine multiplies them on the fly, so a 3-D mask that would
  not fit in memory as a dense array can still be used.
- [`IdentityMask`](@ref)`()` is one everywhere. Use it as the synthesis mask of
  every output of a group (see [Groups](@ref howto-masks-groups) below).

## Masks that do not sum to one

Synthesis inverts analysis when the products of the analysis and synthesis
masks sum to one at every frequency. When they do not, pass `post`: a mask
that multiplies the synthesis sum before the inverse FFT. With the analysis
masks `Aₖ` also used for synthesis, `post = 1 / Σₖ Aₖ²` gives the canonical
dual frame. The second mask here is sparse:

```@example masks
support = findall(!iszero, ana[2])
masks = Any[ana[1], SparseMask((m,), support, ana[2][support]), ana[3], ana[4]]
post = 1 ./ sum(a .^ 2 for a in ana)

items = [MaskItem((k,), 0, 1, k) for k in 1:4]
engine = MaskBankEngine([MaskBank(masks)], items, X; plans..., post)
c = Outputs([zeros(n) for _ in 1:4])
mask_bank_forward!(c, x, engine)
maximum(abs, mask_bank_inverse!(similar(x), c, engine) - x)
```

## [Groups](@id howto-masks-groups)

Without a `pyramid`, the second field of a [`MaskItem`](@ref) names a group.
The `groups` keyword takes one synthesis mask per group, which the engine
applies once to the group's summed outputs. When every output of a group has
the bank synthesis mask `IdentityMask()`, the engine sums the outputs in the
signal domain and pays one FFT per group instead of one per output.

## A mask kind of your own

The engine reaches a mask only through three functions. A new kind needs
methods for them:

- [`mask_apply!`](@ref)`(Z, M, X)` and `mask_apply!(Z, M, X, s)`: `Z = M·X`, or `s·M·X`;
- [`mask_accumulate!`](@ref)`(A, M, F)` and `mask_accumulate!(A, M, F, s)`: `A += M·F`, or `s·M·F`;
- [`mask_scale!`](@ref)`(A, M)` and `mask_scale!(A, M, s)`: `A = M·A`, only if the kind is used as `post`.

The forms with a scalar `s` let the engine fold the normalization of an
unnormalized inverse FFT into the mask (the `pbwd` and `scale` keywords). The
engine checks that dense, sparse and product masks fit its grid, but it cannot
check a kind it does not know: the methods must handle arrays of the grid's size.

This kind shares one dense array between channels with different gains:

```@example masks
struct ScaledMask{M <: AbstractArray}
    mask::M
    gain::Float64
end
MultiscaleFilterBanks.mask_apply!(Z, M::ScaledMask, X) = (Z .= M.gain .* M.mask .* X; Z)
MultiscaleFilterBanks.mask_apply!(Z, M::ScaledMask, X, s) = (Z .= (s * M.gain) .* M.mask .* X; Z)
MultiscaleFilterBanks.mask_accumulate!(A, M::ScaledMask, F) = (A .+= M.gain .* M.mask .* F; A)
MultiscaleFilterBanks.mask_accumulate!(A, M::ScaledMask, F, s) = (A .+= (s * M.gain) .* M.mask .* F; A)

# The third mask is split into two channels whose squared gains sum to one.
masks = Any[ana[1], ana[2], ScaledMask(ana[3], 0.6), ScaledMask(ana[3], 0.8), ana[4]]
items = [MaskItem((k,), 0, 1, k) for k in 1:5]
engine = MaskBankEngine([MaskBank(masks)], items, X; plans..., post,
    pbwd = plan_brfft(X, n), scale = 1 / n)
c = Outputs([zeros(n) for _ in 1:5])
mask_bank_forward!(c, x, engine)
maximum(abs, mask_bank_inverse!(similar(x), c, engine) - x)
```
