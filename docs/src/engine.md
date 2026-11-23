```@meta
CurrentModule = MultiscaleFilterBanks
```

# [How the engine computes](@id engine-explained)

The [`MaskBankEngine`](@ref) computes a nonsubsampled multiscale, multidirectional
transform: a pyramid that splits the input by scale, followed by directional
filter banks that split each scale by orientation. "Nonsubsampled" means that
nothing is decimated, so every output has the size of the input, and
shifting the input shifts every output by the same amount.

With periodic boundaries, convolution is a pointwise product on the DFT grid.
So the engine describes every filter by its **mask**, the filter's frequency
response sampled on the grid, and computes each output with one product and one
inverse FFT:

![Data flow of the engine's analysis](assets/engine_flow.svg)

## Analysis

With `X̂` the FFT of the input, `P_g` the analysis mask of pyramid
bandpass `g`, `D_{b,k}` that of channel `k` of directional bank `b` and
`L` that of the lowpass, the outputs are

```math
y_{g,b,k} = \mathcal F^{-1}\bigl(D_{b,k}\, P_g\, \hat X\bigr), \qquad
y_\text{low} = \mathcal F^{-1}\bigl(L\, \hat X\bigr).
```

Each output is a [`MaskItem`](@ref) that names `g`, `b` and `k`. The engine
forms the bandpass spectrum `P_g X̂` once and reuses it for every channel of that
level. Without a pyramid, `P_g` is one and each output has a single mask.

## Synthesis

The synthesis applies the synthesis masks (marked with a tilde) and sums:

```math
\hat X' = \sum_g \tilde P_g \sum_{b,k} \tilde D_{b,k}\, \mathcal F(y_{g,b,k})
        + \tilde L\, \mathcal F(y_\text{low}), \qquad x' = \mathcal F^{-1}\bigl(Q\, \hat X'\bigr),
```

where `Q` is the optional post-factor (`post`), one if not given. The result
equals the input when, at every frequency,

```math
Q \Bigl(\sum_{g,b,k} \tilde P_g \tilde D_{b,k} D_{b,k} P_g + \tilde L L\Bigr) = 1 .
```

The nonsubsampled pyramid of a filter pair meets this with `Q = 1`: its masks
telescope to one ([Filter pairs and pyramids](@ref theory)). A frame whose
synthesis masks equal its analysis masks `A_i` meets it with
`Q = 1 / \sum_i A_i^2`, which gives the canonical dual frame.

When all outputs of a level have the synthesis mask [`IdentityMask`](@ref), the
inner sum is a sum of the outputs themselves. The engine then adds them in the
signal domain and takes one FFT per level and task instead of one per output.

## Real and complex data

For real data the engine works on the half spectrum of `rfft`. A mask that is
even in frequency, `M(-ω) = M(ω)`, then gives real outputs.

Complex data can run in two ways. With complex plans (`fft`), the masks cover
the full grid. With `split_complex = true` and real plans, the real and
imaginary parts run as two real channels through the same half-spectrum masks.
Then the transform is real-linear bit for bit:

```math
T(a + i b) = T(a) + i\,T(b).
```

## Cost

The analysis costs one forward FFT, then per output one masked product and one
inverse FFT. The synthesis costs one FFT and one masked product per output
(or per level, see above) and one inverse FFT. On the host, the outputs are
split between threads. On a device, outputs can be processed in chunks, each
with one batched FFT ([Run on a GPU](@ref howto-gpu)). Masks stored as
[`SparseMask`](@ref) or [`ProductMask`](@ref) keep memory low for band-limited
or separable masks ([Choose and write mask kinds](@ref howto-masks)).
