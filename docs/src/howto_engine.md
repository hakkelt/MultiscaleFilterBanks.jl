```@meta
CurrentModule = MultiscaleFilterBanks
```

# [Build a transform on the mask-bank engine](@id howto-engine)

This guide builds a small 2-D nonsubsampled directional transform: a three-level
pyramid, then four directions per level. The [`MaskBankEngine`](@ref) runs it.
The engine takes the transform as masks on the DFT grid: an output is the inverse
FFT of the input spectrum times its masks. You supply the masks, the FFT plans,
and a coefficient container. [How the engine computes](@ref engine-explained)
gives the formulas.

The examples use FFTW.jl for the plans and Plots.jl for the figures.

```@example engine
using MultiscaleFilterBanks: MultiscaleFilterBanks, CDF97, nsp_responses, MaskBankEngine, MaskBank, MaskItem, ProductMask,
    mask_bank_forward!, mask_bank_inverse!, mask_bank_stream_forward!, mask_bank_stream_inverse!
using FFTW, Plots
```

## Pyramid masks

Real data is transformed with `rfft`, whose spectrum keeps the first
`n ÷ 2 + 1` bins of the first axis. [`nsp_responses`](@ref) gives the 1-D
responses of the nonsubsampled pyramid of a filter pair on the bins of one axis.
Their outer products are the 2-D masks. The responses of the symmetric
[`CDF97`](@ref) pair are real up to rounding, so the masks keep the real part.

```@example engine
n, J, K = 127, 3, 4          # grid size, pyramid levels, directions per level
m = n ÷ 2 + 1                # rfft bins along the first axis
a1, gh1, s1 = nsp_responses(CDF97, J, n; bins = 1:m)
a2, gh2, s2 = nsp_responses(CDF97, J, n)

outer(u, v) = real.(u .* transpose(v))
pyramid_ana = [outer(a1[j], a2[j]) .* (1 .- outer(gh1[j], gh2[j])) for j in 1:J]
pyramid_syn = [ProductMask(real.(s1[j]), transpose(real.(s2[j]))) for j in 1:J]
lowpass = (outer(a1[J + 1], a2[J + 1]), ProductMask(real.(s1[J + 1]), transpose(real.(s2[J + 1]))))
nothing # hide
```

The synthesis masks are separable, so they are kept as [`ProductMask`](@ref)s:
the engine multiplies the two factors on the fly and never stores the full
array.

## Directional masks

Each direction gets a wedge of orientations. With orientation `φ` of the
frequency, the squared wedges sum to one, so using every wedge for both analysis
and synthesis reconstructs the input. The masks depend on the orientation
only, so they are even in frequency and real data gives real subbands. An even
`n` would add a Nyquist column to the `rfft` grid, where a mask must be even
along the column too; this example uses an odd `n` to avoid it.

```@example engine
freq(k) = 2π * (k - 1) / n - (k - 1 > n ÷ 2 ? 2π : 0)   # bin k in radians, in (-π, π]
φ = [mod(atan(freq(k2), freq(k1)), π) for k1 in 1:m, k2 in 1:n]

function wedge(φ, k)
    d = mod(φ - (k - 1) * π / K + π / 2, π) - π / 2     # angle to the wedge center
    return abs(d) < π / K ? abs(cos(K * d / 2)) : 0.0
end
directions = [wedge.(φ, k) for k in 1:K]
maximum(abs, sum(d .^ 2 for d in directions) .- 1)
```

The analysis masks of level 2, on the full frequency plane (DC in the center):

```@example engine
# The full spectrum from the rfft half: the other half mirrors it through DC.
full(M) = fftshift(vcat(M, M[end:-1:2, [1; n:-1:2]]))
plot([heatmap(full(pyramid_ana[2] .* directions[k]); title = "direction $k", aspect_ratio = 1,
          framestyle = :none, colorbar = false, c = :viridis) for k in 1:K]...;
    layout = (1, K), size = (800, 230))
savefig("engine_masks.png"); nothing # hide
```

![](engine_masks.png)

## The coefficient container

The engine writes each output into the array that [`mask_bank_subband`](@ref)
returns for the output's index, and the lowpass into the container's `coarse`
field (or the array [`mask_bank_coarse`](@ref) returns). Any type works:

```@example engine
struct Bands
    subbands::Matrix{Matrix{Float64}}   # [level, direction]
    coarse::Matrix{Float64}
end
MultiscaleFilterBanks.mask_bank_subband(c::Bands, (j, k)) = c.subbands[j, k]
zero_bands() = Bands([zeros(n, n) for j in 1:J, k in 1:K], zeros(n, n))
nothing # hide
```

## The engine

Every output is a [`MaskItem`](@ref): its index in the container, its pyramid
level, its bank and its channel in that bank. Items of one pyramid level must be
consecutive. Here all levels share one bank.

```@example engine
x = zeros(n, n)
X = zeros(ComplexF64, m, n)          # spectrum buffer
items = [MaskItem((j, k), j, 1, k) for j in 1:J for k in 1:K]
engine = MaskBankEngine(
    [MaskBank(directions)], items, X;
    pfwd = plan_rfft(x), pinv = plan_irfft(X, n),
    pyramid = MaskBank(pyramid_ana, pyramid_syn), lowpass,
)
nothing # hide
```

`MaskBank(directions)` uses the same masks for synthesis; pass a second vector
for different ones.

## Analysis and synthesis

```@example engine
img = [1.0 * (hypot(i - 60, j - 55) < 35) + 0.8 * (abs(i - j) < 2 && i > 80) for i in 1:n, j in 1:n]
c = zero_bands()
mask_bank_forward!(c, img, engine)
y = mask_bank_inverse!(similar(img), c, engine)
maximum(abs, y - img)
```

```@example engine
show_img(a, t) = heatmap(a; yflip = true, aspect_ratio = 1, framestyle = :none, colorbar = false,
    c = :grays, title = t)
plot(show_img(img, "input"), [show_img(c.subbands[2, k], "direction $k") for k in 1:K]...;
    layout = (1, K + 1), size = (900, 210), titlefontsize = 10)
savefig("engine_subbands.png"); nothing # hide
```

![Level-2 subbands of a disk and a line](engine_subbands.png)

Both calls thread over the outputs when Julia has several threads; pass
`threaded = false` to run serially. The `tasks` keyword of the engine caps the
number of tasks, and with it the per-task FFT buffers. An engine holds buffers
for one call at a time, so tasks that transform concurrently need an engine
each. A transform's own loops over independent work can use
[`foreach_chunk`](@ref) with `threaded = loop_threaded(threaded)`
([`loop_threaded`](@ref)), read once per call, so that a caller's
NestedThreading.jl thread budget is respected.

## Complex data

With `split_complex = true` and plans of real data, the engine transforms the
real and imaginary parts as two real channels on the same half-spectrum masks.
The result is real-linear bit for bit: the transform of `a + ib` equals the
transform of `a` plus `i` times the transform of `b`. The outputs are complex:

```@example engine
struct ComplexBands
    subbands::Matrix{Matrix{ComplexF64}}
    coarse::Matrix{ComplexF64}
end
MultiscaleFilterBanks.mask_bank_subband(c::ComplexBands, (j, k)) = c.subbands[j, k]

complex_engine = MaskBankEngine(
    [MaskBank(directions)], items, X;
    pfwd = plan_rfft(x), pinv = plan_irfft(X, n),
    pyramid = MaskBank(pyramid_ana, pyramid_syn), lowpass, split_complex = true,
)
z = complex.(img, img')
cz = ComplexBands([zeros(ComplexF64, n, n) for j in 1:J, k in 1:K], zeros(ComplexF64, n, n))
mask_bank_forward!(cz, z, complex_engine)
maximum(abs, mask_bank_inverse!(similar(z), cz, complex_engine) - z)
```

## One output at a time

To reduce the outputs without storing them all, stream them.
[`mask_bank_stream_forward!`](@ref) writes each output into one buffer and calls
a function with its index (`nothing` for the lowpass);
[`mask_bank_stream_inverse!`](@ref) asks for each output in turn. Both run on the
calling task.

```@example engine
energy = Dict{Any, Float64}()
mask_bank_stream_forward!((index, out) -> energy[index] = sum(abs2, out), zeros(n, n), img, engine)
energy[(2, 1)], energy[(2, 4)]
```

```@example engine
y = mask_bank_stream_inverse!(index -> index === nothing ? c.coarse : c.subbands[index...], zeros(n, n), engine)
maximum(abs, y - img)
```

## Fold the FFT normalization into the masks

A normalized inverse FFT scales its result in a separate pass. Give the engine
an unnormalized inverse plan and its scale, and it applies the scale in the
mask products instead:

```@example engine
engine = MaskBankEngine(
    [MaskBank(directions)], items, X;
    pfwd = plan_rfft(x), pinv = plan_irfft(X, n), pbwd = plan_brfft(X, n), scale = 1 / n^2,
    pyramid = MaskBank(pyramid_ana, pyramid_syn), lowpass,
)
mask_bank_forward!(c, img, engine)
maximum(abs, mask_bank_inverse!(similar(img), c, engine) - img)
```

## Masks that do not sum to one

Synthesis inverts analysis when the products of the analysis and synthesis
masks sum to one at every frequency. When they do not, pass `post`: a mask
that multiplies the synthesis sum before the inverse FFT. With the analysis
masks `Aₖ` also used for synthesis, `post = 1 / Σₖ Aₖ²` gives the canonical
dual frame.

This engine has no pyramid and no lowpass: each output is one directional
mask, the square root of a wedge, so the squared masks sum to `Σₖ wedgeₖ`
instead of one. A mask can be any of several kinds, mixed within one engine: a
dense array with the axes of the spectrum buffer, a [`SparseMask`](@ref) that
stores only its support (here the first wedge, which covers half the grid), a
[`ProductMask`](@ref) of separable factors, or [`IdentityMask`](@ref).

```@example engine
using MultiscaleFilterBanks: SparseMask

soft = [sqrt.(d) for d in directions]
support = findall(!iszero, vec(soft[1]))
masks = Any[SparseMask(size(X), support, vec(soft[1])[support]); soft[2:end]]
post = 1 ./ sum(directions)

flat_items = [MaskItem((1, k), 0, 1, k) for k in 1:K]
flat = MaskBankEngine([MaskBank(masks)], flat_items, X; pfwd = plan_rfft(x), pinv = plan_irfft(X, n), post)
c = zero_bands()
mask_bank_forward!(c, img, flat)
maximum(abs, mask_bank_inverse!(similar(img), c, flat) - img)
```

Without a pyramid, the second field of a [`MaskItem`](@ref) can name a group
instead: the `groups` keyword then takes one synthesis mask per group, which
the engine applies once to the group's summed outputs. Another mask kind needs
methods for [`mask_apply!`](@ref), [`mask_accumulate!`](@ref) and, as
`post`, [`mask_scale!`](@ref).

## Another filter pair

Any [`FilterPair`](@ref) can replace `CDF97` in `nsp_responses`, for
example the linear spline pair `FilterPair([1, 2, 1] ./ 4, [1, 2, 1] ./ 2)`.
