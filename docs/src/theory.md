```@meta
CurrentModule = MultiscaleFilterBanks
```

# [Filter pairs and pyramids](@id theory)

```@setup theory
using Plots
Plots.default(show = false, size = (700, 380), lw = 2, fontfamily = "sans-serif")
```

This page explains the multiscale stage that the transforms built on this
package share: a pyramid built from a pair of 1-D low-pass filters. The examples
use Plots.jl and FFTW.jl.

```@example theory
using MultiscaleFilterBanks: FilterPair, CDF97, upsample_filter, nsp_atrous_filters, nsp_responses,
    centered_dtft
using Plots, FFTW

ω = range(0, π; length = 512)
response(f) = abs.(centered_dtft.(Ref(f), ω))     # magnitude of the frequency response
πticks = ([0, π / 4, π / 2, 3π / 4, π], ["0", "π/4", "π/2", "3π/4", "π"])
nothing # hide
```

## Scale and direction

A wavelet transform splits a signal by **scale**: each level separates the
details of one frequency octave from a coarser approximation, and repeats on the
approximation. A separable wavelet has only three orientations per scale in 2-D
(seven in 3-D), so a curved edge spreads over many coefficients at every scale.
Multiscale, multidirectional transforms split each octave further by
**direction**, so that one subband holds the edges of one scale and one
orientation. They have two stages: a pyramid splits the input into one bandpass
per octave and a coarse lowpass, and a directional filter bank splits each
bandpass.

| Transform | Directional stage |
|---|---|
| Contourlet [5], nonsubsampled contourlet [9] | directional filter bank: ``2^L`` wedges in the frequency plane |
| Surfacelet [6] | N-D directional filter bank: hourglass-shaped regions in 3-D frequency space |
| Nonsubsampled shearlet [7] | shearing filters on a pseudo-polar grid |

The contourlet transforms and the nonsubsampled shearlet transform use the
pyramid described below.

## The biorthogonal filter pair

A [`FilterPair`](@ref) holds an analysis low-pass filter ``h`` and a synthesis
low-pass filter ``g``. The default [`CDF97`](@ref) is the
Cohen–Daubechies–Feauveau 9/7 pair [1], the irreversible wavelet of JPEG 2000.
``h`` has unit gain at DC, ``H(0) = 1``; ``g`` has ``G(0) = 2``, which compensates
the ×2 upsampling of the decimated pyramid below. Both nearly vanish at the
Nyquist frequency ``ω = π``:

```@example theory
plot(ω, response(CDF97.h); label = "|H(ω)|, analysis (9 taps)", xticks = πticks, xlabel = "ω",
    ylabel = "magnitude", title = "CDF 9/7 low-pass filters")
plot!(ω, response(CDF97.g) ./ 2; label = "|G(ω)| / 2, synthesis (7 taps)", ls = :dash)
savefig("cdf97_response.png"); nothing # hide
```

![](cdf97_response.png)

## The Laplacian pyramid

One level of the Laplacian pyramid of Burt and Adelson [2] filters the input
``x`` with ``h`` and decimates by 2 to get the coarse approximation ``c``. It then
predicts ``x`` from ``c`` by upsampling and filtering with ``g``. The bandpass
``b`` is the prediction error:

```math
c = {\downarrow_2}\,(h * x), \qquad
b = x - g * ({\uparrow_2}\, c), \qquad
x = b + g * ({\uparrow_2}\, c).
```

The last identity reconstructs ``x`` for any pair. Repeating on ``c`` gives
``J`` bandpasses, one per octave, and a coarse lowpass. The pyramid is a frame
[3], and in 2-D it has fewer than ``4/3`` coefficients per input sample.

## The nonsubsampled pyramid

Decimation makes the Laplacian pyramid shift-variant: shifting the input by one
sample changes the coefficients by more than a shift. The nonsubsampled pyramid
does not decimate. Instead, level ``j`` uses ``h`` and ``g`` upsampled by
``2^{j-1}``, with ``2^{j-1} - 1`` zeros between the taps
([`upsample_filter`](@ref)), which compresses the frequency response by
``2^{j-1}``. This is the *algorithme à trous* ("with holes") of Holschneider et
al. [4], which computes the undecimated wavelet transform [8]; the
nonsubsampled contourlet transform uses it for its pyramid [9].

```@example theory
p = plot(; xticks = πticks, xlabel = "ω", ylabel = "|Hⱼ(ω)|", title = "À trous analysis filters")
for j in 1:4
    hj = upsample_filter(CDF97.h, 2^(j - 1))
    plot!(p, ω, response(hj); label = "j = $j  ($(length(hj)) taps)")
end
savefig(p, "atrous_filters.png"); nothing # hide
```

![](atrous_filters.png)

Without decimation, the synthesis filter's gain of 2 would make the prediction
twice the input on smooth regions, so the nonsubsampled pyramid uses ``g/2``
([`nsp_atrous_filters`](@ref) applies it). Let ``H_j`` and ``G_j`` be the
responses of the level-``j`` filters, ``G_j`` including the factor ``1/2``.
With ``A_j = \prod_{i<j} H_i``, the lowpass that reaches level ``j``, and
``S_j = \prod_{i<j} G_i``, its synthesis counterpart, the bandpass of level ``j``
and the coarse lowpass are

```math
B_j = A_j\,(1 - G_j H_j), \qquad L = A_{J+1},
```

and the reconstruction telescopes to the identity for any pair:

```math
\sum_{j=1}^{J} S_j B_j + S_{J+1} A_{J+1}
= \sum_{j=1}^{J} \Bigl( \prod_{i<j} G_i H_i - \prod_{i\le j} G_i H_i \Bigr)
  + \prod_{i\le J} G_i H_i = 1 .
```

[`nsp_responses`](@ref) returns ``A_j``, ``G_j H_j`` and ``S_j`` on the bins
of a DFT axis. Of 1024 bins, the first 513 span ``[0, π]``:

```@example theory
J, n = 4, 1024
a, gh, s = nsp_responses(CDF97, J, n; bins = 1:(n ÷ 2 + 1))
θ = 2π .* (0:(n ÷ 2)) ./ n
B = [a[j] .* (1 .- gh[j]) for j in 1:J]

p = plot(; xticks = πticks, xlabel = "ω", ylabel = "magnitude",
    title = "Nonsubsampled pyramid, J = $J (CDF 9/7)", legend = :right)
for j in 1:J
    plot!(p, θ, abs.(B[j]); label = "bandpass j = $j")
end
plot!(p, θ, abs.(a[J + 1]); label = "lowpass", color = :black)
plot!(p, θ, abs.(a[1] .* (1 .- 2 .* gh[1])); label = "j = 1 without g/2", ls = :dot, color = :gray)
savefig(p, "nsp_bands.png"); nothing # hide
```

![](nsp_bands.png)

Each bandpass covers about one octave, from ``[π/2, π]`` at ``j = 1`` down to
``[π/16, π/8]`` at ``j = 4``. The dotted curve is the level-1 bandpass without
the factor ``1/2``: it does not vanish at DC, so lowpass content leaks into it.
The reconstruction error on the grid:

```@example theory
maximum(abs, sum(s[j] .* B[j] for j in 1:J) .+ s[J + 1] .* a[J + 1] .- 1)
```

## In two and three dimensions

The pyramid applies the 1-D pair along every axis. On the DFT grid of a
``D``-dimensional input, the masks are products of the per-axis responses:

```math
B_j(\boldsymbol ω) = \prod_d A_j(ω_d)\,\Bigl(1 - \prod_d G_j(ω_d) H_j(ω_d)\Bigr),
\qquad
L(\boldsymbol ω) = \prod_d A_{J+1}(ω_d),
\qquad
\tilde S_j(\boldsymbol ω) = \prod_d S_j(ω_d).
```

Each 2-D bandpass is a square annulus, one octave wide. Applied to an image, the
pyramid separates its edges by scale, and every subband has the size of the
input:

```@example theory
N = 256
a, gh, s = nsp_responses(CDF97, J, N)
outer(u) = u .* transpose(u)
Bmask = [outer(a[j]) .* (1 .- outer(gh[j])) for j in 1:J]
Lmask = outer(a[J + 1])
Smask = [outer(s[j]) for j in 1:(J + 1)]

img = [1.0 * (hypot(x - 100, y - 110) < 60) + 0.5 * (abs(x - 190) < 30 && abs(y - 180) < 50) +
       0.4 * sin(0.35 * x) * (y < 40) + 0.8 * (abs(x - y) < 1.5 && x > 140) for y in 1:N, x in 1:N]
X = fft(img)
bands = [real(ifft(Bmask[j] .* X)) for j in 1:J]
low = real(ifft(Lmask .* X))

show_mask(M, t) = heatmap(fftshift(abs.(M)); title = t, aspect_ratio = 1, framestyle = :none,
    colorbar = false, c = :viridis, clims = (0, 1.2))
show_img(A, t) = heatmap(A; yflip = true, aspect_ratio = 1, framestyle = :none, colorbar = false,
    c = :grays, title = t)
plot([show_mask(Bmask[j], "mask j = $j") for j in 1:J]..., show_mask(Lmask, "lowpass mask"),
    show_img(img, "input"), [show_img(bands[j], "bandpass j = $j") for j in 1:J]...;
    layout = (2, 5), size = (950, 420), titlefontsize = 10)
savefig("nsp_2d.png"); nothing # hide
```

![](nsp_2d.png)

The synthesis masks undo it to rounding error:

```@example theory
Y = sum(Smask[j] .* fft(bands[j]) for j in 1:J) + Smask[J + 1] .* fft(low)
maximum(abs, real(ifft(Y)) - img)
```

A directional filter bank multiplies each bandpass mask by further masks, one
per direction; [How the engine computes](@ref engine-explained) shows that stage.

## Boundary handling

Transforms that filter in the signal domain extend the input beyond its
borders: periodically, by whole-sample symmetry (the border sample is not
repeated: ``x_2, x_1, x_2, x_3, …``) or with zeros ([`clamp_idx`](@ref)).
Symmetric extension of a symmetric filter, such as both CDF 9/7 filters, adds
no artificial edges at the borders of a smooth image.

## Real filters, complex data

The filters are real; data can be real or complex. Complex data is filtered with
the real filters directly, never with filters promoted to complex. Where a
transform runs the real and imaginary parts as two real channels, it is
real-linear bit for bit: the transform of ``x + iy`` equals the transform of ``x``
plus ``i`` times the transform of ``y``. Other paths keep this up to rounding.

## References

1. A. Cohen, I. Daubechies, and J.-C. Feauveau, "Biorthogonal Bases of Compactly
   Supported Wavelets", *Communications on Pure and Applied Mathematics*,
   45(5):485–560, 1992. [doi:10.1002/cpa.3160450502](https://doi.org/10.1002/cpa.3160450502)
2. P. J. Burt and E. H. Adelson, "The Laplacian Pyramid as a Compact Image Code",
   *IEEE Transactions on Communications*, 31(4):532–540, 1983.
   [doi:10.1109/TCOM.1983.1095851](https://doi.org/10.1109/TCOM.1983.1095851)
3. M. N. Do and M. Vetterli, "Framing Pyramids", *IEEE Transactions on Signal
   Processing*, 51(9):2329–2342, 2003.
   [doi:10.1109/TSP.2003.815389](https://doi.org/10.1109/TSP.2003.815389)
4. M. Holschneider, R. Kronland-Martinet, J. Morlet, and Ph. Tchamitchian, "A
   Real-Time Algorithm for Signal Analysis with the Help of the Wavelet Transform",
   in *Wavelets: Time-Frequency Methods and Phase Space*, Springer, 1989,
   pp. 286–297. [doi:10.1007/978-3-642-75988-8_28](https://doi.org/10.1007/978-3-642-75988-8_28)
5. M. N. Do and M. Vetterli, "The Contourlet Transform: An Efficient Directional
   Multiresolution Image Representation", *IEEE Transactions on Image Processing*,
   14(12):2091–2106, 2005. [doi:10.1109/TIP.2005.859376](https://doi.org/10.1109/TIP.2005.859376)
6. Y. M. Lu and M. N. Do, "Multidimensional Directional Filter Banks and
   Surfacelets", *IEEE Transactions on Image Processing*, 16(4):918–931, 2007.
   [doi:10.1109/TIP.2007.891785](https://doi.org/10.1109/TIP.2007.891785)
7. G. Easley, D. Labate, and W.-Q. Lim, "Sparse Directional Image Representations
   Using the Discrete Shearlet Transform", *Applied and Computational Harmonic
   Analysis*, 25(1):25–46, 2008.
   [doi:10.1016/j.acha.2007.09.003](https://doi.org/10.1016/j.acha.2007.09.003)
8. M. J. Shensa, "The Discrete Wavelet Transform: Wedding the À Trous and Mallat
   Algorithms", *IEEE Transactions on Signal Processing*, 40(10):2464–2482, 1992.
   [doi:10.1109/78.157290](https://doi.org/10.1109/78.157290)
9. A. L. da Cunha, J. Zhou, and M. N. Do, "The Nonsubsampled Contourlet Transform:
   Theory, Design, and Applications", *IEEE Transactions on Image Processing*,
   15(10):3089–3101, 2006. [doi:10.1109/TIP.2006.877507](https://doi.org/10.1109/TIP.2006.877507)
