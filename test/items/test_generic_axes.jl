@testitem "Generic axes: filters" tags = [:quality] begin
    using MultiscaleFilterBanks: FilterPair, ReadOnlyTaps, upsample_filter, centered_dtft, nsp_atrous_filters
    using OffsetArrays

    h = [1.0, 2.0, 3.0]
    # Taps are placed by position, so filters must be indexed from 1.
    @test upsample_filter(view(h, :), 2) == upsample_filter(h, 2) == [1.0, 0.0, 2.0, 0.0, 3.0]
    @test upsample_filter(view(h, :), 1) == h
    @test_throws "offset arrays are not supported" upsample_filter(OffsetArray(h, -2), 2)
    @test centered_dtft(view(h, :), 0.3) == centered_dtft(h, 0.3)
    @test_throws "offset arrays are not supported" centered_dtft(OffsetArray(h, -2), 0.3)
    @test_throws "offset arrays are not supported" ReadOnlyTaps(OffsetArray(h, -2))
    @test_throws "offset arrays are not supported" FilterPair(OffsetArray(h, -2), h)
    fp = FilterPair(view(h, :), view(h, 1:3))
    @test fp == FilterPair(h, h)
    @test nsp_atrous_filters(fp, 2) == nsp_atrous_filters(FilterPair(h, h), 2)
end

@testitem "Generic axes: masks and helpers" tags = [:quality] begin
    using MultiscaleFilterBanks: SparseMask, ProductMask, mask_apply!, mask_accumulate!, mask_scale!,
        leading_slices, add_partials!
    using OffsetArrays

    M, X = [1.0 2.0; 3.0 4.0; 5.0 6.0], [1.0 -1.0; 2.0 0.5; -3.0 4.0]
    o = (-2, 5)
    Mo, Xo = OffsetArray(M, o), OffsetArray(X, o)
    ref = mask_apply!(similar(X), M, X, 2.0)

    # Dense masks: offset axes carry through when all arrays share them, and a
    # mismatch throws instead of indexing one array as if it were 1-based.
    Zo = mask_apply!(similar(Xo), Mo, Xo, 2.0)
    @test axes(Zo) == axes(Xo)
    @test parent(Zo) == ref
    @test mask_apply!(similar(X), view(M, :, :), view(X, :, :), 2.0) == ref
    @test_throws DimensionMismatch mask_apply!(similar(X), Mo, X)
    @test_throws DimensionMismatch mask_apply!(similar(Xo), M, Xo, 2.0)
    @test_throws DimensionMismatch mask_accumulate!(zeros(3, 2), Mo, X)
    @test_throws DimensionMismatch mask_accumulate!(zeros(3, 2), Mo, X, 2.0)
    @test_throws DimensionMismatch mask_scale!(copy(X), Mo)
    @test_throws DimensionMismatch mask_scale!(copy(X), Mo, 2.0)
    Ao = mask_accumulate!(OffsetArray(ones(3, 2), o), Mo, Xo)
    @test parent(Ao) == 1 .+ M .* X
    @test parent(mask_scale!(OffsetArray(copy(X), o), Mo)) == M .* X

    # Product masks broadcast, which checks axes.
    P = ProductMask(OffsetArray([1.0, 2.0, 3.0], -2), [2.0 1.0])
    Xp = OffsetArray(X, -2, 0)
    Po = mask_apply!(similar(Xp), P, Xp)
    @test parent(Po) == [1.0, 2.0, 3.0] .* [2.0 1.0] .* X
    @test_throws DimensionMismatch mask_apply!(similar(X), P, X)

    # Sparse masks hold linear positions on a 1-based grid.
    S = SparseMask((3, 2), [2, 5], [10.0, 20.0])
    @test mask_apply!(similar(X), S, view(X, :, :)) == mask_apply!(similar(X), S, X)
    @test_throws "offset arrays are not supported" mask_apply!(similar(Xo), S, Xo)
    @test_throws "offset arrays are not supported" mask_accumulate!(zeros(3, 2), S, Xo)
    @test_throws "offset arrays are not supported" mask_scale!(copy(Xo), S)

    # Helpers keep the axes of their input.
    A = OffsetArray(reshape(1.0:12.0, 2, 3, 2), 1, -1, 4)
    L = leading_slices(A, 1)
    # The last axis is indexed by a range, so it is 1-based.
    @test axes(L) == (axes(A, 1), axes(A, 2), Base.OneTo(1))
    @test L == A[:, :, 5:5]
    acc = OffsetArray(zeros(3), -1)
    @test add_partials!(acc, [OffsetArray(ones(3), -1), OffsetArray(fill(2.0, 3), -1)]) === acc
    @test parent(acc) == fill(3.0, 3)
    @test_throws DimensionMismatch add_partials!(zeros(3), [OffsetArray(ones(3), -1)])
end

@testitem "Generic axes: mask-bank engine" tags = [:quality] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, mask_bank_forward!, mask_bank_inverse!,
        mask_bank_stream_forward!, mask_bank_stream_inverse!, mask_bank_subband
    using FFTW, OffsetArrays, Random

    struct AxesCoefficients{A}
        subbands::Vector{Vector{A}}
        coarse::A
    end
    MultiscaleFilterBanks.mask_bank_subband(c::AxesCoefficients, i::NTuple{2, Int}) = c.subbands[i[1]][i[2]]
    coefficients_like(z) = AxesCoefficients([[similar(z) for _ in 1:2] for _ in 1:2], similar(z))

    dims = (8, 6)
    rng = Xoshiro(7)
    w = rand(rng, dims...)
    ana = [complex.(w), complex.(1 .- w) .* 0.5]
    syn = [ones(ComplexF64, dims) for _ in 1:2]
    lowpass = (complex.(1 .- w) .* 0.5, ones(ComplexF64, dims))
    m = complex.(rand(rng, dims...))
    bank = MaskBank([m, 1 .- m], [ones(ComplexF64, dims) for _ in 1:2])
    items = [MaskItem((g, k), g, 1, k) for g in 1:2 for k in 1:2]
    x = complex.(randn(rng, dims...), randn(rng, dims...))
    X = similar(x)
    make(pyramid) = MaskBankEngine([bank], items, X; pfwd = plan_fft(x), pinv = plan_ifft(X), pyramid, lowpass)
    e = make(MaskBank(ana, syn))

    ref = coefficients_like(x)
    mask_bank_forward!(ref, x, e)

    # Views of 1-based arrays run like the arrays.
    xv = view(copy(x), :, :)
    c = coefficients_like(x)
    mask_bank_forward!(c, xv, e)
    @test c.subbands == ref.subbands && c.coarse == ref.coarse
    y = similar(x)
    mask_bank_inverse!(view(y, :, :), ref, e)
    @test y ≈ x

    # The engine's grid is 1-based: offset data, outputs or masks throw.
    xo = OffsetArray(x, -2, 3)
    @test_throws "offset arrays are not supported" mask_bank_forward!(coefficients_like(x), xo, e)
    @test_throws "offset arrays are not supported" mask_bank_inverse!(similar(xo), ref, e)
    @test_throws "offset arrays are not supported" mask_bank_forward!(coefficients_like(xo), x, e)
    @test_throws "offset arrays are not supported" mask_bank_inverse!(similar(x), coefficients_like(xo), e)
    off = AxesCoefficients{AbstractMatrix{ComplexF64}}([[similar(x) for _ in 1:2] for _ in 1:2], similar(x))
    off.subbands[2][1] = similar(xo)
    @test_throws "offset arrays are not supported" mask_bank_forward!(off, x, e)
    @test_throws "offset arrays are not supported" mask_bank_stream_forward!((i, o) -> nothing, similar(xo), x, e)
    @test_throws "offset arrays are not supported" mask_bank_stream_forward!((i, o) -> nothing, similar(x), xo, e)
    @test_throws "offset arrays are not supported" mask_bank_stream_inverse!(i -> x, similar(xo), e)
    @test_throws "offset arrays are not supported" mask_bank_stream_inverse!(i -> xo, similar(x), e)
    @test_throws DimensionMismatch make(MaskBank([OffsetArray(ana[1], -1, 0), ana[2]], syn))
end
