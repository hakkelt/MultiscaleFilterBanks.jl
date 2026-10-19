@testitem "Mask-bank engine: perfect reconstruction on a 3-D grid" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBankEngine, mask_bank_forward!, mask_bank_inverse!, mask_bank_subband
    using FFTW, Random

    # A container of this test's own, wired in through `mask_bank_subband`.
    struct ToyCoefficients{A}
        subbands::Vector{Vector{A}}
        coarse::A
    end
    MultiscaleFilterBanks.mask_bank_subband(c::ToyCoefficients, i::NTuple{2, Int}) = c.subbands[i[1]][i[2]]

    dims = (8, 10, 6)
    rng = Xoshiro(42)
    # Two pyramid levels and a coarse band whose masks telescope:
    # Σ_g syn_g ana_g + coarse_syn coarse_ana = 1.
    w = [rand(rng) for _ in CartesianIndices(dims)]
    ana = [complex.(w), complex.(1 .- w) .* 0.5]
    syn = [ones(ComplexF64, dims), ones(ComplexF64, dims)]
    coarse_ana = complex.(1 .- w) .* 0.5
    coarse_syn = ones(ComplexF64, dims)
    # Each level split by a two-channel bank that sums to one.
    m = complex.([rand(rng) for _ in CartesianIndices(dims)])
    bank = (ana = [m, 1 .- m], syn = [ones(ComplexF64, dims), ones(ComplexF64, dims)])
    items = [MaskItem((g, k), g, 1, k) for g in 1:2 for k in 1:2]
    x = complex.(randn(rng, dims...), randn(rng, dims...))
    X = similar(x)
    engine = MaskBankEngine(ana, syn, coarse_ana, coarse_syn, [bank], items, X, plan_fft(x), plan_ifft(X))
    coeffs = ToyCoefficients([[similar(x) for _ in 1:2] for _ in 1:2], similar(x))
    for threaded in (false, true)
        mask_bank_forward!(coeffs, x, engine, threaded)
        @test mask_bank_subband(coeffs, (2, 1)) ≈ ifft(m .* ana[2] .* fft(x))
        @test coeffs.coarse ≈ ifft(coarse_ana .* fft(x))
        y = similar(x)
        mask_bank_inverse!(y, coeffs, engine, threaded)
        @test y ≈ x
    end
end

@testitem "Mask-bank engine: folded scale and chunked analysis" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBankEngine, mask_bank_forward!, mask_bank_inverse!, mask_bank_subband
    using FFTW, Random

    # The outputs are the slices of one array, in item order, so the chunks can be
    # written in place (`mask_bank_storage`), when `stacked`.
    struct StackCoefficients{A, S, M}
        storage::S
        subbands::Vector{Vector{A}}
        coarse::M
        stacked::Bool
    end
    MultiscaleFilterBanks.mask_bank_subband(c::StackCoefficients, i::NTuple{2, Int}) = c.subbands[i[1]][i[2]]
    MultiscaleFilterBanks.mask_bank_storage(c::StackCoefficients) = c.stacked ? c.storage : nothing
    function coefficients(x, counts, stacked)
        S = zeros(eltype(x), size(x)..., sum(counts))
        ends = cumsum(counts)
        subbands = [[view(S, :, :, k) for k in (e - n + 1):e] for (n, e) in zip(counts, ends)]
        return StackCoefficients(S, subbands, zero(x), stacked)
    end

    dims = (12, 10)
    rng = Xoshiro(7)
    w = complex.(rand(rng, dims[1] ÷ 2 + 1, dims[2]))
    ana = [w, (1 .- w) .* 0.5]
    syn = [ones(ComplexF64, size(w)), ones(ComplexF64, size(w))]
    # Bank 2 shares bank 1's masks, plus one of its own in between, as a TICT
    # half bank does: its chunks break where the columns stop being consecutive.
    m = [rand(rng, size(w)...) for _ in 1:3]
    m[3] .= 1 .- m[1] .- m[2]
    m4 = rand(rng, size(w)...)
    bank1 = (ana = [m[1], m[2], m[3]], syn = [ones(size(w)) for _ in 1:3])
    bank2 = (ana = [m[1], m[2], m4, m[3]], syn = [ones(size(w)) for _ in 1:4])
    items = [MaskItem((1, k), 1, 1, k) for k in 1:3]
    append!(items, [MaskItem((2, k), 2, 2, k) for k in 1:4])
    x = randn(rng, dims...)
    N = prod(dims)
    X = rfft(x)
    reference(g, H) = irfft(H .* ana[g] .* rfft(x), dims[1])
    planner(B, R) = plan_brfft(B, dims[1], 1:2; flags = FFTW.UNALIGNED)
    for chunked in (false, true), stacked in (false, true)
        !chunked && stacked && continue
        banks = deepcopy([bank1, bank2])     # one copy keeps the shared masks shared
        kw = chunked ? (; planner, output = x, chunk_samples = 2 * length(X)) : (;)
        engine = MaskBankEngine(
            ana, syn, ana[2], syn[2], banks, items, similar(X), plan_rfft(x), plan_irfft(X, dims[1]);
            pbwd = plan_brfft(X, dims[1]), scale = 1 / N, kw...
        )
        @test (engine.batch === nothing) == !chunked
        coeffs = coefficients(x, (3, 4), stacked)
        mask_bank_forward!(coeffs, x, engine, false)
        @test mask_bank_subband(coeffs, (1, 2)) ≈ reference(1, m[2])
        @test mask_bank_subband(coeffs, (2, 3)) ≈ reference(2, m4)
        @test mask_bank_subband(coeffs, (2, 4)) ≈ reference(2, m[3])
        @test coeffs.coarse ≈ irfft(ana[2] .* rfft(x), dims[1])
        # A replaced output is written through a copy, its old slice left alone.
        coeffs.subbands[2][3] = view(zeros(size(x)..., 1), :, :, 1)
        fill!(coeffs.storage, 0)
        mask_bank_forward!(coeffs, x, engine, false)
        @test mask_bank_subband(coeffs, (2, 3)) ≈ reference(2, m4)
        @test mask_bank_subband(coeffs, (2, 4)) ≈ reference(2, m[3])
        @test !stacked || iszero(view(coeffs.storage, :, :, 6))
        if chunked
            # chunks of at most 2 outputs, cut before and after the unshared mask
            @test [c.items for c in engine.batch.chunks] == [1:1, 2:3, 4:5, 6:6, 7:7]
            # the bandpass is fused into the chunks of groups of at most two
            @test [c.fused for c in engine.batch.chunks] == [true, true, false, false, false]
            @test length(engine.batch.stacks) == 2
        end
    end
    # A planner without batched plans for these arrays leaves the loop over outputs.
    engine = MaskBankEngine(
        ana, syn, ana[2], syn[2], deepcopy([bank1, bank2]), items, similar(X), plan_rfft(x), plan_irfft(X, dims[1]);
        pbwd = plan_brfft(X, dims[1]), scale = 1 / N, planner = (B, R) -> nothing, output = x, chunk_samples = 2 * length(X)
    )
    @test engine.batch === nothing
end
