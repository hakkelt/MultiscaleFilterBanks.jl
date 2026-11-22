# Device paths of the mask-bank engine on a CUDA device, against the host engine.
# On a machine without a functional CUDA device the item is skipped.
@testitem "GPU mask-bank engine matches the host" tags = [:gpu] begin
    using CUDA, FFTW, Random
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, ProductMask, IdentityMask,
        mask_bank_forward!, mask_bank_inverse!, mask_bank_tune, mask_bank_stream_forward!, mask_bank_stream_inverse!

    struct DeviceCoefficients{S, A}
        storage::S
        subbands::Vector{A}
    end
    MultiscaleFilterBanks.mask_bank_subband(c::DeviceCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    MultiscaleFilterBanks.mask_bank_storage(c::DeviceCoefficients) = c.storage
    function coefficients(x, n)
        S = fill!(similar(x, eltype(x), size(x)..., n), zero(eltype(x)))
        return DeviceCoefficients(S, [view(S, :, :, k) for k in 1:n])
    end
    todevice(m::AbstractArray) = CuArray(m)
    todevice(m::SparseMask) = SparseMask(m.dims, CuArray(m.idx), CuArray(m.val))
    todevice(m::ProductMask) = ProductMask(map(CuArray, m.factors)...)
    todevice(m::IdentityMask) = m

    if !CUDA.functional()
        @test_skip CUDA.functional()
    else
        T = Float32
        # The grid has 2^18 samples, from which a group's outputs are summed
        # in space by one broadcast over the stored slices.
        dims, rd, n = (512, 512), (257, 512), 4
        rng = Xoshiro(3)
        a, b = randn(rng, T, dims...), randn(rng, T, dims...)
        z = complex.(a, b)
        half() = rand(rng, T, rd...) .* (rand(rng, T, rd...) .< 0.5)
        dense(m) = m
        sparse(m) = (idx = findall(!iszero, vec(m)); SparseMask(size(m), idx, m[idx]))
        ana = Any[half(), sparse(half()), half(), ProductMask(rand(rng, T, rd[1]), rand(rng, T, 1, rd[2]))]
        syn = Any[IdentityMask() for _ in 1:n]
        S = [half(), half()]
        items = [MaskItem((k,), k <= 2 ? 1 : 2, 1, k) for k in 1:n]
        close(u, v) = maximum(abs, Array(u) .- v) <= 1.0f-4 * maximum(abs, v)

        function build(x, device; split, chunked)
            M = device ? todevice : identity
            X = similar(x, Complex{T}, rd...)
            rx = similar(x, T, dims...)    # split-complex engines plan from real data
            kw = chunked ? (;
                    planner = (B, R) -> plan_brfft(B, dims[1], 1:2), forward_planner = (R, B) -> plan_rfft(R, 1:2),
                    output = x, chunk_samples = 2 * length(X),
                ) : (;)
            return MaskBankEngine(
                [MaskBank(map(M, ana), map(M, syn))], items, X; pfwd = plan_rfft(rx), pinv = plan_irfft(X, dims[1]),
                pbwd = plan_brfft(X, dims[1]), scale = 1 / length(rx), groups = map(M, S), split_complex = split, kw...
            )
        end

        for (x, split) in ((a, false), (z, true)), chunked in (false, true)
            xg = CuArray(x)
            host, dev = build(x, false; split, chunked = false), build(xg, true; split, chunked)
            @test (dev.batch !== nothing) == chunked
            ch, cd = coefficients(x, n), coefficients(xg, n)
            mask_bank_forward!(ch, x, host; threaded = false)
            mask_bank_forward!(cd, xg, dev; threaded = false)
            @test all(close(cd.subbands[k], ch.subbands[k]) for k in 1:n)
            yh, yd = zero(x), zero(xg)
            mask_bank_inverse!(yh, ch, host; threaded = false)
            mask_bank_inverse!(yd, cd, dev; threaded = false)
            @test close(yd, yh)

            # Streaming reads and writes one output at a time.
            outs = Any[]
            mask_bank_stream_forward!((i, o) -> push!(outs, Array(o)), zero(xg), xg, dev)
            @test all(outs[k] ≈ Array(cd.subbands[k]) for k in 1:n)
            ys = zero(xg)
            mask_bank_stream_inverse!(i -> cd.subbands[i[1]], ys, dev)
            @test close(ys, yh)

            if chunked
                tuned = mask_bank_tune(dev, cd, xg)
                mask_bank_forward!(cd, xg, tuned; threaded = false)
                @test all(close(cd.subbands[k], ch.subbands[k]) for k in 1:n)
                fill!(yd, 0)
                mask_bank_inverse!(yd, cd, tuned; threaded = false)
                @test close(yd, yh)
            end
        end
    end
end
