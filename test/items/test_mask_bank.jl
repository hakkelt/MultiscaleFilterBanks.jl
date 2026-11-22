@testitem "Mask-bank engine: perfect reconstruction on a 3-D grid" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, mask_bank_forward!, mask_bank_inverse!, mask_bank_subband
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
    bank = MaskBank([m, 1 .- m], [ones(ComplexF64, dims), ones(ComplexF64, dims)])
    items = [MaskItem((g, k), g, 1, k) for g in 1:2 for k in 1:2]
    x = complex.(randn(rng, dims...), randn(rng, dims...))
    X = similar(x)
    engine = MaskBankEngine(
        [bank], items, X; pfwd = plan_fft(x), pinv = plan_ifft(X), pyramid = MaskBank(ana, syn), lowpass = (coarse_ana, coarse_syn)
    )
    coeffs = ToyCoefficients([[similar(x) for _ in 1:2] for _ in 1:2], similar(x))
    for threaded in (false, true)
        mask_bank_forward!(coeffs, x, engine; threaded)
        @test mask_bank_subband(coeffs, (2, 1)) ≈ ifft(m .* ana[2] .* fft(x))
        @test coeffs.coarse ≈ ifft(coarse_ana .* fft(x))
        y = similar(x)
        mask_bank_inverse!(y, coeffs, engine; threaded)
        @test y ≈ x
    end

    # `tasks` caps the per-task buffers; the results do not depend on it.
    one_task = MaskBankEngine(
        [bank], items, X; pfwd = plan_fft(x), pinv = plan_ifft(X), pyramid = MaskBank(ana, syn), lowpass = (coarse_ana, coarse_syn), tasks = 1
    )
    @test length(one_task.buffers) == 1
    @test length(MaskBankEngine([bank], items, X; pfwd = plan_fft(x), pinv = plan_ifft(X), pyramid = MaskBank(ana, syn), tasks = 10^6).buffers) ==
        MultiscaleFilterBanks.n_tasks(X, length(items))
    capped = ToyCoefficients([[similar(x) for _ in 1:2] for _ in 1:2], similar(x))
    mask_bank_forward!(capped, x, one_task; threaded = true)
    mask_bank_forward!(coeffs, x, engine)
    @test capped.subbands == coeffs.subbands
    # The plans are required keywords; with a constant `split_complex` the engine
    # type infers.
    @test_throws UndefKeywordError MaskBankEngine([bank], items, X; pfwd = plan_fft(x))
    make(b, its, X, pf, pi, P) = MaskBankEngine([b], its, X; pfwd = pf, pinv = pi, pyramid = P, split_complex = false)
    @test (@inferred make(bank, items, X, plan_fft(x), plan_ifft(X), MaskBank(ana, syn))) isa MaskBankEngine
    @test_throws "tasks must be ≥ 1, got 0" MaskBankEngine([bank], items, X; pfwd = plan_fft(x), pinv = plan_ifft(X), pyramid = MaskBank(ana, syn), tasks = 0)
end

@testitem "Mask-bank engine: folded scale and chunked analysis" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, mask_bank_forward!, mask_bank_inverse!, mask_bank_subband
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
    bank1 = MaskBank([m[1], m[2], m[3]], [ones(size(w)) for _ in 1:3])
    bank2 = MaskBank([m[1], m[2], m4, m[3]], [ones(size(w)) for _ in 1:4])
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
            banks, items, similar(X);
            pfwd = plan_rfft(x), pinv = plan_irfft(X, dims[1]), pyramid = MaskBank(ana, syn), lowpass = (ana[2], syn[2]), pbwd = plan_brfft(X, dims[1]), scale = 1 / N, kw...
        )
        @test (engine.batch === nothing) == !chunked
        coeffs = coefficients(x, (3, 4), stacked)
        mask_bank_forward!(coeffs, x, engine; threaded = false)
        @test mask_bank_subband(coeffs, (1, 2)) ≈ reference(1, m[2])
        @test mask_bank_subband(coeffs, (2, 3)) ≈ reference(2, m4)
        @test mask_bank_subband(coeffs, (2, 4)) ≈ reference(2, m[3])
        @test coeffs.coarse ≈ irfft(ana[2] .* rfft(x), dims[1])
        # A replaced output is written through a copy, its old slice left alone.
        coeffs.subbands[2][3] = view(zeros(size(x)..., 1), :, :, 1)
        fill!(coeffs.storage, 0)
        mask_bank_forward!(coeffs, x, engine; threaded = false)
        @test mask_bank_subband(coeffs, (2, 3)) ≈ reference(2, m4)
        @test mask_bank_subband(coeffs, (2, 4)) ≈ reference(2, m[3])
        @test !stacked || iszero(view(coeffs.storage, :, :, 6))
        if chunked
            # chunks of at most 2 outputs, cut before and after the unshared mask
            @test [c.items for c in engine.batch.chunks] == [1:1, 2:3, 4:5, 6:6, 7:7]
            # the bandpass is fused into the chunks of groups of at most two
            @test [c.fused for c in engine.batch.chunks] == [true, true, false, false, false]
            @test length(engine.batch.stacks) == 2
            # Items in any vector, a sample count of any integer type.
            alt = MaskBankEngine(
                deepcopy([bank1, bank2]), view(items, :), similar(X);
                pfwd = plan_rfft(x), pinv = plan_irfft(X, dims[1]), pyramid = MaskBank(ana, syn), lowpass = (ana[2], syn[2]), pbwd = plan_brfft(X, dims[1]), scale = 1 / N,
                planner, output = x, chunk_samples = Int32(2 * length(X))
            )
            @test alt.items == items
            @test [c.items for c in alt.batch.chunks] == [c.items for c in engine.batch.chunks]
        end
    end
    # The synthesis in the same chunks matches the synthesis one output at a time,
    # with the outputs read in place or through the stack; a tuned engine too.
    fplanner(R, B) = plan_rfft(R, 1:2; flags = FFTW.UNALIGNED)
    for stacked in (false, true)
        build(; kw...) = MaskBankEngine(
            deepcopy([bank1, bank2]), items, similar(X);
            pfwd = plan_rfft(x), pinv = plan_irfft(X, dims[1]), pyramid = MaskBank(ana, syn), lowpass = (ana[2], syn[2]), pbwd = plan_brfft(X, dims[1]), scale = 1 / N, kw...
        )
        loop = build()
        chunked = build(; planner, forward_planner = fplanner, output = x, chunk_samples = 2 * length(X))
        @test chunked.batch.smasks !== nothing
        coeffs = coefficients(x, (3, 4), stacked)
        mask_bank_forward!(coeffs, x, loop; threaded = false)
        y_loop, y_chunked = similar(x), similar(x)
        mask_bank_inverse!(y_loop, coeffs, loop; threaded = false)
        mask_bank_inverse!(y_chunked, coeffs, chunked; threaded = false)
        @test y_chunked ≈ y_loop
        tuned = MultiscaleFilterBanks.mask_bank_tune(chunked, coeffs, x)
        @test tuned.items == chunked.items
        mask_bank_forward!(coeffs, x, tuned; threaded = false)
        mask_bank_inverse!(y_chunked, coeffs, tuned; threaded = false)
        @test y_chunked ≈ y_loop
        @test MultiscaleFilterBanks.mask_bank_tune(loop, coeffs, x) === loop
    end
    # Releasing a chunked path frees the stacks its plans' views live in.
    let e = MaskBankEngine(
            deepcopy([bank1, bank2]), items, similar(X);
            pfwd = plan_rfft(x), pinv = plan_irfft(X, dims[1]), pyramid = MaskBank(ana, syn), lowpass = (ana[2], syn[2]), pbwd = plan_brfft(X, dims[1]), scale = 1 / N,
            planner, forward_planner = fplanner, output = x, chunk_samples = 2 * length(X)
        )
        freed = Ref(0)
        for A in (parent(first(e.batch.B)), parent(first(e.batch.R)))
            finalizer(_ -> (freed[] += 1), A)
        end
        MultiscaleFilterBanks._release!(e.batch)
        @test freed[] == 2
    end
    # A planner without batched plans for these arrays leaves the loop over outputs.
    engine = MaskBankEngine(
        deepcopy([bank1, bank2]), items, similar(X);
        pfwd = plan_rfft(x), pinv = plan_irfft(X, dims[1]), pyramid = MaskBank(ana, syn), lowpass = (ana[2], syn[2]), pbwd = plan_brfft(X, dims[1]), scale = 1 / N, planner = (B, R) -> nothing, output = x, chunk_samples = 2 * length(X)
    )
    @test engine.batch === nothing
end

@testitem "Mask-bank engine: sparse and product masks, post-factor" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, ProductMask, IdentityMask,
        mask_bank_forward!, mask_bank_inverse!, mask_bank_subband
    using FFTW, Random
    # Allocations of the call alone (a keyword call from global scope allocates its
    # NamedTuple), on its second run from one call site (the first resolves FFTW's
    # lazily bound library calls).
    _allocs(f, args...; kw...) = last([@allocated(f(args...; kw...)) for _ in 1:2])

    struct KindCoefficients{A}
        subbands::Vector{A}
        coarse::A
    end
    MultiscaleFilterBanks.mask_bank_subband(c::KindCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    coefficients(x, n) = KindCoefficients([zero(x) for _ in 1:n], zero(x))
    sparse(M) = (idx = findall(!iszero, vec(M)); SparseMask(size(M), idx, M[idx]))

    for dims in ((12, 10), (6, 8, 5))
        rng = Xoshiro(11)
        # Complex data on the full DFT grid: masks need not be point-symmetric.
        x = complex.(randn(rng, dims...), randn(rng, dims...))
        X = fft(x)
        rd = size(X)
        # Four bank masks: two with half their samples zero, two separable.
        holes = [rand(rng, rd...) .* (rand(rng, rd...) .< 0.5) for _ in 1:2]
        u = [rand(rng, rd[1]) .+ 0.5 for _ in 1:2]
        v = [reshape(rand(rng, prod(rd[2:end])) .+ 0.5, 1, rd[2:end]...) for _ in 1:2]
        dense = [holes; [u[k] .* v[k] for k in 1:2]]
        kinds = Any[sparse(holes[1]), sparse(holes[2]), ProductMask(u[1], v[1]), ProductMask(u[2], v[2])]
        ones_ = ones(rd)
        items = [MaskItem((k,), 1, 1, k) for k in 1:4]
        # One pyramid mask of ones and a zero lowpass: the synthesis sum is
        # Σₖ Aₖ² X, which the post-factor 1 / Σₖ Aₖ² undoes.
        post = 1 ./ sum(m .^ 2 for m in dense)
        engine(masks; post = post, kw...) = MaskBankEngine(
            [MaskBank(masks)], items, similar(X);
            pfwd = plan_fft(x), pinv = plan_ifft(X), pyramid = MaskBank([ones_]), lowpass = (zeros(rd), zeros(rd)), post, kw...
        )
        ref = engine(dense)
        mixed = engine(kinds)
        c_ref, c = coefficients(x, 4), coefficients(x, 4)
        mask_bank_forward!(c_ref, x, ref; threaded = false)
        for threaded in (false, true)
            mask_bank_forward!(c, x, mixed; threaded)
            @test all(c.subbands[k] ≈ c_ref.subbands[k] for k in 1:4)
            @test c.subbands[1] ≈ ifft(holes[1] .* fft(x))
            y = zero(x)
            mask_bank_inverse!(y, c, mixed; threaded)
            @test y ≈ x
        end
        # A product post-factor is applied the same way.
        y = zero(x)
        mask_bank_inverse!(y, c, engine(kinds; post = ProductMask(post)); threaded = false)
        @test y ≈ x
        # A sparse post-factor matches its dense array, with the inverse FFT's
        # scale folded into it or not; the identity matches no post-factor.
        holed = post .* (rand(rng, rd...) .< 0.5)
        for kw in ((;), (; pbwd = plan_bfft(X), scale = 1 / length(x)))
            e_sparse = engine(kinds; post = sparse(holed), kw...)
            e_dense = engine(kinds; post = holed, kw...)
            @test e_sparse.fold == e_dense.fold == !isempty(kw)
            ys, yd = zero(x), zero(x)
            mask_bank_inverse!(ys, c, e_sparse; threaded = false)
            mask_bank_inverse!(yd, c, e_dense; threaded = false)
            @test ys ≈ yd
            @test _allocs(mask_bank_inverse!, ys, c, e_sparse; threaded = false) == 0
            yi, yn = zero(x), zero(x)
            mask_bank_inverse!(yi, c, engine(kinds; post = IdentityMask(), kw...); threaded = false)
            mask_bank_inverse!(yn, c, engine(kinds; post = nothing, kw...); threaded = false)
            @test yi ≈ yn
        end
        # No allocations on the sparse and product paths.
        y = zero(x)
        mask_bank_forward!(c, x, mixed; threaded = false)
        mask_bank_inverse!(y, c, mixed; threaded = false)
        @test _allocs(mask_bank_forward!, c, x, mixed; threaded = false) == 0
        @test _allocs(mask_bank_inverse!, y, c, mixed; threaded = false) == 0
    end
end

@testitem "Mask kinds: checks" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, ProductMask, IdentityMask, mask_apply!, mask_accumulate!, mask_scale!
    using FFTW
    @test_throws "must lie in the grid" SparseMask((4, 3), [1, 13], [1.0, 2.0])
    @test_throws "must be distinct" SparseMask((4, 3), [2, 2], [1.0, 2.0])
    @test_throws DimensionMismatch SparseMask((4, 3), [1, 2], [1.0])
    # Every constructor form validates and gives the same mask.
    T = SparseMask{2, Vector{Int}, Vector{Float64}}
    @test_throws "must lie in the grid" T((4, 3), [1, 13], [1.0, 2.0])
    @test_throws "must be distinct" T((4, 3), [2, 2], [1.0, 2.0])
    @test_throws DimensionMismatch T((4, 3), [1, 2], [1.0])
    @test_throws "must lie in the grid" SparseMask((Int32(4), 3), Int32[1, 13], [1.0, 2.0])
    for M2 in (SparseMask((Int32(4), Int32(3)), Int32[2, 7], [0.5, 2.0]), T((Int32(4), 3), Int32[2, 7], Float32[0.5, 2.0]))
        @test M2.dims === (4, 3)
        @test M2.idx == [2, 7] && M2.val == [0.5, 2.0]
    end
    @test T((4, 3), Int32[2, 7], Float32[0.5, 2.0]) isa T
    @test_throws "needs 3 grid sizes" SparseMask{3, Vector{Int}, Vector{Float64}}((4, 3), [1], [1.0])
    m1, m2 = ones(2, 2), zeros(2, 2)
    B = MaskBank{Vector{Matrix{Float64}}, Vector{Matrix{Float64}}}([m1, m2], [m2, m1])
    @test B.ana == MaskBank([m1, m2], [m2, m1]).ana && B.syn == [m2, m1]
    @test MaskBank{Vector{Any}, Vector{Any}}([m1], [m2]).ana isa Vector{Any}
    @test MaskBank([m1]).syn == [m1]
    @test_throws "a synthesis mask per analysis mask" MaskBank([m1, m2], [m1])
    @test_throws "a synthesis mask per analysis mask" MaskBank{Vector{Matrix{Float64}}, Vector{Matrix{Float64}}}([m1, m2], [m1])
    M = SparseMask((4, 3), [2, 7], [0.5, 2.0])
    X = reshape(complex.(1.0:12.0), 4, 3)
    Z = fill(1.0im, 4, 3)
    mask_apply!(Z, M, X, 2)
    @test Z == [i == 2 ? 2.0 : i == 7 ? 28.0 : 0.0 for i in 1:12] .+ 0im |> v -> reshape(v, 4, 3)
    mask_accumulate!(Z, M, X)
    @test Z[7] == 28.0 + 14.0 && Z[1] == 0
    @test_throws DimensionMismatch mask_apply!(zeros(ComplexF64, 3, 4), M, zeros(ComplexF64, 3, 4))
    P = ProductMask([1.0, 2.0, 3.0, 4.0], [1.0 0.5 0.0])
    @test_throws "ProductMask needs at least one factor" ProductMask()
    mask_apply!(Z, P, X)
    @test Z ≈ [1.0, 2.0, 3.0, 4.0] .* [1.0 0.5 0.0] .* X

    x = randn(8, 6)
    Xs = rfft(x)
    rd = size(Xs)
    one_ = ones(rd)
    build(m; kw...) = MaskBankEngine(
        [MaskBank([m])], [MaskItem((1,), 1, 1, 1)], similar(Xs);
        pfwd = plan_rfft(x), pinv = plan_irfft(Xs, 8), pyramid = MaskBank([one_]), lowpass = (zeros(rd), zeros(rd)), kw...
    )
    @test_throws "does not fit the grid" build(ones(rd .+ 1))
    @test_throws "does not fit the grid" build(SparseMask(rd .+ 1, [1], [1.0]))
    @test_throws "does not fit the grid" build(ProductMask(ones(rd[1] + 1)))
    # A mask kind without `mask_scale!` cannot be the post-factor.
    struct ApplyOnly end
    MultiscaleFilterBanks.mask_apply!(Z, ::ApplyOnly, X) = copyto!(Z, X)
    @test_throws "post-factor must be a mask with a mask_scale! method" build(one_; post = ApplyOnly())
    @test build(one_; post = SparseMask(rd, [1], [1.0])).post isa SparseMask
    # mask_scale! of a sparse mask and of the identity, against dense arrays.
    S = SparseMask((4, 3), [2, 7, 12], [0.5, 2.0, -1.0])
    D = zeros(4, 3)
    D[[2, 7, 12]] = [0.5, 2.0, -1.0]
    A0 = reshape(complex.(1.0:12.0, 1.0), 4, 3)
    @test mask_scale!(copy(A0), S) == D .* A0
    @test mask_scale!(copy(A0), S, 3) == 3 .* D .* A0
    @test mask_scale!(copy(A0), IdentityMask()) == A0
    @test mask_scale!(copy(A0), IdentityMask(), 3) == 3 .* A0
    @test_throws DimensionMismatch mask_scale!(zeros(3, 4), S)
    # The chunked analysis needs dense pyramid masks; with a sparse one the
    # engine runs one output at a time.
    e = MaskBankEngine(
        [MaskBank([one_, one_])], [MaskItem((k,), 1, 1, k) for k in 1:2], similar(Xs);
        pfwd = plan_rfft(x), pinv = plan_irfft(Xs, 8), pyramid = MaskBank([SparseMask(rd, [1], [1.0])], [one_]), lowpass = (zeros(rd), zeros(rd)), pbwd = plan_brfft(Xs, 8), scale = 1 / length(x), output = x, chunk_samples = 4 * length(Xs),
        planner = (B, R) -> plan_brfft(B, 8, 1:2)
    )
    @test e.batch === nothing
end

@testitem "Mask-bank engine: flat analysis, grouped synthesis, split complex" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, ProductMask,
        mask_bank_forward!, mask_bank_inverse!
    using FFTW, Random
    # Allocations of the call alone (a keyword call from global scope allocates its
    # NamedTuple), on its second run from one call site (the first resolves FFTW's
    # lazily bound library calls).
    _allocs(f, args...; kw...) = last([@allocated(f(args...; kw...)) for _ in 1:2])

    struct FlatCoefficients{A}
        subbands::Vector{A}
    end
    MultiscaleFilterBanks.mask_bank_subband(c::FlatCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    struct LowCoefficients{A}
        subbands::Vector{A}
        coarse::A
    end
    MultiscaleFilterBanks.mask_bank_subband(c::LowCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    sparse(M) = (idx = findall(!iszero, vec(M)); SparseMask(size(M), idx, M[idx]))

    # Masks on the rfft grid of real data must be point-symmetric for the
    # transform to be invertible: take the half spectrum of symmetrised arrays.
    function symmetric_masks(rng, dims, n)
        half = (dims[1] ÷ 2 + 1, dims[2:end]...)
        map(1:n) do _
            R = rand(rng, dims...) .* (rand(rng, dims...) .< 0.6)
            S = R .+ [R[CartesianIndex(map((i, d) -> mod(-(i - 1), d) + 1, Tuple(I), dims))] for I in CartesianIndices(R)]
            S[CartesianIndices(half)]
        end
    end

    for dims in ((12, 10), (6, 8, 4))
        rng = Xoshiro(5)
        n = 5
        A = symmetric_masks(rng, dims, n)
        post = 1 ./ sum(a .^ 2 for a in A)
        @assert all(isfinite, post)
        a = randn(rng, dims...)
        b = randn(rng, dims...)
        z = complex.(a, b)
        X = rfft(a)
        pf, pi = plan_rfft(a), plan_irfft(X, dims[1])
        kinds = Any[sparse(A[1]), sparse(A[2]), A[3], A[4], A[5]]
        items = [MaskItem((k,), 1, 1, k) for k in 1:n]
        build(; kw...) = MaskBankEngine([MaskBank(kinds)], items, similar(X); pfwd = pf, pinv = pi, post, kw...)
        real_engine = build()
        split_engine = build(split_complex = true)
        cr = FlatCoefficients([zero(a) for _ in 1:n])
        ci = FlatCoefficients([zero(a) for _ in 1:n])
        cz = FlatCoefficients([zero(z) for _ in 1:n])
        for threaded in (false, true)
            mask_bank_forward!(cr, a, real_engine; threaded)
            mask_bank_forward!(ci, b, real_engine; threaded)
            mask_bank_forward!(cz, z, split_engine; threaded)
            @test cr.subbands[2] ≈ irfft(A[2] .* rfft(a), dims[1])
            # Exactly real-linear: the channels are the real transforms.
            @test all(cz.subbands[k] == complex.(cr.subbands[k], ci.subbands[k]) for k in 1:n)
            y, w = zero(a), zero(z)
            mask_bank_inverse!(y, cr, real_engine; threaded)
            mask_bank_inverse!(w, cz, split_engine; threaded)
            @test y ≈ a
            @test w ≈ z
            yb = zero(b)
            mask_bank_inverse!(yb, ci, real_engine; threaded)
            @test w == complex.(y, yb)
        end
        # A lowpass: written once from both channels, still exactly real-linear.
        L = symmetric_masks(rng, dims, 1)[1]
        low_real, low_split = build(lowpass = (L, L)), build(lowpass = (L, L), split_complex = true)
        @test isempty(low_split.groups) && low_split.X2 !== nothing
        lr = LowCoefficients([zero(a) for _ in 1:n], zero(a))
        li = LowCoefficients([zero(a) for _ in 1:n], zero(a))
        lz = LowCoefficients([zero(z) for _ in 1:n], zero(z))
        for threaded in (false, true)
            mask_bank_forward!(lr, a, low_real; threaded)
            mask_bank_forward!(li, b, low_real; threaded)
            mask_bank_forward!(lz, z, low_split; threaded)
            @test lz.coarse == complex.(lr.coarse, li.coarse)
            @test all(lz.subbands[k] == complex.(lr.subbands[k], li.subbands[k]) for k in 1:n)
        end
        @test _allocs(mask_bank_forward!, lz, z, low_split; threaded = false) == 0

        # No allocations on either path.
        w = zero(z)
        @test _allocs(mask_bank_forward!, cz, z, split_engine; threaded = false) == 0
        @test _allocs(mask_bank_inverse!, w, cz, split_engine; threaded = false) == 0
        @test _allocs(mask_bank_forward!, cr, a, real_engine; threaded = false) == 0

        # Grouped synthesis: outputs 1–2 and 3–5 share a synthesis mask each,
        # applied once to the group's sum.
        S = symmetric_masks(rng, dims, 2)
        grouped = MaskBankEngine(
            [MaskBank(kinds)], [MaskItem((k,), k <= 2 ? 1 : 2, 1, k) for k in 1:n], similar(X); pfwd = pf, pinv = pi, groups = S
        )
        mask_bank_forward!(cr, a, grouped; threaded = false)
        y = zero(a)
        mask_bank_inverse!(y, cr, grouped; threaded = false)
        F = [rfft(s) for s in cr.subbands]
        expected = irfft(S[1] .* (A[1] .* F[1] .+ A[2] .* F[2]) .+ S[2] .* sum(A[k] .* F[k] for k in 3:5), dims[1])
        @test y ≈ expected
    end
end

@testitem "Mask-bank engine: groups summed in space, two-channel synthesis, streaming" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, IdentityMask,
        mask_bank_forward!, mask_bank_inverse!, mask_bank_stream_forward!, mask_bank_stream_inverse!
    using FFTW, Random
    # Allocations of the call alone (a keyword call from global scope allocates its
    # NamedTuple), on its second run from one call site (the first resolves FFTW's
    # lazily bound library calls).
    _allocs(f, args...; kw...) = last([@allocated(f(args...; kw...)) for _ in 1:2])

    struct LowCoefficients{A}
        subbands::Vector{A}
        coarse::A
    end
    MultiscaleFilterBanks.mask_bank_subband(c::LowCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    sparse(M) = (idx = findall(!iszero, vec(M)); SparseMask(size(M), idx, M[idx]))
    function symmetric_masks(rng, dims, n)
        half = (dims[1] ÷ 2 + 1, dims[2:end]...)
        map(1:n) do _
            R = rand(rng, dims...) .* (rand(rng, dims...) .< 0.6)
            S = R .+ [R[CartesianIndex(map((i, d) -> mod(-(i - 1), d) + 1, Tuple(I), dims))] for I in CartesianIndices(R)]
            S[CartesianIndices(half)]
        end
    end

    for dims in ((12, 10), (6, 8, 4)), T in (Float64, Float32)
        rng = Xoshiro(7)
        n = 6
        A = [T.(m) for m in symmetric_masks(rng, dims, n)]
        S = [T.(m) for m in symmetric_masks(rng, dims, 3)]
        L = T.(symmetric_masks(rng, dims, 1)[1])
        a, b = randn(rng, T, dims...), randn(rng, T, dims...)
        z = complex.(a, b)
        X = rfft(a)
        pf, pi = plan_rfft(a), plan_irfft(X, dims[1])
        ana = Any[sparse(A[1]), A[2], A[3], sparse(A[4]), A[5], A[6]]
        # Groups 1 and 3 have identity synthesis masks (summed in space), group 2 not.
        syn = Any[IdentityMask(), IdentityMask(), A[3], A[4], IdentityMask(), IdentityMask()]
        items = [MaskItem((k,), k <= 2 ? 1 : k <= 4 ? 2 : 3, 1, k) for k in 1:n]
        build(; kw...) = MaskBankEngine([MaskBank(ana, syn)], items, similar(X); pfwd = pf, pinv = pi, groups = S, lowpass = (L, L), kw...)
        re, se = build(), build(split_complex = true)
        @test re.space == [true, false, true] && !isempty(re.sbufs) && isempty(se.sbufs)
        coeffs(x) = LowCoefficients([zero(x) for _ in 1:n], zero(x))
        cr, ci, cz = coeffs(a), coeffs(b), coeffs(z)
        y, yb, w = zero(a), zero(b), zero(z)
        for threaded in (false, true)
            mask_bank_forward!(cr, a, re; threaded)
            mask_bank_forward!(ci, b, re; threaded)
            mask_bank_forward!(cz, z, se; threaded)
            mask_bank_inverse!(y, cr, re; threaded)
            F = [rfft(s) for s in cr.subbands]
            expected = irfft(
                S[1] .* (F[1] .+ F[2]) .+ S[2] .* (A[3] .* F[3] .+ A[4] .* F[4]) .+ S[3] .* (F[5] .+ F[6]) .+
                    L .* rfft(cr.coarse), dims[1]
            )
            @test y ≈ expected rtol = 10 * eps(T)^(3 // 4)
            # The two-channel synthesis is exactly real-linear.
            mask_bank_inverse!(yb, ci, re; threaded)
            mask_bank_inverse!(w, cz, se; threaded)
            @test w == complex.(y, yb)
        end
        @test _allocs(mask_bank_inverse!, y, cr, re; threaded = false) == 0
        @test _allocs(mask_bank_inverse!, w, cz, se; threaded = false) == 0

        # Streaming: the same outputs, one at a time, in order, the lowpass last.
        for (e, x, c) in ((re, a, cr), (se, z, cz))
            mask_bank_forward!(c, x, e; threaded = false)
            seen = Any[]
            mask_bank_stream_forward!((i, o) -> push!(seen, (i, copy(o))), zero(x), x, e)
            @test first.(seen) == [[(k,) for k in 1:n]; nothing]
            @test all(seen[k][2] == c.subbands[k] for k in 1:n) && seen[end][2] == c.coarse
            calls = Any[]
            src(i) = (push!(calls, i); i === nothing ? c.coarse : c.subbands[i[1]])
            u, v = zero(x), zero(x)
            mask_bank_inverse!(u, c, e; threaded = false)
            @test mask_bank_stream_inverse!(src, v, e) === v
            @test v == u && calls == [[(k,) for k in 1:n]; nothing]
            buf, g = zero(x), (i, o) -> nothing
            mask_bank_stream_forward!(g, buf, x, e)
            @test (@allocated mask_bank_stream_forward!(g, buf, x, e)) == 0
        end
    end

    # A one-channel engine on complex data, with complex plans and full-grid
    # masks, sums its identity-mask groups in space as complex values.
    for T in (Float64, Float32)
        rng = Xoshiro(11)
        dims = (12, 10)
        n = 6
        A = [rand(rng, T, dims...) for _ in 1:n]
        S = [rand(rng, T, dims...) for _ in 1:3]
        L = rand(rng, T, dims...)
        z = complex.(randn(rng, T, dims...), randn(rng, T, dims...))
        Z = fft(z)
        ana = Any[sparse(A[1]), A[2], A[3], sparse(A[4]), A[5], A[6]]
        syn = Any[IdentityMask(), IdentityMask(), A[3], A[4], IdentityMask(), IdentityMask()]
        items = [MaskItem((k,), k <= 2 ? 1 : k <= 4 ? 2 : 3, 1, k) for k in 1:n]
        e = MaskBankEngine([MaskBank(ana, syn)], items, similar(Z); pfwd = plan_fft(z), pinv = plan_ifft(Z), groups = S, lowpass = (L, L))
        @test eltype(e.sbufs[1]) == Complex{T}
        c = LowCoefficients([zero(z) for _ in 1:n], zero(z))
        for threaded in (false, true)
            mask_bank_forward!(c, z, e; threaded)
            w = zero(z)
            mask_bank_inverse!(w, c, e; threaded)
            F = [fft(s) for s in c.subbands]
            expected = ifft(
                S[1] .* (F[1] .+ F[2]) .+ S[2] .* (A[3] .* F[3] .+ A[4] .* F[4]) .+ S[3] .* (F[5] .+ F[6]) .+
                    L .* fft(c.coarse)
            )
            @test w ≈ expected rtol = 10 * eps(T)^(3 // 4)
        end
    end

    # A split-complex engine with pyramid analysis masks runs the threaded paths
    # one channel at a time and streams both channels of an output together;
    # with two tasks, channel 2's streaming buffers are task 2's.
    rng = Xoshiro(3)
    dims = (12, 10)
    a, b = randn(rng, dims...), randn(rng, dims...)
    z = complex.(a, b)
    X = rfft(a)
    pf, pi = plan_rfft(a), plan_irfft(X, dims[1])
    P = symmetric_masks(rng, dims, 2)
    H = symmetric_masks(rng, dims, 3)
    L = symmetric_masks(rng, dims, 1)[1]
    items = [MaskItem((k,), k <= 2 ? 1 : 2, 1, k) for k in 1:3]
    for tasks in (1, 2)
        e = MaskBankEngine(
            [MaskBank(H)], items, similar(X); pfwd = pf, pinv = pi, pyramid = MaskBank(P), lowpass = (L, L), split_complex = true, tasks
        )
        @test length(e.buffers) == 1 || e.X2 === e.partials[1]
        cz = LowCoefficients([zero(z) for _ in 1:3], zero(z))
        mask_bank_forward!(cz, z, e; threaded = true)
        u, w = zero(z), zero(z)
        mask_bank_inverse!(u, cz, e; threaded = false)
        mask_bank_inverse!(w, cz, e; threaded = true)
        seen = Any[]
        mask_bank_stream_forward!((i, o) -> push!(seen, (i, copy(o))), zero(z), z, e)
        @test first.(seen) == [[(k,) for k in 1:3]; nothing]
        @test all(seen[k][2] == cz.subbands[k] for k in 1:3) && seen[end][2] == cz.coarse
        v = zero(z)
        @test mask_bank_stream_inverse!(i -> i === nothing ? cz.coarse : cz.subbands[i[1]], v, e) === v
        @test v == u
        # The threaded paths still run after streaming used task 2's buffers.
        cw, w2 = LowCoefficients([zero(z) for _ in 1:3], zero(z)), zero(z)
        mask_bank_forward!(cw, z, e; threaded = true)
        @test cw.subbands == cz.subbands && cw.coarse == cz.coarse
        @test mask_bank_inverse!(w2, cz, e; threaded = true) == w
        buf, g = zero(z), (i, o) -> nothing
        mask_bank_stream_forward!(g, buf, z, e)
        @test (@allocated mask_bank_stream_forward!(g, buf, z, e)) == 0
    end
end

@testitem "Mask-bank engine: item and lowpass checks" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine
    using FFTW
    x = randn(8, 6)
    X = rfft(x)
    m = ones(size(X))
    build(items; kw...) = MaskBankEngine([MaskBank([m, m])], items, similar(X); pfwd = plan_rfft(x), pinv = plan_irfft(X, 8), kw...)
    pyramid = MaskBank([m, m])
    @test_throws "the items must be in ascending order of pyramid mask" build([MaskItem((1,), 2, 1, 1), MaskItem((2,), 1, 1, 1)]; pyramid)
    @test_throws "names pyramid mask 3 of 2" build([MaskItem((1,), 3, 1, 1)]; pyramid)
    @test_throws "names bank 2 of 1" build([MaskItem((1,), 0, 2, 1)])
    @test_throws "names channel 3 of bank 1" build([MaskItem((1,), 0, 1, 3)])
    @test_throws "not both" build([MaskItem((1,), 1, 1, 1)]; pyramid, groups = [m, m])
    @test_throws "`scale` applies only with `pbwd`" build([MaskItem((1,), 0, 1, 1)]; scale = 0.5)
    @test_throws "a synthesis mask per analysis mask" MaskBank([m], [m, m])
    @test MaskBank([m]).syn === MaskBank([m]).ana || MaskBank([m]).syn == [m]
end

@testitem "Mask-bank engine: chunked paths with sparse and other masks, split complex" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, ProductMask, mask_bank_forward!, mask_bank_inverse!,
        mask_bank_stream_forward!, mask_bank_stream_inverse!
    using FFTW, Random

    struct ChunkCoefficients{A, S, C}
        subbands::Vector{A}
        storage::S
        coarse::C
    end
    MultiscaleFilterBanks.mask_bank_subband(c::ChunkCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    MultiscaleFilterBanks.mask_bank_storage(c::ChunkCoefficients) = c.storage
    function coefficients(x, n, stacked)
        S = zeros(eltype(x), size(x)..., n)
        return ChunkCoefficients([stacked ? view(S, :, :, k) : zero(x) for k in 1:n], stacked ? S : nothing, zero(x))
    end
    sparse(M) = (idx = findall(!iszero, vec(M)); SparseMask(size(M), idx, M[idx]))

    dims = (12, 10)
    rng = Xoshiro(9)
    a, b = randn(rng, dims...), randn(rng, dims...)
    z = complex.(a, b)
    X = rfft(a)
    rd = size(X)
    holes() = rand(rng, rd...) .* (rand(rng, rd...) .< 0.5)
    # Outputs 1–3 sparse (overlapping supports), 4–5 dense, 6–7 products, in two
    # groups with synthesis masks of their own.
    masks = Any[
        sparse(holes()), sparse(holes()), sparse(holes()), rand(rng, rd...), rand(rng, rd...),
        ProductMask(rand(rng, rd[1]), rand(rng, 1, rd[2])), ProductMask(rand(rng, rd[1]), rand(rng, 1, rd[2])),
    ]
    S = [rand(rng, rd...), rand(rng, rd...)]
    items = [MaskItem((k,), k <= 4 ? 1 : 2, 1, k) for k in 1:7]
    pf, pi = plan_rfft(a), plan_irfft(X, dims[1])
    planner(B, R) = plan_brfft(B, dims[1], 1:2; flags = FFTW.UNALIGNED)
    fplanner(R, B) = plan_rfft(R, 1:2; flags = FFTW.UNALIGNED)
    for split in (false, true), stacked in (false, true)
        x = split ? z : a
        build(; kw...) = MaskBankEngine(
            [MaskBank(copy(masks))], items, similar(X); pfwd = pf, pinv = pi, groups = S,
            pbwd = plan_brfft(X, dims[1]), scale = 1 / length(a), split_complex = split, kw...
        )
        loop = build()
        chunked = build(; planner, forward_planner = fplanner, output = x, chunk_samples = 3 * length(X))
        @test chunked.batch !== nothing
        @test [c.items for c in chunked.batch.chunks] == [1:3, 4:4, 5:5, 6:7]
        c1, c2 = coefficients(x, 7, false), coefficients(x, 7, stacked)
        mask_bank_forward!(c1, x, loop; threaded = false)
        mask_bank_forward!(c2, x, chunked; threaded = false)
        @test all(c2.subbands[k] ≈ c1.subbands[k] for k in 1:7)
        y1, y2 = zero(x), zero(x)
        mask_bank_inverse!(y1, c1, loop; threaded = false)
        mask_bank_inverse!(y2, c2, chunked; threaded = false)
        @test y2 ≈ y1
        # Without the chunked synthesis the analysis chunks run across groups.
        ana_only = build(; planner, output = x, chunk_samples = 3 * length(X))
        @test [c.items for c in ana_only.batch.chunks] == [1:3, 4:5, 6:7]
        c3 = coefficients(x, 7, stacked)
        mask_bank_forward!(c3, x, ana_only; threaded = false)
        @test all(c3.subbands[k] ≈ c1.subbands[k] for k in 1:7)
        y4 = zero(x)
        mask_bank_inverse!(y4, c3, ana_only; threaded = false)
        @test y4 ≈ y1
        # Streaming runs one output at a time, also on a chunked engine.
        @test (chunked.X2 !== nothing) == split
        outs = Any[]
        mask_bank_stream_forward!((i, o) -> push!(outs, copy(o)), zero(x), x, chunked)
        @test length(outs) == 7 && all(outs[k] ≈ c1.subbands[k] for k in 1:7)
        y3 = zero(x)
        mask_bank_stream_inverse!(i -> c1.subbands[i[1]], y3, chunked)
        @test y3 ≈ y1
    end
    # With pyramid masks (fused and group-buffer chunks), split complex data in
    # chunks is exactly the two real channels in chunks.
    PA = [rand(rng, rd...), rand(rng, rd...)]
    for stacked in (false, true)
        build(split; kw...) = MaskBankEngine(
            [MaskBank(copy(masks))], items, similar(X); pfwd = pf, pinv = pi, pyramid = MaskBank(PA, S),
            lowpass = (rand(Xoshiro(1), rd...), ones(rd)), pbwd = plan_brfft(X, dims[1]), scale = 1 / length(a),
            split_complex = split, planner, forward_planner = fplanner, chunk_samples = 2 * length(X), kw...
        )
        re, sp = build(false; output = a), build(true; output = z)
        @test sp.batch !== nothing && sp.batch.X2 === nothing
        @test any(c -> c.fused, sp.batch.chunks) && any(c -> !c.fused, sp.batch.chunks)
        ca, cb, cz = coefficients(a, 7, stacked), coefficients(b, 7, stacked), coefficients(z, 7, stacked)
        mask_bank_forward!(ca, a, re; threaded = false)
        mask_bank_forward!(cb, b, re; threaded = false)
        mask_bank_forward!(cz, z, sp; threaded = false)
        @test all(cz.subbands[k] == complex.(ca.subbands[k], cb.subbands[k]) for k in 1:7)
        @test cz.coarse == complex.(ca.coarse, cb.coarse)
        ya, yb, w = zero(a), zero(b), zero(z)
        mask_bank_inverse!(ya, ca, re; threaded = false)
        mask_bank_inverse!(yb, cb, re; threaded = false)
        mask_bank_inverse!(w, cz, sp; threaded = false)
        @test w == complex.(ya, yb)
    end
end

@testitem "Mask-bank engine: the synthesis folds the inverse FFT's scale" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, ProductMask,
        mask_apply!, mask_accumulate!, mask_bank_forward!, mask_bank_inverse!
    using FFTW, Random
    struct FoldCoefficients{A}
        subbands::Vector{A}
    end
    MultiscaleFilterBanks.mask_bank_subband(c::FoldCoefficients, (i,)) = c.subbands[i]
    # A mask kind without the scaled accumulate.
    struct Unscalable{M}
        m::M
    end
    MultiscaleFilterBanks.mask_apply!(Z, M::Unscalable, X) = mask_apply!(Z, M.m, X)
    MultiscaleFilterBanks.mask_apply!(Z, M::Unscalable, X, s) = mask_apply!(Z, M.m, X, s)
    MultiscaleFilterBanks.mask_accumulate!(A, M::Unscalable, F) = mask_accumulate!(A, M.m, F)

    rng = Xoshiro(5)
    dims = (12, 10)
    x = randn(rng, dims...)
    X = rfft(x)
    rd = size(X)
    # Masks whose squares sum to one: the synthesis inverts the analysis.  They
    # vary along the first axis only, so they are symmetric on the rfft grid.
    raw = [repeat(rand(rng, rd[1]) .+ 0.1, 1, rd[2]) for _ in 1:3]
    den = sum(m .^ 2 for m in raw)
    A = [m ./ sqrt.(den) for m in raw]
    items = [MaskItem((k,), 1, 1, k) for k in 1:3]
    pf, pi, pb = plan_rfft(x), plan_irfft(X, dims[1]), plan_brfft(X, dims[1])
    build(masks; kw...) = MaskBankEngine([MaskBank(masks)], items, similar(X); pfwd = pf, pinv = pi, pbwd = pb, scale = 1 / length(x), kw...)
    function roundtrip(e)
        c = FoldCoefficients([similar(x) for _ in 1:3])
        mask_bank_forward!(c, x, e; threaded = false)
        y = zero(x)
        mask_bank_inverse!(y, c, e; threaded = false)
        return y
    end
    for e in (build(A), build([SparseMask(rd, collect(1:prod(rd)), vec(m)) for m in A]), build(ProductMask.(A)))
        @test e.fold
        @test roundtrip(e) ≈ x
    end
    # A mask without the scaled method, or no unnormalized plan: the synthesis
    # ends with the normalized plan.
    for e in (build(Unscalable.(A)), MaskBankEngine([MaskBank(A)], items, similar(X); pfwd = pf, pinv = pi))
        @test !e.fold
        @test roundtrip(e) ≈ x
    end
    # With a post-factor the scale goes there, whatever the masks.
    for post in (1 ./ den, ProductMask(1 ./ den))
        e = build(Unscalable.(raw); post)
        @test e.fold
        @test roundtrip(e) ≈ x
    end
end

@testitem "Mask kinds: identity and sparse masks on a device array" tags = [:pyramid] begin
    using MultiscaleFilterBanks: IdentityMask, SparseMask, MaskBank, mask_apply!, mask_accumulate!, is_last_axis_slice
    using JLArrays

    X = reshape(collect(1.0:12.0), 4, 3)
    s = 2.0
    I = IdentityMask()
    Z = zero(X)
    @test mask_apply!(Z, I, X) == X
    @test mask_apply!(Z, I, X, s) == s .* X
    @test mask_accumulate!(ones(4, 3), I, X) == 1 .+ X
    @test mask_accumulate!(ones(4, 3), I, X, s) == 1 .+ s .* X

    idx, val = [2, 5, 12], [0.5, 2.0, 3.0]
    sparse = SparseMask((4, 3), idx, val)
    @test size(sparse) == (4, 3)
    dense = zeros(4, 3)
    dense[idx] = val
    # On a device array the support is applied by broadcasts over views.
    device = SparseMask((4, 3), JLArray(idx), JLArray(val))
    @test Array(mask_accumulate!(JLArray(ones(4, 3)), device, JLArray(X), s)) ≈ 1 .+ s .* dense .* X
    @test Array(mask_apply!(JLArray(zeros(4, 3)), device, JLArray(X), s)) ≈ s .* dense .* X

    @test length(MaskBank([ones(2), ones(2), ones(2)])) == 3

    # An array that is not a view of the storage is recognized by its address.
    storage = zeros(2, 2, 2)
    @test is_last_axis_slice(storage, Base.unsafe_wrap(Array, pointer(storage, 5), (2, 2)), 2)
    @test !is_last_axis_slice(storage, zeros(2, 2), 2)
end

@testitem "Mask-bank engine: another mask kind and planners without plans" tags = [:pyramid] begin
    using MultiscaleFilterBanks: MaskItem, MaskBank, MaskBankEngine, SparseMask, mask_bank_forward!, mask_bank_inverse!, mask_bank_tune
    using FFTW, Random

    # A mask kind of this test's own: a dense mask behind a wrapper.
    struct WrappedMask{A}
        m::A
    end
    MultiscaleFilterBanks.mask_apply!(Z, M::WrappedMask, X) = (Z .= M.m .* X)
    MultiscaleFilterBanks.mask_apply!(Z, M::WrappedMask, X, s) = (Z .= s .* M.m .* X)
    MultiscaleFilterBanks.mask_accumulate!(A, M::WrappedMask, F) = (A .+= M.m .* F)
    MultiscaleFilterBanks.mask_accumulate!(A, M::WrappedMask, F, s) = (A .+= s .* M.m .* F)

    struct FlatCoefficients{A, S, C}
        subbands::Vector{A}
        storage::S
        coarse::C
    end
    MultiscaleFilterBanks.mask_bank_subband(c::FlatCoefficients, i::NTuple{1, Int}) = c.subbands[i[1]]
    MultiscaleFilterBanks.mask_bank_storage(c::FlatCoefficients) = c.storage
    function coefficients(x, n)
        S = zeros(eltype(x), size(x)..., n)
        return FlatCoefficients([view(S, :, :, k) for k in 1:n], S, zero(x))
    end

    dims = (12, 10)
    rng = Xoshiro(21)
    a, b = randn(rng, dims...), randn(rng, dims...)
    z = complex.(a, b)
    X = rfft(a)
    rd = size(X)
    n = 4
    A = [rand(rng, rd...) for _ in 1:n]
    S = [rand(rng, rd...) for _ in 1:n]
    L = (rand(rng, rd...), rand(rng, rd...))
    items = [MaskItem((k,), 1, 1, k) for k in 1:n]
    pf, pi = plan_rfft(a), plan_irfft(X, dims[1])
    planner(B, R) = plan_brfft(B, dims[1], 1:2; flags = FFTW.UNALIGNED)
    fplanner(R, B) = plan_rfft(R, 1:2; flags = FFTW.UNALIGNED)
    build(ana, syn; kw...) = MaskBankEngine(
        [MaskBank(ana, syn)], items, similar(X); pfwd = pf, pinv = pi, pbwd = plan_brfft(X, dims[1]), scale = 1 / length(a),
        lowpass = L, groups = [ones(rd)], kw...
    )

    # Masks of another kind are applied one output at a time, in chunks too.
    wrapped = [WrappedMask(m) for m in A]
    for x in (a, z), split in (false, true)
        split == (eltype(x) <: Real) && continue
        kw = (; split_complex = split, planner, forward_planner = fplanner, output = x, chunk_samples = 2 * length(X))
        ref = build(A, S; split_complex = split)
        other = build(wrapped, S; kw...)
        @test other.batch !== nothing
        c1, c2 = coefficients(x, n), coefficients(x, n)
        mask_bank_forward!(c1, x, ref; threaded = false)
        mask_bank_forward!(c2, x, other; threaded = false)
        @test all(c2.subbands[k] ≈ c1.subbands[k] for k in 1:n)
        # The lowpass is written by the chunked analysis of a split-complex engine too.
        @test c2.coarse ≈ c1.coarse
        y1, y2 = zero(x), zero(x)
        mask_bank_inverse!(y1, c1, ref; threaded = false)
        mask_bank_inverse!(y2, c2, other; threaded = false)
        @test y2 ≈ y1
    end

    # A forward planner without plans leaves the synthesis to the loop over outputs.
    loop = build(A, S; planner, forward_planner = (R, B) -> nothing, output = a, chunk_samples = 2 * length(X))
    @test loop.batch !== nothing && loop.batch.smasks === nothing
    c = coefficients(a, n)
    mask_bank_forward!(c, a, loop; threaded = false)
    y, yref = zero(a), zero(a)
    mask_bank_inverse!(y, c, loop; threaded = false)
    mask_bank_inverse!(yref, c, build(A, S); threaded = false)
    @test y ≈ yref

    # Tuning an engine whose planner has no plans changes nothing.
    none = build(A, S; planner = (B, R) -> nothing, output = a, chunk_samples = 2 * length(X))
    @test none.batch === nothing
    @test mask_bank_tune(none, coefficients(a, n), a) === none
end

@testitem "Mask-bank engine: scaled masked column sum" tags = [:pyramid] begin
    using MultiscaleFilterBanks: _masked_column_sum!
    B, M = rand(5, 3), rand(5, 3)
    expected = vec(sum(M .* B; dims = 2))
    @test _masked_column_sum!(ones(5), B, M) ≈ 1 .+ expected
    @test _masked_column_sum!(ones(5), B, M, Ref(2.0)) ≈ 1 .+ 2 .* expected
    @test_throws "column sum of (5, 3) and (5, 3) into (4,)" _masked_column_sum!(ones(4), B, M, Ref(2.0))
end
