@testitem "CDF97 coefficients" tags = [:filters] begin
    using MultiscaleFilterBanks: CDF97
    # DC gain of analysis LP should be ≈ 1
    @test abs(sum(CDF97.h) - 1.0) < 1.0e-12
    # Synthesis LP sums to ≈ 2 (compensates for factor-2 upsampling in LP stage)
    @test abs(sum(CDF97.g) - 2.0) < 1.0e-12
end

@testitem "FilterPair eltype" tags = [:filters] begin
    using MultiscaleFilterBanks: FilterPair, CDF97
    @test eltype(CDF97) == Float64
    @test eltype(FilterPair([1.0f0], [1.0f0])) == Float32
    @test_throws "the analysis filter h is empty" FilterPair(Float64[], [1.0])
    @test_throws "the synthesis filter g is empty" FilterPair([1.0], Float64[])
end

@testitem "FilterPair type promotion" tags = [:filters] begin
    using MultiscaleFilterBanks: FilterPair
    fp = FilterPair([1.0f0, 2.0f0], [1.0, 2.0])   # Float32 vs Float64
    @test eltype(fp) == Float64
    @test fp.h == [1.0, 2.0]
    @test fp.g == [1.0, 2.0]
end

@testitem "FilterPair equality and read-only taps" tags = [:filters] begin
    using MultiscaleFilterBanks: FilterPair, CDF97, ReadOnlyTaps
    a = FilterPair([0.5, 1.0, 0.5], [0.25, 0.5, 0.25])
    b = FilterPair([0.5, 1.0, 0.5], [0.25, 0.5, 0.25])
    @test a == b
    @test hash(a) == hash(b)
    @test isequal(a, b)
    @test a != FilterPair([0.5, 1.0, 0.5], [0.25, 0.5, 0.0])
    @test FilterPair(Float32[0.5, 1, 0.5], Float32[0.25, 0.5, 0.25]) == a
    @test length(Set([a, b, CDF97])) == 2
    # The pair copies its input and cannot be written to.
    h = [0.5, 1.0, 0.5]
    c = FilterPair(h, h)
    h[1] = 0.0
    @test c.h == [0.5, 1.0, 0.5]
    @test c.h isa ReadOnlyTaps{Float64}
    @test ReadOnlyTaps([1, 2]) isa ReadOnlyTaps{Int}
    @test ReadOnlyTaps([0.5, 1.0]) == ReadOnlyTaps{Float64}([0.5, 1.0]) == ReadOnlyTaps{Float64}(Float32[0.5, 1.0])
    @test_throws "read-only" CDF97.h[1] = 0.0
    @test_throws ArgumentError c.g[2] = 0.0
    @test copy(CDF97.h) isa Vector{Float64}
    @test sum(CDF97.h) ≈ 1.0
end

@testitem "upsample_filter" tags = [:filters] begin
    using MultiscaleFilterBanks: upsample_filter
    h = [1.0, 2.0, 3.0]
    @test upsample_filter(h, 1) == h
    hu = upsample_filter(h, 2)
    @test length(hu) == 5
    @test hu == [1.0, 0.0, 2.0, 0.0, 3.0]
    @test upsample_filter([1.0f0, 2.0f0], 3) == Float32[1, 0, 0, 2]
    @test upsample_filter(h, Int32(2)) == hu
end

@testitem "upsample_filter invalid factor" tags = [:filters] begin
    using MultiscaleFilterBanks: upsample_filter
    @test_throws ArgumentError upsample_filter([1.0, 2.0], 0)
end

@testitem "element-type convention" tags = [:filters] begin
    using MultiscaleFilterBanks: data_eltype, filter_eltype
    @test data_eltype(Int) === Float64
    @test data_eltype(Float32) === Float32
    @test data_eltype(ComplexF32) === ComplexF32
    @test data_eltype(zeros(Int, 2, 2)) === Float64
    @test data_eltype(zeros(ComplexF32, 2)) === ComplexF32

    @test filter_eltype(Float64) === Float64
    @test filter_eltype(Float32) === Float32
    @test filter_eltype(ComplexF64) === Float64
    @test filter_eltype(ComplexF32) === Float32
    @test filter_eltype(Int) === Float64
end
