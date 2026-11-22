@testitem "Host or device" tags = [:primitives] begin
    using MultiscaleFilterBanks: is_device_array, storage_array, storage_type
    using JLArrays, SparseArrays
    # Host arrays of every kind, plain or wrapped.
    for x in (zeros(4, 4), trues(4, 4), reshape(1.0:16.0, 4, 4), sprand(4, 4, 0.5), view(zeros(4, 4), 1:2, :), transpose(zeros(4, 4)))
        @test !is_device_array(x)
    end
    @test storage_array(view(reshape(1.0:16.0, 4, 4), 1:2, :)) === 1.0:16.0
    @test storage_type(view(trues(4, 4), :, 1)) === BitArray
    # Device arrays, plain or wrapped, report their storage type.
    g = JLArray(zeros(Float32, 4, 4, 2))
    @test is_device_array(JLArray{Float32, 2}) && !is_device_array(Matrix{Float32})
    for x in (g, view(g, :, :, 1), PermutedDimsArray(g, (3, 1, 2)), reshape(g, 8, 4))
        @test is_device_array(x)
        @test storage_type(x) === JLArray
    end
end
