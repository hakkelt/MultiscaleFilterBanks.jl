@testitem "foreach_chunk / chunked_sum! cover 1:n once" tags = [:primitives] begin
    using MultiscaleFilterBanks: foreach_chunk, chunked_sum!, _chunk, n_tasks
    for n in (1, 5, 17), nt in (1, 2, 3, 4), threaded in (false, true)
        seen = zeros(Int, n)
        tasks = zeros(Int, n)
        foreach_chunk(n, nt; threaded) do range, t
            seen[range] .+= 1
            tasks[range] .= t
        end
        @test all(==(1), seen)
        @test issorted(tasks)
        acc = fill(1.0, 3)
        partials = [zeros(3) for _ in 2:nt]
        chunked_sum!(acc, partials, n; threaded) do a, range, t
            for i in range
                a .+= i
            end
        end
        # Unthreaded, task 1 sums everything into `acc` itself.
        @test acc == fill(1.0 + n * (n + 1) ÷ 2, 3)
    end
    @test n_tasks(zeros(2), 1) == 1
    @test n_tasks(zeros(2), 100) == Threads.nthreads()
    # Any integer counts.
    @test n_tasks(zeros(2), Int32(1)) == 1
    seen = zeros(Int, 5)
    foreach_chunk(Int32(5), UInt8(2)) do range, _
        seen[range] .+= 1
    end
    @test all(==(1), seen)
    @test chunked_sum!((a, r, _) -> (a .+= sum(r)), zeros(1), [zeros(1)], Int32(4)) == [10.0]
end

@testitem "FFT tasks per thread on the host and one on a device" tags = [:primitives] begin
    using MultiscaleFilterBanks: _n_fft_tasks
    using JLArrays
    @test _n_fft_tasks(zeros(4)) == Threads.nthreads()
    @test _n_fft_tasks(JLArray(zeros(4))) == 1
    @test _n_fft_tasks(view(zeros(4), 1:2)) == 1
end

@testitem "even_chunks" tags = [:primitives] begin
    using MultiscaleFilterBanks: even_chunks
    @test even_chunks(0, 3) == UnitRange{Int}[]
    @test even_chunks(5, 10) == [1:5]
    @test_throws "n must be ≥ 0, got -3" even_chunks(-3, 2)
end

@testitem "foreach_chunk rethrows and stays threaded" tags = [:primitives] begin
    using MultiscaleFilterBanks: foreach_chunk
    nt = max(2, Threads.nthreads())
    @test_throws DimensionMismatch foreach_chunk(nt, nt; threaded = true) do range, t
        t == 2 && throw(DimensionMismatch("chunk $t"))
    end
    # Polyester's workers survive the error: the next loop still covers 1:n once
    # and, with threads, runs on more than one of them.
    seen = zeros(Int, 4nt)
    ids = zeros(Int, nt)
    work = zeros(nt)
    foreach_chunk(4nt, nt; threaded = true) do range, t
        seen[range] .+= 1
        ids[t] = Threads.threadid()
        for i in 1:2_000_000
            work[t] += sin(i)
        end
    end
    @test all(==(1), seen)
    Threads.nthreads() > 1 && @test length(unique(ids)) > 1
end

@testitem "foreach_chunk avoids @batch inside a caller's threaded loop" tags = [:primitives] begin
    using MultiscaleFilterBanks: _batch_safe, foreach_chunk
    # A task of a caller's `@threads`/`@spawn` runs on the default pool.
    @test fetch(Threads.@spawn _batch_safe()) == false
    # Nested use still covers every item once.
    seen = zeros(Int, 4, 16)
    Threads.@threads for b in 1:4
        foreach_chunk(16, 4; threaded = true) do range, t
            seen[b, range] .+= 1
        end
    end
    @test all(==(1), seen)
end

@testitem "NestedThreading budgets turn the loops serial" tags = [:primitives] begin
    using MultiscaleFilterBanks: loop_threaded
    using NestedThreading
    @test loop_threaded(true) == (Threads.nthreads() > 1)
    @test loop_threaded(false) == false
    @test with_threads_disabled(() -> loop_threaded(true)) == false
    @test with_threads_disabled(() -> loop_threaded(true); only = (:fftw,)) == (Threads.nthreads() > 1)
    inside = zeros(Bool, 4)
    @budgeted_threads for b in 1:4
        inside[b] = loop_threaded(true)
    end
    Threads.nthreads() >= 4 && @test !any(inside)
    @test loop_threaded(true) == (Threads.nthreads() > 1)
end

@testitem "add_partials! host and generic paths" tags = [:primitives] begin
    using MultiscaleFilterBanks: add_partials!, chunked_sum!
    using Random
    rng = Xoshiro(42)
    for n in (7, 5000, 100_000), np in (0, 1, 3), threaded in (false, true)
        acc = randn(rng, ComplexF64, n)
        parts = [randn(rng, ComplexF64, n) for _ in 1:np]
        expect = foldl(+, parts; init = copy(acc))
        # A non-`Array` accumulator takes the broadcast path.
        acc2 = view(copy(acc), :)
        @test add_partials!(acc, parts; threaded) ≈ expect
        @test add_partials!(acc2, parts; threaded) ≈ expect
    end
    # A partial of another size is rejected before any sample is touched.
    acc = zeros(8)
    @test_throws "a partial of size (4,) does not match acc of size (8,)" add_partials!(acc, [ones(8), ones(4)])
    @test acc == zeros(8)
    # Any task cap gives the same sum; the cap must be positive.
    parts = [randn(rng, 100_000) for _ in 1:3]
    acc = randn(rng, 100_000)
    expect = acc .+ sum(parts)
    for tasks in (1, 2, Int32(64))
        @test add_partials!(copy(acc), parts; tasks) ≈ expect
    end
    @test_throws "tasks must be ≥ 1, got 0" add_partials!(copy(acc), parts; tasks = 0)
    @test_throws DimensionMismatch chunked_sum!((a, r, _) -> nothing, zeros(8), [zeros(4)], 2; threaded = true)
end

@testitem "with_fftw_threads scopes the FFTW count" tags = [:primitives] begin
    using MultiscaleFilterBanks: with_fftw_threads
    using FFTW, NestedThreading
    FFTW.set_num_threads(1)
    @test with_fftw_threads(() -> FFTW.get_num_threads(), 3) == 3
    @test FFTW.get_num_threads() == 1
    # An enclosing restriction wins over the request.
    @test with_threads_disabled(() -> with_fftw_threads(() -> FFTW.get_num_threads(), 3)) == 1
    @test FFTW.get_num_threads() == 1
end
