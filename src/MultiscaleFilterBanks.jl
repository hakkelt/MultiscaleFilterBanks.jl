"""
    MultiscaleFilterBanks

Shared core of the multiscale, multidirectional filter-bank transforms
[Contourlets.jl](https://github.com/hakkelt/Contourlets.jl) (2-D contourlets),
[Surfacelets.jl](https://github.com/hakkelt/Surfacelets.jl) (3-D surfacelets) and
[Shearlets.jl](https://github.com/hakkelt/Shearlets.jl) (2-D and 3-D shearlets):
everything that is neither 2-D nor 3-D specific.

The package exports nothing; its API is declared `public`.  Load names
explicitly, e.g. `using MultiscaleFilterBanks: CDF97, upsample_filter`.  The
downstream packages re-export the filter names, so their users do not need to.
The [API reference](https://hakkelt.github.io/MultiscaleFilterBanks.jl/stable/api/)
documents every name below.

- Filters: [`FilterPair`](@ref), [`ReadOnlyTaps`](@ref), [`CDF97`](@ref), [`upsample_filter`](@ref).
- Nonsubsampled pyramid: `nsp_atrous_filters`, `nsp_responses`, `centered_dtft`.
- Mask-bank engine: `MaskBankEngine`, `MaskBank`, `MaskItem`, `SparseMask`, `ProductMask`, `IdentityMask`,
  `mask_apply!`, `mask_accumulate!`, `mask_scale!`, `mask_bank_tune`, `mask_bank_forward!`,
  `mask_bank_inverse!`, `mask_bank_stream_forward!`, `mask_bank_stream_inverse!`, `mask_bank_subband`, `mask_bank_coarse`, `mask_bank_storage`,
  `is_last_axis_slice`.
- Threading: `loop_threaded`, `foreach_chunk`, `chunked_sum!`,
  `add_partials!`, `n_tasks`, `with_fftw_threads`.
- Batching over output stacks: `even_chunks`, `leading_slices`, `DEFAULT_CHUNK_SAMPLES`.
- Element types and boundaries: `data_eltype`, `filter_eltype`, `clamp_idx`.
- Host or device: `is_device_array`, `storage_array`, `storage_type`.
"""
module MultiscaleFilterBanks

using Compat: @compat
using FastBroadcast: @..
using GPUArraysCore: AbstractGPUArray
using LinearAlgebra: mul!
using Polyester: @batch
using NestedThreading: NestedThreading

include("threading.jl")
include("types.jl")
include("filter_utils.jl")
include("cdf97.jl")
include("boundary.jl")
include("device.jl")
include("atrous.jl")
include("masks.jl")
include("mask_bank.jl")

function __init__()
    _LOOP_THREADS[] = Threads.nthreads()
    _register_loop_pool()
    return nothing
end

@compat public FilterPair, ReadOnlyTaps, CDF97, upsample_filter,
    nsp_atrous_filters, nsp_responses, centered_dtft,
    MaskBankEngine, MaskBank, MaskItem, SparseMask, ProductMask, IdentityMask, mask_apply!, mask_accumulate!, mask_scale!, mask_bank_forward!, mask_bank_inverse!, mask_bank_stream_forward!, mask_bank_stream_inverse!, mask_bank_subband, mask_bank_coarse, mask_bank_storage, mask_bank_tune,
    is_last_axis_slice,
    loop_threaded, foreach_chunk, chunked_sum!, add_partials!, n_tasks, with_fftw_threads,
    even_chunks, leading_slices, DEFAULT_CHUNK_SAMPLES,
    data_eltype, filter_eltype, clamp_idx,
    is_device_array, storage_array, storage_type

end # module
