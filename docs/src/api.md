```@meta
CurrentModule = MultiscaleFilterBanks
```

# API Reference

MultiscaleFilterBanks exports nothing; every name below is `public`. Load the ones
you need explicitly, e.g. `using MultiscaleFilterBanks: CDF97, upsample_filter`.

```@docs
MultiscaleFilterBanks
```

## Filters

```@docs
FilterPair
ReadOnlyTaps
CDF97
upsample_filter
```

## Nonsubsampled pyramid

```@docs
nsp_atrous_filters
nsp_responses
centered_dtft
```

## Mask-bank engine

The engine behind the nonsubsampled transforms of the downstream packages: a
nonsubsampled pyramid followed by nonsubsampled directional banks, run as
pointwise products on the DFT grid in any dimension.

```@docs
MaskBankEngine
MaskBank
MaskItem
SparseMask
ProductMask
IdentityMask
mask_apply!
mask_accumulate!
mask_scale!
mask_bank_forward!
mask_bank_inverse!
mask_bank_stream_forward!
mask_bank_stream_inverse!
mask_bank_subband
mask_bank_coarse
mask_bank_storage
mask_bank_tune
is_last_axis_slice
```

## Threading

```@docs
loop_threaded
foreach_chunk
chunked_sum!
add_partials!
n_tasks
with_fftw_threads
```

## Batching over output stacks

```@docs
even_chunks
leading_slices
DEFAULT_CHUNK_SAMPLES
```

## Element types and boundaries

```@docs
data_eltype
filter_eltype
clamp_idx
```

## Host or device

```@docs
is_device_array
storage_array
storage_type
```
