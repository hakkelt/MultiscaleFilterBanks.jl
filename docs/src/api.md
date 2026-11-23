```@meta
CurrentModule = MultiscaleFilterBanks
```

# [API reference](@id api)

Every name below is `public` but not exported; import it by name, as in `using MultiscaleFilterBanks: CDF97`.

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
