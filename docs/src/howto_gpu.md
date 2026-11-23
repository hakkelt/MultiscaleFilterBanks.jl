```@meta
CurrentModule = MultiscaleFilterBanks
```

# [Run on a GPU](@id howto-gpu)

A [`MaskBankEngine`](@ref) runs on any array type that has FFT plans
(AbstractFFTs.jl) and broadcasting: CUDA.jl's `CuArray`, for example. Its
analysis and synthesis are broadcasts and FFTs, so the same code runs on the host
and on a device. The engine needs every array on the device: the data, the
spectrum buffer, the masks and the coefficient arrays. The code on this page
needs a CUDA device, so the documentation build does not run it.

## Check where data lives

[`is_device_array`](@ref) tells whether an array's data lives on a device,
looking through views, reshapes and other wrappers. [`storage_type`](@ref)
gives the unwrapped array type, the destination for `Adapt.adapt` when moving
host tables to the device of `x`:

```jldoctest
julia> using MultiscaleFilterBanks: is_device_array, storage_type

julia> x = view(rand(Float32, 8, 8), 2:5, :);

julia> is_device_array(x), storage_type(x)
(false, Array)
```

## Move masks to the device

Build masks on the host, then convert each kind:

```julia
using CUDA, FFTW
using MultiscaleFilterBanks: SparseMask, ProductMask, IdentityMask

todevice(m::AbstractArray) = CuArray(m)
todevice(m::SparseMask) = SparseMask(m.dims, CuArray(m.idx), CuArray(m.val))
todevice(m::ProductMask) = ProductMask(map(CuArray, m.factors)...)
todevice(m::IdentityMask) = m
```

## Batch the FFTs

On a device, one output at a time leaves it mostly idle: each output is a small
product and one FFT. Give the engine a `planner` and it runs the analysis in
chunks of outputs, with one product and one batched FFT per chunk. A
`forward_planner` does the same for the synthesis. Each planner receives two
stacks with the chunk's outputs along a trailing axis and returns a plan over
the leading axes. For real 2-D data of size `dims`, with `ana`, `syn` and
`items` built as in [Build a transform on the mask-bank engine](@ref howto-engine):

```julia
x = CuArray(rand(Float32, dims...))
X = similar(x, ComplexF32, dims[1] ÷ 2 + 1, dims[2])
engine = MaskBankEngine(
    [MaskBank(map(todevice, ana), map(todevice, syn))], items, X;
    pfwd = plan_rfft(x), pinv = plan_irfft(X, dims[1]),
    pbwd = plan_brfft(X, dims[1]), scale = 1 / length(x),            # required by planner
    planner = (B, R) -> plan_brfft(B, dims[1], 1:2),                  # spectra → outputs
    forward_planner = (R, B) -> plan_rfft(R, 1:2),                    # outputs → spectra
    output = x,                                                       # an array like one output
)
```

A chunk holds at most `chunk_samples` spectrum samples (default
[`DEFAULT_CHUNK_SAMPLES`](@ref)); larger chunks use more device memory. A
planner may return `nothing` for an array type without batched plans; the
engine then runs one output at a time.

If the coefficient container stores its outputs as the slices of one array
along its last axis, in item order, return that array from
[`mask_bank_storage`](@ref). The batched FFT then writes a chunk's outputs in
place instead of copying each one:

```julia
struct Stacked{S, A}
    storage::S                   # size (dims..., number of outputs)
    subbands::Vector{A}          # views of its slices
end
MultiscaleFilterBanks.mask_bank_subband(c::Stacked, (k,)) = c.subbands[k]
MultiscaleFilterBanks.mask_bank_storage(c::Stacked) = c.storage
```

## Tune the chunk length

The best chunk length depends on the device and the grid.
[`mask_bank_tune`](@ref) times the transform with several chunk lengths, with
and without the batched synthesis, and returns an engine with the fastest
setting. It overwrites the coefficients and the input it is given:

```julia
engine = mask_bank_tune(engine, coeffs, zero(x))
```

## Threads

A device engine runs one task: [`n_tasks`](@ref) is one for device arrays, whose
FFTs are already parallel. Leave `planner` unset for host arrays, where
threading over the outputs is faster.
