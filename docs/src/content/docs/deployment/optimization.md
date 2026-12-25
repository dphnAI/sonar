---
title: Optimize a deployment
description: Tune Sonar for latency, throughput, memory use, and startup time.
---

Optimization starts with a production-like workload. A setting that improves
one request can reduce throughput under load. A short prompt benchmark can also
hide prefill limits that appear with long prompts.

Record these values before you change the server:

- Time to first token
- Inter-token latency
- End-to-end request latency
- Requests completed per second
- Input and output tokens per second
- GPU memory use
- KV cache occupancy and request preemptions

Use [`sonar bench`](/deployment/benchmarking/) to measure offline execution,
online serving, startup, and parameter sweeps.

Warm the server before you record results. Use the same prompts, output lengths,
sampling parameters, and concurrency for each comparison.

## Set the GPU memory budget

On CUDA and ROCm, the extensible KV cache sizes itself from memory free after
graph capture and warmup, reserving measured transient memory and a safety
margin. With this path, `--gpu-memory-utilization` defaults to `1.0`.
Leave it unset unless other work needs memory.

An explicit fraction caps the instance's use of total device memory. Lower it
for other processes, weight-transfer buffers, or KV connectors that allocate
additional buffers after startup. On unified-memory devices such as Jetson and
DGX Spark, also leave room for the CPU and operating system:

```bash
sonar serve MODEL --gpu-memory-utilization 0.75
```

The cache is sized once after warmup. It cannot anticipate later allocations by
other processes.

Other platforms and estimate-based fallback paths default to `0.92`. Fallback
applies with `--no-enable-extensible-kv-cache`, explicit cache sizing, or
incompatible connectors. These include LMCache's multi-process connector,
NIXL/Mooncake/MoRIIO on ROCm, and same-host NIXL without an IMEX channel.
In estimate-based mode, the requested fraction of total memory must be free at
startup.

Use `--kv-cache-memory` for an explicit KV cache size. It overrides the fraction
for cache sizing and disables the extensible cache. Reusing the value printed
at startup skips memory profiling, but remove it and re-profile if the GPU or
other memory users change.

## Choose the maximum model length

`--max-model-len` limits the combined prompt and output length. An explicit
limit prevents one request from reserving a context length that the service
does not need.

```bash
sonar serve MODEL --max-model-len 32768
```

Sonar also supports automatic fitting:

```bash
sonar serve MODEL --max-model-len auto
```

`auto` first reads the maximum context length from the model configuration. If
the full context fits, Sonar keeps it. Otherwise, Sonar finds the largest length
that fits in the available KV cache across all workers.

Automatic fitting cannot predict your preferred concurrency. A context length
that fits one request can still leave too little KV cache for many concurrent
requests. Use an explicit lower value when the service has a known context
limit.

The startup log reports when automatic fitting reduces the model length. Check
the final value before you expose the service.

## Size the scheduler

Two limits control the work in a scheduler iteration.

### `--max-num-seqs`

This option limits the active sequences in one iteration. A higher value can
increase throughput. It also increases activation memory, CUDA graph coverage,
and KV cache pressure.

Start with the expected peak concurrency. Reduce the value when startup
profiling uses too much memory or when active requests are frequently
preempted.

```bash
sonar serve MODEL --max-num-seqs 64
```

### `--max-num-batched-tokens`

This option limits the number of scheduled tokens in one iteration. The budget
contains prefill and decode tokens.

A larger value can improve long-prompt throughput. A smaller value gives decode
requests more frequent scheduling opportunities and can reduce inter-token
latency.

Test these cases separately:

1. Short prompts with long outputs
2. Long prompts with short outputs
3. Mixed prompt lengths at production concurrency

Change one scheduler limit at a time.

## Use chunked prefill

Chunked prefill divides a large prompt across scheduler iterations. It prevents
one long prefill from occupying the complete token budget. This can improve
decode latency when long prompts arrive while other requests generate tokens.

Compare time to first token and inter-token latency. A small token budget can
protect decode latency and make long-prefill completion slower.

## Understand KV cache pressure

The KV cache holds attention keys and values for active sequences. Its capacity
depends on:

- Model architecture and number of attention layers
- KV head count and head size
- KV cache data type
- Tensor and pipeline parallel layout
- Memory left after weights, activations, and CUDA graphs

Frequent request preemption indicates that active sequences do not fit in the
KV cache. Preemption repeats model work and increases tail latency.

Apply these changes in order:

1. Reduce `--max-num-seqs`.
2. Reduce `--max-model-len`.
3. Remove an unnecessary `--gpu-memory-utilization` cap when the GPU has headroom.
4. Use FP8 KV cache when the model and platform support it.
5. Add model parallelism when model weights consume most device memory.

Use FP8 KV cache with:

```bash
sonar serve MODEL --kv-cache-dtype fp8
```

Test output quality. Some checkpoints provide calibrated KV scales. Other
checkpoints use default scales or need scale calculation.

On SM100, `SONAR_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB` bounds sparse-indexer
decode logits per chunk (default `2048`, `0` disables chunking). Lower it to
reduce reserved memory. For models using FP32 indexer logits,
`--attention-config.indexer_logits_dtype bfloat16` halves their storage.

## Use prefix caching

Prefix caching is enabled by default. No flag is required.

It reuses KV cache blocks when requests share an identical token prefix. Common
examples include a system prompt, a document prefix, a tool definition, or a
few-shot prompt.

Prefix caching saves prefill work. It does not reduce decode work after the
shared prefix. A cache hit also requires the tokenized prefix and relevant
request properties to match.

Use repeated production prompts to measure its benefit. Disable it for a
controlled comparison:

```bash
sonar serve MODEL --no-enable-prefix-caching
```

Keep it enabled unless the target platform or a specific feature requires it to
be disabled.

### Protect waiting prefixes with QueueGuard

Add `--prefix-cache-eviction queueguard` to a DeepSeek-V4.1 launch with
prefix caching and FCFS admission. QueueGuard protects cached blocks used
by waiting requests, including native SM120's cached sliding-window pages.
It favors requests near the queue head when protected blocks must be
reclaimed. It needs no prefill-cost coefficients or frontier checkpoints
and does not change the model's replay settings.

QueueGuard requires a local KV block pool. It does not support KV
offloading or cache-aware admission.

### Hybrid-model checkpoints

[FlashStates](https://github.com/FutureMLS-Lab/FlashStates) retains recurrent
checkpoints at completed conversation turns, reducing repeated prefill. The
checkpoints also consume GPU cache capacity.

For Qwen3.5-4B on B300 or RTX 6000 Blackwell:

```bash
sonar serve Qwen/Qwen3.5-4B \
  --max-num-seqs 32 \
  --block-size 1024 --mamba-block-size 1024 \
  --mamba-ssm-cache-dtype float32 \
  --mamba-frontier-checkpoint --mamba-prefill-export
```

Prefill export requires a supporting backend. Enable DCP with
`--decode-context-parallel-size N`. Attention groups must share a logical
block size divisible by the recurrent block size. With GQA, TP must exceed
the number of KV heads, such as TP 8 for four KV heads and DCP 2. For GLM's
four-token indexer compression, use `--cp-kv-cache-interleave-size 4`.

Qwen3.5-4B at TP 8 can produce different greedy tokens between cached and
fresh continuation, including with DCP disabled. Validate continuation on
the intended model and topology.

CUDA GLM-5.3-Flash and Kimi-K3 support `--prefill-context-parallel-size N`.
Use `--language-model-only` and `--enforce-eager`. PCP replicates recurrent
computation and KV storage across its ranks.
GLM's FlashInfer sparse attention backend supports PCP or DCP separately,
not both together.

For cost-aware eviction, add `--prefix-cache-eviction gds` and
`--prefill-cost-coefficients D E`, fitted to prefill timings. `1 0` gives a
linear token-count cost model. `--prefix-cache-leaf-last` prefers retaining
each session's newest checkpoint.

## Quantize model weights

Quantized weights reduce model memory. The saved memory can hold a larger KV
cache or allow more model replicas.

The speed result depends on the format and GPU. A smaller weight format can be
slower when its dequantization kernel does not suit the hardware.

Use the generated [quantization matrix](/reference/quantization/) to find the
platform declaration and minimum NVIDIA capability. Then benchmark the exact
checkpoint on the target GPU.

Compare output quality with the unquantized checkpoint. Weight-only formats can
affect model quality even when the serving interface is unchanged.

### Quantization changes

Marlin uses 16-bit activations. `SONAR_MARLIN_INPUT_DTYPE` is no longer accepted.
For supported GPTQ, AWQ, or compressed-tensors weight-only checkpoints with
8-bit activations, select Humming:

```bash
SONAR_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}' \
  sonar serve MODEL --quantization humming
```

Use `{"dtype":"float8e4m3"}` for FP8 activations. The removed `fp_quant` method
and QuTLASS backend are replaced by compressed-tensors checkpoints. NVFP4
checkpoints with supported QuIP Hadamard transforms select Humming on SM100+
unless another linear backend is requested.

Online quantization also accepts `mxfp4_hadamard32` for linear layers and
`lut_b_moe` for MoE experts. LUT-B has a native Rubin SM107 path; other GPUs
emulate its numerics for accuracy checks. Dense layers remain unquantized.
For online MXFP4, an explicit `activation: null` requests BF16 activations,
while an omitted activation uses the method's default.

ModelOpt `INT8_PB_WO` checkpoints use `--quantization modelopt_int8` and require
checkpoint `group_size` metadata. Dense layers support NVIDIA kernels and
ROCm Triton. MoE experts support NVIDIA WNA16 kernels, with one format and
group size across every expert and projection of a layer.

The b12x backend for SM120/SM121 ships with FlashInfer 0.7.2 or newer.
No separate b12x package install is needed. Select attention with
`--attention-backend b12x`.

### Methods, schemes, and kernel selection

A quantization method loads a checkpoint format. A scheme specifies tensor
data and scale formats. Kernels are chosen per layer from that scheme and
the available hardware. A registry entry does not guarantee a usable kernel.
`--linear-backend` selects a global linear backend;
`--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"marlin"}}'`
overrides one quantization family. MoE uses `--moe-backend` separately.
Check the backend table logged at model load for the selected implementation.

By default, kernel selection may retain quantized weights but fall back to
16-bit activations. Set `SONAR_STRICT_QUANT_SCHEME=1` to reject dropping or
changing the requested activation quantization. Selection can still choose a
slower compatible kernel. This does not constrain per-shape fallbacks inside
a kernel or kernels that add activation quantization to a weight-only request.

TorchAO is deprecated. Prefer online quantization or a supported
compressed-tensors, GPTQ, AWQ, or FP8 checkpoint.

### Online conversion

`nvfp4_weight_only` quantizes linear weights while keeping model-dtype
activations and leaving MoE unquantized. It also works as a drafter's
`quantization` setting. Online-created quantized weights stay on GPU even
with `--cpu-offload-gb`; only non-online-quantized layers remain offloaded.

Eligible ModelOpt NVFP4 linears, serialized dynamic-activation FP8 experts,
and supported MXFP4 experts can be converted to another online scheme.
Use `targets` to limit conversion and validate quality, particularly when
converting NVFP4 to MXFP4. Unconverted layers still require native checkpoint
format support. `targets` cannot be combined with the `linear`/`moe` fields.

To quantize an unquantized output head, explicitly name `lm_head` in a target
pattern, such as `re:.*lm_head$`. Broad wildcard targets do not select it.
Supported schemes are per-channel FP8 or weight-only
`int4_per_group_32_asym`. Weight-only FP8 requires CUDA/XPU; use
`fp8_per_channel` on ROCm. A checkpoint-quantized head cannot be requantized.
Tied heads support only asymmetric INT4 and retain the original embedding
weight alongside the new copy, increasing memory. Do not combine a tied
INT4 head with weight updates, or any online head with
`draft_lm_head_quantization` or models that read head weights directly.

On XPU, scaled FP8 linears use W8A8 on native-FP8 Xe3p and default to W8A16
elsewhere. `xpu` forces W8A8 and `xpu_woq` selects W8A16.
Quark MXFP8 weight-only checkpoints keep activations unquantized unless
explicitly overridden.

On ROCm, `--quantization-config.moe.weight int4_per_group_32` selects symmetric
INT4/BF16 experts, using AITER on gfx942 when enabled and Triton otherwise.
For INT4 checkpoints on gfx11, selecting
`--quantization-config.moe.activation int8_per_group_32` uses the RDNA3
INT4/INT8 path for batches up to 64 tokens and WNA16 for larger batches.

### Attention choices

`--attention-backend CAKE` selects FlashInfer Cake on SM100/SM103. Shapes
outside its optimized routes use a slower reference kernel.
On gfx950, AITER FA automatically uses FlyDSL GQA decode/verify for supported
FP8 unshuffled caches, head size 64, GQA ratio 8, up to 16 local KV heads,
and uniform 1–8-query batches without sinks, soft cap, or ALiBi.

ROCm Octave supports RDNA3, CDNA3, and RDNA4 for the supported partial-RoPE
head layout (256 dimensions, 64 rotary). RDNA4 also supports additional
positive integer GQA ratios. It does not support full RoPE, sliding windows,
sinks, ALiBi, soft cap, or encoder attention. Select a supported
`octave_k3v3_compact`, `octave_k3v3`, or `octave_k3v4` cache dtype and evaluate
quality on the served model.

With `deepep_low_latency`, batched FP8 DeepGEMM honors a model's
`swiglu_limit` before SiLU and activation quantization. No extra flag is
needed. HPC fused MoE does not implement this clamp: affected models exclude
it automatically, and explicitly selecting HPC fails rather than dropping
the clamp.

### NF12 from BF16 checkpoints

CUDA installations include the `nf12` package. To encode supported weights
during loading:

```bash
sonar serve Qwen/Qwen3-0.6B --dtype bfloat16 --quantization nf12
```

NF12 requires an NVIDIA GPU with compute capability 8.0 or newer. It stores
BF16 weights losslessly. Kernel accumulation can still differ from the
unquantized implementation.

Sonar encodes linear layers and supported gated-SiLU MoE experts one layer at a
time. Embeddings and the LM head remain unquantized. Unsupported local linear
weight shapes remain unquantized. Unsupported MoE layers retain their checkpoint
format, with a warning. MoE support excludes expert load balancing, fused shared
experts, LoRA, and specialized all-to-all backends.

Compatible models can use fused GEMM/reduce-scatter and GEMM/all-reduce with
NF12 linear layers on SM100-family GPUs.

NF12-encoded linear layers do not support checkpoint weight reloads. Restart
the engine to load new weights.

#### Saved NF12 checkpoints

From a Sonar checkout, convert a local safetensors checkpoint into a new directory:

```bash
uv run --no-sync python tools/convert_nf12_checkpoint.py \
  --model /models/bf16-model --output /models/nf12-model --devices 0
sonar serve /models/nf12-model --dtype bfloat16 --quantization nf12
```

The converter keeps an encoded BF16 matrix only when it saves space and verifies
that decoding recovers the original values. Other tensor dtypes and existing
quantization metadata are preserved. Pass multiple GPU indices, such as
`--devices 0,1,2,3,4,5,6,7`, to convert shards concurrently.

Saved checkpoints support the default or lazy safetensors loader and
`--load-format fastsafetensors`. Sonar decodes each tensor before tensor-parallel
slicing, then applies the requested runtime quantization.
For mixed checkpoints such as Kimi-K3.1-Pro, use
`--quantization-config '{"linear":"nf12"}'` to encode linear layers while retaining
the checkpoint's MXFP4 routed experts.
The published Kimi-K3.1-Pro checkpoint has no MTP prediction layers and cannot
use `--spec-method mtp`.

##### Kimi-K3.1-Pro on eight B300 GPUs

This text-serving configuration uses CUDA graphs and a separate DSpark draft
model. NF12 compresses the BF16 linear weights while the routed experts remain
MXFP4. The NVFP4 target cache and FP8 draft cache use lossy quantization.

```bash
SONAR_USE_RUST_FRONTEND=1 SONAR_ENGINE_READY_TIMEOUT_S=7200 \
sonar serve dphn/Kimi-K3.1-Pro-NF12 \
  --trust-remote-code --tokenizer-mode kimi_k3 --dtype bfloat16 \
  --tensor-parallel-size 8 \
  --quantization-config '{"linear":"nf12"}' \
  --load-format fastsafetensors \
  --gpu-memory-utilization 0.96 \
  --max-num-batched-tokens 8192 --max-num-seqs 512 \
  --max-cudagraph-capture-size 64 \
  --enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3 \
  --speculative-config '{"model":"Inferact/Kimi-K3.1-Pro-DSpark-preview","num_speculative_tokens":5,"method":"dspark","draft_sample_method":"probabilistic","kv_cache_dtype":"fp8_e4m3"}' \
  --additional-config '{"decode_backend":"latency_specialized"}' \
  --kv-cache-dtype nvfp4_ds_mla
```

Set `--tokenizer-mode kimi_k3` explicitly for the Rust chat renderer. The draft
model uses FP8 because its dense MLA backend does not support `nvfp4_ds_mla`.
For K3.1, `latency_specialized` uses fused AttnRes and a fused latent-MoE tail
for supported decode batches. On B300, sparse-attention output gates also
overlap attention work for batches of up to eight tokens.
NF12 combines the attention and indexer query projections for these batches.
The latent-MoE tail reads compressed weights directly for supported shapes
and otherwise decodes a rank-local temporary. Neither path retains decoded
BF16 weights between calls.

For non-speculative serving, omit `--speculative-config` and use
`--gpu-memory-utilization 0.95`.

Set `SONAR_MXFP4_COMPRESS_SCALES=1` to losslessly compress the resident expert
scales with the TRTLLM MXFP4 backend on SM100-family GPUs. The FP4 weights and
checkpoint files are unchanged. Scales are restored into shared scratch before
each expert call. This option is independent of NF12 linear-layer compression
and is off by default because decoding adds latency.
Keep FlashInfer autotuning enabled for the optimized small-batch path.
Eager batches after graph capture use the native routed operation.
Weight reloads and expert load balancing are not supported with this option.

### FP4 MoE on SM120 GPUs

On SM120 GPUs, use `--moe-backend b12x` for supported FP4 MoE checkpoints.
B12x is included in `flashinfer-python`. Do not install the archived standalone
`b12x` package. If it is already installed, remove it and restore the bundled
provider in the same environment as Sonar:

```bash
uv pip uninstall b12x
uv pip install --reinstall --no-deps 'flashinfer-python==0.7.2'
```

B12x supports tensor parallelism, not expert parallelism. Do not combine it with
`--enable-expert-parallel`.

MXFP4 uses MXFP8 activations by default. Set
`SONAR_B12X_MOE_FP4_FORCE_A16=1` to use 16-bit activations instead.
This changes activation precision. Compare output quality and performance on
your workload before you use it in production.

By default, for DeepSeek-V4.1 on SM120, Sonar uses native FP8 sparse indexers from the bundled
DeepGEMM, including 128-row KV-cache pages. If an external DeepGEMM package lacks
the required APIs or SM120 headers, Sonar uses the Triton indexer instead.
`SONAR_USE_DEEP_GEMM=0` forces that fallback; it does not select the MoE backend.
General DeepGEMM GEMMs remain disabled on SM120.

### Native DeepSeek-V4.1 backend on SM120

Set `SONAR_DSV41_SM120_NATIVE=1` and pass
`--attention-backend B12X_DSV41` when you launch DeepSeek-V4.1 to select the
experimental native B12x backend. With DSpark, also set
`"attention_backend": "B12X_DSV41"` in `--speculative-config`.

This path uses packed compressed KV caches, native sparse attention, fused
output projections, and native Engram lookup. It retains Sonar's MoE scheduling.

Decoder row compaction preserves all prompt rows for both `prompt_logprobs`
and fixed-token `prompt_logprob_token_ids` scoring, including fixed-token
requests without ordinary prompt logprobs. Ordinary generation still uses
the bounded decoder window.

With local prefix caching and `--prefix-cache-retention-interval 0` (the
default), the native backend also keeps the early-layer window at the last
reusable boundary of a completed generation. A continuation can reuse the
previous output up to that boundary, including with DSpark. The backend
keeps one extra cache-hit interval of live window history in the default
DSpark configuration. Decoder replay is unchanged.

For BF16 query chunks, including prefill, the backend fuses query/KV RMSNorm
with MXFP8 query quantization and the KV rotary embedding. The query
projection and optional indexer reuse the quantized query with their
original prepared GEMMs. The kernel preserves BF16 normalization rounding
and keeps KV in BF16.

With 16 local query heads, target-model prefill decodes each packed K=V tile
once into shared memory for both QK and PV, mapping indexed pages during the
gather. It retains BF16 attention arithmetic and the native 64-candidate
tile and reduction order. Programs compile during preparation and reuse
caller-owned output/LSE storage across live batch sizes. Other head counts
and draft-model prefill retain the provider route.

Native clustered decode specializes its shared-memory allocation to the
actual candidate width. The eight-way partition and ordered merge are
unchanged; smaller SWA-only partitions no longer reserve indexed-key storage.

The native indexer can split prefill query rows across tensor-parallel ranks
and all-gather the selected indices before attention. Set
`--attention-config '{"indexer_tp_shard_min_rows":2048}'` to enable it for
chunks of at least 2048 rows; the default threshold is 65536. Request/page
metadata retains its global row offsets, including mixed prefill/decode
batches and uneven row splits. Pure decode and CUDA-graph capture retain
their existing path. The candidate-producing layer stays replicated to
avoid gathering its much wider candidate buffer.
The score arithmetic and production top-k policy are unchanged. The existing
top-k kernel resolves exact boundary ties by thread arrival order, so even
repeated unsharded launches can select different tied indices. Do not assume
bit-identical selected indices or final model outputs from row sharding.

The native backend also applies an identity-only missing-argument check to
the verified CuTe argument binder. Its original membership check invokes
tensor equality on a private sentinel, adding exception-handling overhead
to eager launches. The compatibility fix changes no kernel arguments or
GPU arithmetic. It checks the complete binder implementation before replacing
it; unknown implementations stay unchanged and produce a warning.

For mHC boundaries of up to 64 tokens, the backend computes the coefficients
for the next boundary on a separate CUDA stream while attention or the MoE
layer runs. The residual mix, the input collapse, and its RMSNorm stay on the
critical path. Results match the fused B12x kernels bit for bit.

DSpark projects the draft layers' context keys and values together, with one
input quantization. Drafting combines the Markov-logit addition, sampling, and
proposal-cache write when their layouts match. Sampling preserves the existing
dtype rounding, per-request seeds, and noise.

With tensor parallelism, drafting and verification sample on each rank's
vocabulary shard. Only a few values per row cross GPUs, instead of
full-vocabulary logits. A step falls back to gathered logits when any request
uses top-k, top-p, min-p, logits processors such as penalties or logit bias,
logprobs, or structured outputs. These optimizations require no additional
flags.

Use the bundled B12x provider described above. The archived standalone package
is not supported.

Do not combine this path with pipeline parallelism, context parallelism, dual
batch overlap, or LoRA. The existing backend remains the default. Remove the
environment variable and the B12x attention-backend overrides to return to it.

#### Implementation boundaries

Native model policy and preparation live in
`sonar/models/deepseek_v41/sm120/`; B12x worker lifecycle adapters live in
`sonar/v1/worker/b12x_utils.py`. V4.1 message ordering belongs to its
renderer, not the shared V4 renderer. Keep shared configuration and worker
changes limited to dispatch and lifecycle hooks when syncing upstream.

CUDA implementations and their operator registrations are colocated under
`csrc/attention/mla/`, `csrc/moe/`, `csrc/engram/`, and `csrc/collectives/`.
Engram fake implementations are registered by its feature module after the
native operators load, without adding model-specific registrations to global
operator modules.

B12x weight preparation preserves checkpoint-native `[gate; up]` ordering for
both W4A8 and W4A16; the declared `w31` layout controls provider packing.
Do not pre-swap those rows. The fused W4A8 decode kernel admits hidden sizes
divisible by 512 in the range 512–8192; other shapes retain provider kernels.

### Experimental checked PCIe collectives

Set `SONAR_ALLREDUCE_USE_PCIE_PULL=1` on all ranks to select the experimental
paired transport. This disables automatic selection of FlashInfer PCIe IPC.
Explicitly setting `SONAR_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` as well causes
startup to fail.

Initial support targets the native DeepSeek-V4.1 backend on four SM120 GPUs
in one node. The default `paired` transport requires CUDA peer reads
and writes between all selected GPU pairs without crossing a NUMA system link.

This path requires the V2 model runner, BF16 activations, and a model hidden
size of 5120. A speculative draft must use the same TP4 group. Keep adaptive
verification disabled. Do not combine it with pipeline, context, data, or
expert parallelism, dual batch overlap, LoRA, sleep mode, or KV offloading.
Unsupported configurations fail during startup.

The paired kernel handles contiguous two-dimensional tensors with 1–8 rows and
a width of 5120 or 6144. Other shapes retain their existing collective backend.
The reduction adds operands in rank order in FP32, then rounds once to BF16.
This uses a different rounding contract from BF16 NCCL. Do not assume that
the modes are numerically interchangeable.

The same backend also all-gathers contiguous tensors of up to 16 KiB per rank,
such as the per-row packets of vocabulary-parallel sampling. A gather copies
bytes, so its results are identical to NCCL. Larger all-gathers retain their
existing backend.

The engine checks a collective completion snapshot before it releases each
step's tokens or logprobs. With speculation, that snapshot includes both target
and draft collectives. Token copies overlap draft proposal, but output waits
for the final snapshot. A protocol failure stops the engine; it does not switch
the affected collective to NCCL or retry it. Restart the engine after such a
failure.

This option is disabled by default. Compare output quality and latency with
the option disabled before you use it in a deployment.

#### Host-memory transport without P2P

Set `SONAR_ALLREDUCE_PCIE_TRANSPORT=host` together with
`SONAR_ALLREDUCE_USE_PCIE_PULL=1` to use shared, pinned host memory instead
of peer VRAM. This transport requires neither GPU peer access nor a CPU
progress thread. It does not impose the paired transport's same-NUMA
restriction; the TP4, native SM120, and model-runner restrictions above still
apply.

The host kernel handles contiguous BF16 tensors with 1–64 rows and width 5120,
and contiguous all-gathers of up to 1024 bytes per rank. Other shapes retain
their existing collective backend. Reduction rounding and the checked output,
fault, and graph-lifetime contracts are the same as the paired transport.
Small reductions read each peer's input directly. From 16 rows, each 16 KiB
lane has one rank reduce its inputs and publish the result for the other ranks.
This reduces host-memory traffic without a CPU reduction worker.

All workers must share a writable local `/dev/shm` namespace and support CUDA
registration of mapped host memory. GPU placement and host-memory locality
affect performance; benchmark the actual deployment, especially across NUMA
domains. Testing with P2P disabled on server GPUs does not establish performance
on workstation or Max-Q hardware.

For a strictly non-P2P comparison, also disable other custom, FlashInfer, and
symmetric-memory collective backends. `NCCL_P2P_DISABLE=1` and
`NCCL_NVLS_ENABLE=0` constrain NCCL, not those other backends. Verify NCCL's
transport logs rather than assuming its fallback uses host memory.

## Choose parallelism

Tensor parallelism splits model layers across GPUs and reduces weight memory on
each rank. It adds communication to each model step.

Pipeline parallelism splits layers into stages. It can help when tensor
parallel kernels do not scale well across the available interconnect.

Data parallelism creates independent model replicas for throughput when one
replica fits on the selected hardware.

Expert parallelism distributes MoE experts. It can reduce expert weight
pressure and can add all-to-all communication.

See [Choose parallelism](/deployment/parallelism/) for a selection procedure.
Do not add GPUs only to increase the reported batch capacity. Measure the
communication cost and per-request latency.

## Tune speculative decoding

Speculative decoding can reduce inter-token latency. It works best when a cheap
proposer has a high acceptance length.

It also allocates draft-model state and schedules extra work. High request
concurrency can already use the target GPU efficiently. Speculation can reduce
throughput in that condition.

Start with speculation disabled. Add one method and compare:

- Mean acceptance length
- Per-position acceptance rate
- Inter-token latency
- Requests per second
- GPU memory use

See the [speculative decoding guide](/features/speculative-decoding/) for MTP,
DSpark, DFlash, EAGLE, and lookup methods.

## Select compilation behavior

The default hybrid execution uses compiled graphs where they are useful and
eager execution where required. The first run can spend time compiling and
capturing CUDA graphs.

Keep the compilation cache on persistent storage. Reuse the same Sonar commit,
model configuration, PyTorch build, and GPU type to retain cache hits.

Use eager mode for a short development run:

```bash
sonar serve MODEL --enforce-eager
```

Eager mode reduces startup work and usually lowers steady-state performance. Do
not use it as a production default without a benchmark.

CUDA graph capture also consumes memory. Lower `--max-num-seqs` when graph
capture causes startup memory pressure. This reduces the range of captured
batch sizes.

Configure prefill and decode graph coverage separately in `--compilation-config`:

- `prefill_cudagraph_capture_token_sizes` or `max_prefill_cudagraph_capture_tokens`
  controls mixed-query batches in tokens.
- `decode_cudagraph_capture_request_sizes` or `max_decode_cudagraph_capture_requests`
  controls uniform decode batches in requests.

The older `cudagraph_capture_sizes` and `max_cudagraph_capture_size` fields are
deprecated. Larger graph grids increase startup time and consume cache memory.
`max_decode_cudagraph_capture_tokens` also caps wide speculative decode graphs
(default `8192` on SM100). A prefill-only instance can skip decode capture:

```bash
sonar serve MODEL \
  --compilation-config '{"decode_cudagraph_capture_request_sizes": []}'
```

On ROCm gfx10xx, automatic capture now uses the traditional shared grid
instead of NVIDIA SM100's larger separate grids. To retain the former bounds,
explicitly set `max_prefill_cudagraph_capture_tokens: 8192`,
`max_decode_cudagraph_capture_requests` to `max_num_seqs`, and
`max_decode_cudagraph_capture_tokens: 8192`. These are compatibility values,
not tuned recommendations.

For custom ops, use JSON list entries separately, for example
`--compilation-config.custom_ops '["all","-op_name"]'`.

`SONAR_BATCH_INVARIANT=1` selects fixed reduction paths, including separate
MoE LoRA shrink/expand kernels and supported invariant weight-only linears.
For vision FlashAttention, it disables Split-KV with FA3 on Hopper and selects
FA2 on B200. This can change performance and does not replace quality testing.

To replace supported HF fast tokenizers with fastokens, install fastokens
0.3.6 or newer before setting `SONAR_USE_FASTOKENS=1`.

## Optimize startup

Model download, weight loading, quantization setup, compilation, and CUDA graph
capture can each dominate startup.

Use these practices:

- Keep model files in a persistent Hugging Face cache.
- Keep the compilation cache between restarts.
- Avoid changing shape-related flags when you need cache reuse.
- Use local storage with adequate read throughput for large checkpoints.
- Warm one replacement replica before you stop the old replica.

Do not use startup time as the only reason to enable eager mode. Long-running
services usually recover compilation cost through better steady-state
performance.

## A repeatable tuning procedure

1. Set the required context length.
2. Reserve memory for other processes and unified-memory host workloads.
3. Test the default scheduler settings.
4. Tune `--max-num-seqs` for the expected concurrency.
5. Tune `--max-num-batched-tokens` for the prompt mix.
6. Check KV cache preemption and cache hit behavior.
7. Test quantization or FP8 KV cache when memory is the limit.
8. Select parallelism when the model does not fit or one replica is too slow.
9. Add speculative decoding when inter-token latency is still the limit.
10. Repeat the complete production-like benchmark.

Keep the baseline results with the deployment configuration. This makes a
performance regression visible after a model or Sonar update.
