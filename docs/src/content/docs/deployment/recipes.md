---
title: Deployment recipes
description: Starting configurations for common Sonar hardware layouts.
---

Replace each model name with a checkpoint that fits the device. Treat the
commands as baselines and run the [optimization procedure](/deployment/optimization/).
Measure each result with [`sonar bench`](/deployment/benchmarking/).

## One consumer NVIDIA GPU

```bash
sonar serve Qwen/Qwen3-8B-AWQ \
  --max-model-len auto \
  --max-num-seqs 16
```

Use a quantized checkpoint when weights leave too little KV cache.

## One datacenter GPU

```bash
sonar serve Qwen/Qwen3-32B \
  --max-model-len auto \
  --max-num-seqs 64
```

Increase scheduler limits only after memory profiling and a concurrency test.

## Eight-GPU NVLink server

```bash
sonar serve LARGE_MODEL \
  --tensor-parallel-size 8 \
  --max-model-len auto
```

Keep the tensor-parallel group inside the NVLink domain.

## Two eight-GPU nodes

```bash
sonar serve VERY_LARGE_MODEL \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 2 \
  --distributed-executor-backend ray
```

Start the cluster runtime on both nodes and verify the GPU resource count before
you launch Sonar. Keep tensor parallel traffic within each node.

## Mixture-of-experts model

```bash
sonar serve MOE_MODEL \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --enable-eplb
```

Measure all-to-all traffic and expert imbalance. Disable EPLB for a baseline.

For DeepEP builds using NCCL older than 2.31, keep the runtime NCCL version
matched to the build. Rebuild DeepEP after changing it. The EP installer
reports whether it applied the pinned GIN barrier patch; investigate a skipped
patch before using an unpinned DeepEP revision.

## AMD ROCm

```bash
sonar serve MODEL --max-model-len auto
```

Use a Sonar wheel or source build for ROCm that matches the installed ROCm
version.

HY4 checkpoints (`tencent/Hy4-preview` and `tencent/Hy4-preview-FP8`) use
breakable HIP graphs by default on ROCm. No
`SONAR_USE_BREAKABLE_CUDAGRAPH` override is needed. The AMD backbone does not
support `torch.compile`; use `--enforce-eager` to debug without graphs.

MiniMax M3 can reuse sparse top-k indices on ROCm with
`--hf-overrides '{"text_config":{"use_index_cache":true,"index_topk_freq":4}}'`.
Index sharing is disabled by default.

HY4 Flash and DFly require gfx950 on ROCm; gfx942 is rejected for those paths.
Use `SONAR_ROCM_USE_AITER=1` and
`SONAR_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`. The default AITER sparse kernel
can read incorrect rows when a layer's cache exceeds 4 GiB.
HY4 Flash accepts `auto`, `bfloat16`, or `fp8_ds_mla` KV with OCP FP8,
does not support LoRA, and supports PP only on CUDA.

Inkling 2 Small on ROCm requires CDNA3/CDNA4 and an all-MXFP8 expert checkpoint
such as `thinkingmachines/Inkling-2-Small-MXFP8`. NVFP4 experts are CUDA-only.
Inkling 2 Mini, LoRA, and routed-expert return are unsupported on ROCm.

On gfx950 with TP and AITER, MuseSpark can opt into
`--additional-config '{"ulysses_prefill":"full"}'` for token-sharded eager
steps. It keeps full FP8 QKV/output projection copies on each rank, reducing
KV capacity, and cannot use LoRA. `output_only` keeps only the output copy.
Large decode batches can also use this path; it is disabled by default.

## DeepSeek V4.1 Engram tables

Packed MXFP4 Engram tables are selected by checkpoint metadata and support CPU
offload, shared host storage, and GPU peer reads. Do not override their packed
format independently of the checkpoint.

To split GPU tables across engines in one NVLink domain, set
`--engram-config.cpu_offload false`, `--engram-config.peer_group_size N`, and
the same fresh `--engram-config.peer_group_store PATH` for every engine.
`N` is the total GPU count across the engines. This requires CUDA fabric
handles/IMEX, TP=1, and PP=1. Weight reload is unsupported; restart the whole
group when any engine restarts.

`peer_group_transport=nvlink` can instead place offloaded shards in Grace
Extended GPU Memory. This needs host NUMA VMM support and sufficient Grace
memory in addition to IMEX. `peer_group_transport=rdma` gathers from host
or HBM shards through mlx5 devices; use a trusted network because peers
exchange memory keys. Host-shard peers on one node must share a user and
PID namespace. `peer_group_rdma_inflight` defaults to eight and limits
prefill-sized gathers when engines step independently.

Qwen3.8-Flash-Next-FP8 can use this pool with `peer_group_fetch=sync`.
Keep `disk_offload` and `embedding_across_dp` false. Use a full checkpoint,
not `ipc_cache` or `sharded_state`; weight updates require group restart.
Without UVA on NVIDIA, Qwen4Exp can stage rows from host memory per step,
but each DP replica then holds its own table.

`SONAR_ROCM_ENGRAM_HIP_VMM=1` opts into HIP VMM shared host tables.
Leave it off on affected amdgpu drivers: allocated host memory can remain
unreclaimable after process exit until reboot
([ROCm issue](https://github.com/ROCm/rocm-systems/issues/13573)).

## Jetson Thor

```bash
sonar serve SMALL_MODEL \
  --max-model-len auto \
  --gpu-memory-utilization 0.80 \
  --max-num-seqs 8
```

GPU memory and system memory share the same physical DRAM on Thor. Leave space
for the operating system, model download, and media preprocessing.

## CPU development

```bash
SONAR_TARGET_DEVICE=cpu sonar serve SMALL_MODEL \
  --max-model-len 4096 \
  --max-num-seqs 4
```

Set `SONAR_CPU_KVCACHE_SPACE` to a conservative GiB value. CPU serving is
useful for functional tests and low-rate workloads.

With `SONAR_CPU_OMP_THREADS_BIND=nobind`, `OMP_NUM_THREADS` controls the
OpenMP thread count. With binding enabled and Intel OpenMP preloaded, Sonar
sets worker affinity and defaults `KMP_BLOCKTIME=5` and `KMP_TPAUSE=0`.
Explicit values for the latter two are preserved.

## Nemotron Labs Diffusion

These checkpoints use masked block diffusion by default. Set
`--diffusion-config` for `canvas_length`, `selection_policy`, and
`confidence_threshold` model options. Request temperature still applies.
For ordinary autoregressive generation from the same checkpoint, use
`--hf-overrides '{"ar_mode":true}'`.

## Alpamayo 2 Edge

`nvidia/Alpamayo2-Edge` serves visual reasoning and meta-actions, not the
trajectory expert. For pre-resized driving cameras, set
`--mm-processor-kwargs '{"do_resize":false}'`; per-request overrides require
`--trust-request-mm-kwargs`. To stop after meta-actions, supply the token ID
of `<|traj_future_start|>` in `stop_token_ids`. Follow the checkpoint's
reference prompt; routine scenes may produce `<NOMINAL>`.

## Intel XPU

Qwen3.5 uses eager execution on XPU. MoE decode fusion is opt-in; use the
configuration and deployment restrictions in
`sonar/models/qwen3_5/xpu/specialized_decode/README.md` rather than CUDA
tuning flags.
