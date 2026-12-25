---
title: Model loading and storage
description: Control model downloads, revisions, caches, and weight loading.
---

Sonar accepts a Hugging Face repository name or a local model directory. Local
directories must contain the model configuration, tokenizer files, and weight
files required by the selected architecture.

## Authenticate to Hugging Face

```bash
export HF_TOKEN="hf_..."
sonar serve ORGANIZATION/PRIVATE_MODEL
```

Give the token read access only. Do not put it in a command argument or image
layer.

## Pin a revision

```bash
sonar serve ORGANIZATION/MODEL \
  --revision MODEL_COMMIT \
  --tokenizer-revision TOKENIZER_COMMIT
```

A branch or tag can change. Use commit identifiers when a deployment must be
reproducible.

## Select cache storage

Use `HF_HOME` to place the Hugging Face cache on persistent storage:

```bash
export HF_HOME=/srv/sonar/huggingface
sonar serve ORGANIZATION/MODEL
```

The cache needs enough temporary space for concurrent downloads and extracted
metadata. Keep it outside a small container writable layer.

Use `--download-dir` when Sonar should use a specific model download location.

## Prepare an offline host

Download and verify the complete model on a connected machine. Copy the
snapshot to the offline host and pass its local path:

```bash
sonar serve /models/qwen3-8b
```

Include tokenizer files and custom code. Test startup with network access
disabled before you move the image into production.

The Rust frontend can use cached tokenizer and configuration files when the Hub
is unavailable. Set `HF_HUB_OFFLINE=1` to skip Hub requests.

## Choose a load format

The default `auto` format selects a compatible loader from the checkpoint.
Safetensors is the normal Hugging Face format. Other loaders can improve
startup on a supported storage system.

Set a load format only when the checkpoint or storage stack requires it:

```bash
sonar serve MODEL --load-format safetensors
```

Use the [server argument reference](/reference/server-arguments/) to inspect
available loaders and their dependencies.

## Share preload warmup caches

`sonar preload` can reuse autotune tables through a trusted Mooncake Store:

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake.json \
sonar preload --model MODEL --tensor-parallel-size 4 \
  --warmup-cache-stores mooncake
```

Start the Store first. A standalone Store avoids contributing host memory from
every daemon. Local disk is checked first, then the configured stores. Cache
misses fall back to peer seeding or local tuning.

Compiled-cache reuse additionally needs a live authenticated D2D source and
matching Store configuration on both sides. A Store alone cannot cold-start
compiled caches. Only use trusted stores because writers can influence the
artifacts loaded by other nodes.

Preloaded shared weights count toward the engine's GPU memory budget. A disk
fallback does not stop the daemon or release its cached weights.

### Local sharing and peer seeding

Start a daemon with `sonar preload --model MODEL`, then attach with
`sonar serve MODEL --load-format ipc_cache`. Wait for each rank's socket to
become ready after loading, post-processing, and warmup; earlier engine
starts fall back to disk. The daemon must load from disk or a peer, not
`ipc_cache`. Target daemons cover every PP stage; draft daemons cover the
last stage.

`--weight-cache-backend torch_ipc` is the default on CUDA/ROCm.
`vmm_ipc` uses exportable CUDA/HIP virtual-memory allocations on Linux.
Engines negotiate the backend with the daemon. VMM packs storages toward
a 1 GiB logical cap; `--weight-cache-vmm-max-allocation-bytes 0` disables
packing. Allocation padding counts toward GPU memory use.

Sharing is zero-copy only. Do not mutate shared weights or use sleep mode
with this loader. Match the Sonar build, model revision, dtype, quantization,
kernel selections, and parallel layout. Multimodal component choices
(`--language-model-only`, `--mm-encoder-only`, and zero modality limits)
must also match. Both processes must run on the same node as the same user.

`--weight-cache-seed` can initialize a mirror daemon from a live replica.
`peer_ipc` is node-local; `rdma` requires Mooncake and authentication on both
sides. The mirror owns its copied weights and does not need the source
after acknowledgment. Graceful source shutdown waits up to five minutes for
outstanding copy acknowledgments.

Preprocessed-weight support is kernel-specific. New supported dense paths
include AutoRound MXFP8; compressed-tensors W8A8 FP8 with CUTLASS, supported
128×128 block FP8 with CUTLASS, and WNA16 with Marlin; and ModelOpt
`INT8_PB_WO` with Marlin. These do not imply support for the corresponding
MoE layers, transform wrappers, or other backends. Select the same backend
on the daemon and engine.

Do not overlap autotuning with weight copies on the same GPU: the contention
changes measured tactics. Download FlashInfer cubins while building the image,
not while tuning a serving replica.

## Initialized snapshots

`sonar snapshot create` captures an initialized process tree, not a model
checkpoint. In-place artifacts require the original files and generated
caches. For cross-machine restore, both create and restore must specify
`--portable`. This still requires compatible hardware, drivers, Sonar,
libraries, model files, and the same filesystem paths.

Portable snapshots carry generated-cache files and restore missing paths.
They reject conflicting contents rather than overwrite them. Per-file and
total attachment limits default to 1 GiB, controlled by
`SONAR_SNAPSHOT_ATTACHMENT_MAX_FILE_BYTES` and
`SONAR_SNAPSHOT_ATTACHMENT_MAX_TOTAL_BYTES`.

Portable control files and logs live outside the artifact. `--work-dir` is
a `snapshot create` option, not a restore option. Creation records the control
directory in the manifest; restore uses the recorded paths. Keep those paths
private and do not share them between concurrent instances. Build snapshots
before accepting traffic and protect them as process memory: they can contain
credentials even when manifest arguments are redacted.

## Runtime weight updates

HTTP control endpoints require `SONAR_SERVER_DEV_MODE=1` and a private
trusted network. Pause generation, complete start/update/finish, and resume
only after the update succeeds. Clearing or retaining caches is an explicit
training decision; failed updates must not return the replica to traffic.

`SONAR_RELOAD_MODE=auto` uses direct in-place reload with
`--weight-transfer-config` when supported, otherwise logs a layerwise
fallback. `direct` also enables direct disk reload and rejects incompatible
configurations; `layerwise` disables it. Direct reload must load every weight,
preserves tensor addresses, and reruns post-load processing at finish.
Preprocessed preload weights cannot use direct reload.

Weight offload, TorchAO, draft-head quantization, and Humming kernels reject
direct reload. Online quantization needs explicit `direct` and a supported
scheme: FP8 per-tensor/block/channel or MXFP8 linears/experts, MXFP4 experts,
or NVFP4-per-token experts. Both NVFP4 expert gate/up tensors must arrive
within the same update. Quantized output heads, requantization, activation
overrides, and non-128-aligned block-FP8 linear TP shards are unsupported.
NCCL load plans and `sharded_rdt` require direct reload without online
quantization; `sharded_rdt` also rejects EPLB.

For fixed membership, NCCL remains the simplest transport. Packed IPC/NCCL
updates can split large tensors into bounded, 16-byte-aligned chunks; only
the final chunk ends the update. M2N requires trainer initialization and a
first sync before serving, and a failed transfer requires a full resync.

`sparse_disk` publishes consecutive patch files in a shared directory and
retains a pinned checkpoint shard per inference worker. Initialize before
serving. It requires the default loader and a direct load plan without EPLB
or online quantization; draft weights are not updated. Use a fresh directory
and matching base checkpoint after trainer restart. After a failed update,
keep generation paused; TP servers require restart before retry.

The optional `connex` backend uses a registry and one-sided RDMA pulls from
the trainer or completed peers. Install `connex-ai[rs]` and its host UCX
dependencies. It suits elastic rollout pools; an older requested version
may resolve to the latest retained version. Follow the
[Connex deployment guide](https://github.com/HeterInfra/connex) for its
registry, membership, and recovery contracts.

Use the repository's weight-checker utility to compare per-rank SHA-256
digests after `finish_weight_update`, not while weights are partially loaded.

## Diagnose slow loading

Separate download time from weight loading time. A populated cache removes the
network transfer but does not remove disk reads or GPU copies.

Check local read bandwidth, network filesystem contention, safetensors shard
count, and free temporary space. Preserve the compilation cache because native
kernel compilation occurs after weights load.
