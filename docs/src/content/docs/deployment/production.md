---
title: Production deployment
description: Operate a Sonar server behind a proxy or load balancer.
---

Run one Sonar process per model replica. Put a reverse proxy or load balancer in
front of the replicas. The frontend should handle public TLS, request limits,
and traffic removal during shutdown.

## Choose a serving topology

Start with a complete model replica. Add a more complex topology only when
measurements show a specific limit.

| Topology | Use it when | Main cost |
| --- | --- | --- |
| One replica | The model fits and meets the target load | One failure removes all capacity |
| Replicated serving | One replica meets latency targets but needs more throughput | Each replica stores the model |
| Multi-node TP or PP | One replica cannot fit on one node | Cross-node communication |
| Prefill/decode disaggregation | Prefill traffic disrupts decode latency | KV transfer and routing |
| External KV cache | Prefixes must survive local cache eviction or serve several replicas | Storage and transfer latency |

See [Choose parallelism](/deployment/parallelism/) before you split one replica
across GPUs. See [Distributed deployment](/deployment/distributed/) for
multi-node launch commands.

Use the [Rust frontend](/deployment/rust-frontend/) when you want to evaluate
the experimental Rust HTTP serving layer. Check its route and option
compatibility before production use.

## Start a private server

```bash
export SONAR_API_KEY="$(openssl rand -hex 32)"

sonar serve Qwen/Qwen3-8B \
  --host 127.0.0.1 \
  --port 2242 \
  --served-model-name qwen3 \
  --api-key "$SONAR_API_KEY" \
  --max-model-len 32768
```

Bind to `127.0.0.1` when a proxy runs on the same host. Bind to a private
network address when a separate load balancer must reach the process.

## Replicate a model

Run one complete Sonar server for each replica. Give every replica a different
port or host address. Put a load balancer in front of their OpenAI-compatible
endpoints.

Use least-request or queue-aware routing when request lengths vary. Round-robin
routing can send several long prompts to one replica while another replica is
idle.

Prefix cache entries belong to the replica that processed the prefix. Routing
similar prefixes to the same replica can improve the hit rate. This affinity
can also produce an uneven load. Measure both effects.

## Disaggregate prefill and decode

Prefill processes all input tokens. It usually needs high compute throughput.
Decode produces new tokens one step at a time and is sensitive to scheduling
delay.

Prefill/decode disaggregation runs these phases on separate Sonar instances:

```text
client
  |
  v
P/D router ---> prefill instance
  |                 |
  |            KV cache transfer
  |                 |
  +----------> decode instance ---> response
```

The router sends the prompt to a prefill instance. The prefill instance
produces the prompt KV cache and transfers it to a decode instance. The decode
instance continues generation from that cache.

Use this topology when long prompts cause unacceptable inter-token latency for
active decode requests. It also permits separate scaling and tuning of prefill
and decode capacity. KV transfer adds work, so disaggregation does not
automatically increase total throughput.

### Use the NIXL connector

Sonar includes `NixlConnector` for asynchronous KV cache transfer. Install NIXL
and its required transport for the target network. Configure one unique side
channel address for each engine.

`NixlPullConnector` is the canonical pull name. `NixlConnector` remains an
alias with the same defaults and checks.

From a Sonar source checkout, activate the serving environment and install the
connector dependencies:

```bash
bash tools/install_kv_connectors.sh
```

The script keeps the installed PyTorch and CUDA packages. It selects the NIXL
and Mooncake distributions for that CUDA version. CUDA 13 needs
`mooncake-transfer-engine-cuda13`, not the CUDA 12 distribution.

If you use the optional KVCR offload tier, install its pinned dependencies:

```bash
bash tools/install_kv_offload.sh
```

Start a prefill instance:

```bash
CUDA_VISIBLE_DEVICES=0 \
SONAR_NIXL_SIDE_CHANNEL_HOST=10.0.0.10 \
SONAR_NIXL_SIDE_CHANNEL_PORT=14590 \
sonar serve MODEL \
  --host 0.0.0.0 \
  --port 8100 \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_producer",
    "engine_id": "prefill-0",
    "kv_load_failure_policy": "fail"
  }'
```

Start a decode instance:

```bash
CUDA_VISIBLE_DEVICES=1 \
SONAR_NIXL_SIDE_CHANNEL_HOST=10.0.0.11 \
SONAR_NIXL_SIDE_CHANNEL_PORT=14591 \
sonar serve MODEL \
  --host 0.0.0.0 \
  --port 8200 \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_consumer",
    "engine_id": "decode-0",
    "kv_load_failure_policy": "fail"
  }'
```

The model, tokenizer, revision, KV cache data type, block size, and parallel
layout must be compatible between the two instances. Use `kv_producer` for
prefill and `kv_consumer` for decode. The older `kv_both` role is deprecated
for `NixlConnector`.

The example uses one GPU per instance. Each side can use tensor, pipeline, or
data parallelism when the connector supports that layout.

NIXL pull supports a smaller prefill block size than decode for supported
non-hybrid models. NIXL push requires identical block sizes.

The extensible KV cache needs an IMEX channel for same-host NIXL transfers
over NVLink. Without one, Sonar disables extensible caching for this path to
avoid TCP fallback. Make a channel available to every worker and inspect
`UCX_PROTO_INFO=y` output for `cuda_ipc`. Cross-host RDMA does not need a
channel; explicitly enable extensible caching for that topology if needed.

Pipeline parallelism is supported only on prefill producers with
`bidirectional_kv_xfer: false`; decode must use PP1. Pull PP rejects recurrent
SSM/Mamba layers, DCP, mixed host/device caches, and block-outermost packed
layouts on either endpoint. Each layer must belong to the same cache group
on both sides. Push PP supports recurrent hybrids when every stage contains
an attention layer, requires matching DCP sizes and block sizes, and supports
packed PP only for MLA.

Pull DCP requires MLA. Explicit `--cp-kv-cache-interleave-size` values must
divide the cache block size and not exceed it.

For same-host XPU transfers through `ze_ipc`, give P and D the same
`ZE_AFFINITY_MASK` and select cards with `--device-ids`. Containers need
`SYS_PTRACE`; separate containers also need a shared host PID namespace and
access to all participating GPUs. If those permissions are unsuitable, use
`UCX_TLS=^ze_ipc` for host-staged transfers.

### Put a P/D router in front

Clients must send requests to a P/D-aware router. A normal HTTP load balancer
does not coordinate the prefill request, KV metadata, and decode request.

Use a router that selects healthy workers and forwards cancellations to both
stages. Preserve streaming responses during handoff.

For text-only chat handoff, `kv_transfer_params.prompt_token_ids` must be a
nonempty list of nonnegative integers. Non-text messages, `echo`, or
`return_prompt_text` make the decoder render `messages` instead, so preserve the
original messages as well as the transfer metadata.

For MoRIIO WRITE transfers, pipeline parallelism is supported on a single-node
prefill producer with layer-outermost KV layout. Decode-side PP, READ mode,
`kv_both`, and multi-node prefill are rejected. Reserve nonoverlapping worker
port ranges from both `notify_port` and `handshake_port`.
GLM-5.2 PP4 requires indexer-aligned boundaries such as
`SONAR_PP_LAYER_PARTITION=22,20,20,16`.

MoRIIO WRITE can transfer MLA from P without DCP to D with DCP, including
supported recurrent hybrids. Use a matching supported release on both peers.
The interleave must divide the cache block size; with ROCm MLA speculation it
stays at one. Other unequal DCP/interleave configurations fail the handshake.
For split AITER kernel blocks, scheduler pages must remain contiguous and
nonoverlapping. Shuffled separate K/V planes require identical TP, block size,
dtype, and shuffle settings, without split kernel blocks.

For NIXL or Mooncake with prefix-cached recurrent models, set
`mamba_checkpoint_backoff: true` on both peers when later turns route directly
to D. D then recomputes the tail after the last checkpoint, up to one stride,
and retains a reusable prompt state. The default `false` avoids that prefill
work but leaves no prompt checkpoint on D.

### Choose a KV load failure policy

`kv_load_failure_policy` defaults to `fail`. A failed transfer then fails the
request. This protects decode latency because the decode instance does not run
an unexpected prefill.

The `recompute` policy lets the decode instance recompute missing KV blocks.
It can improve request availability, but the extra prefill can delay other
decode requests. Measure tail latency before you use it.

NIXL declines reads whose producer lease may have expired, including expiry
observed after transfer completion. Preserve `remote_blocks_expiry_time` and
`remote_lease_extension` through the router. Queueing outside D does not renew
the lease. Increase `kv_lease_duration`, reduce router waits, or choose
`recompute`. Old peers or dropped deadline metadata do not gain this check.
Monitor `sonar:nixl_num_declined_expired_reads` on D and expired leases on P.
Keep host clocks disciplined and do not replay transfer metadata.

### Scale P and D separately

Scale prefill capacity from queued input tokens, prefill latency, and time to
first token. Scale decode capacity from running sequences, inter-token latency,
and queued decode work.

Use production prompt and output distributions to determine the P-to-D ratio.
A ratio from a short-prompt benchmark will not fit a long-context workload.
The router must stop assigning requests before it removes an engine.

### Monitor KV transfers

Collect metrics from both sides and from the router. NIXL exports transfer
duration, post duration, transferred bytes, descriptor count, failed
transfers, failed notifications, and expired requests.

Alert on transfer failures and expired requests. Compare transfer time with
prefill time and time to first token. A fast prefill stage cannot meet its
latency target when the KV path is congested.

For background and current upstream connector behavior, see the
[vLLM disaggregated-prefill guide](https://docs.vllm.ai/en/stable/features/disagg_prefill/)
and the
[NIXL connector guide](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/).
Sonar's local code and examples define the supported configuration for your
installed Sonar commit.

## Reuse an external KV cache

Install the optional dependencies with `tools/install_kv_connectors.sh` from
the source checkout.

### LMCache

For CPU offloading within each engine:

```bash
PYTHONHASHSEED=0 \
LMCACHE_CHUNK_SIZE=256 \
LMCACHE_LOCAL_CPU=True \
LMCACHE_MAX_LOCAL_CPU_SIZE=5 \
sonar serve Qwen/Qwen3-0.6B \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
```

For a separate cache process, start the server and select `LMCacheMPConnector`:

```bash
lmcache server --l1-size-gb 5 --l1-init-size-gb 5 --eviction-policy LRU
```

Set `lmcache.mp.host` and `lmcache.mp.port` in `kv_connector_extra_config`
when the server is not at `tcp://localhost:5555`.

Use the same LMCache version for the engine and cache server.

### Mooncake

Select `MooncakeConnector` for prefill/decode transfers or
`MooncakeStoreConnector` for a shared Mooncake Store. The Store connector reads
its configuration from `MOONCAKE_CONFIG_PATH`. Start a Mooncake master before
the engine.

For TCP-only transfers, set `MC_FORCE_TCP=1` in addition to
`"mooncake_protocol": "tcp"` in the transfer connector's extra configuration,
or `"protocol": "tcp"` in the Store configuration.

Use `device_name_per_gpu` in the Store JSON to select an RDMA NIC per physical
GPU. When combining transfers and Store in `MultiConnector`, list
`MooncakeConnector` first and set `reuse_pd_transfer_engine: true` in the
Store connector's extra configuration to share its transport. The transfer
connector then owns transport settings. Leave `MOONCAKE_GLOBAL_SEGMENT_SIZE`
unset so only the Store configuration allocates the CPU segment.

Store prefix lookups default to a one-second timeout. Failures become misses;
three consecutive Store failures suspend lookups for 30 seconds. Use
`lookup_async: true` with a positive `lookup_prefetch_limit` to begin lookups
while requests queue.

Set `cache_prefix` to a deployment-specific value when sharing a Store.
`"auto"` derives it from model/cache configuration and `SONAR_IMAGE_TAG` or
`SONAR_BUILD_COMMIT`. Supply an immutable build identity for custom images.
Weight files and environment settings are not hashed, so change a custom
prefix when changing weights under the same model path.

Give each local engine a distinct `lookup_rpc_port` in `kv_connector_extra_config`.

To share Store entries across pipeline sizes, configure the same
`store_pp_size` on every engine, as an integer partition count or a list of
layer counts. Every engine's stage boundaries must align with those ranges.
More ranges add Store operations per block. Hybrid models support this
without Store TP sharing; combining TP and PP sharing requires one uniform
attention cache group. HiSparse and incompatible TP-sharing layouts ignore
the option with a warning. Falcon-H1 cannot store multiple objects per block.

Per-request `kv_transfer_params.max_offload_tokens: 0` disables writes,
including finish-time checkpoints, but leaves reads enabled. A positive
integer caps writes at that token offset; omit it for no cap.

Mooncake transfer pulls fail on a disconnected producer or after ten seconds
of unanswered heartbeats rather than waiting the full prefill timeout.
The configured KV load failure policy applies.

#### FlashStates checkpoints in Mooncake

`frontier_write_through: true` stores a finished hybrid request's exact computed
prefix, including a partial attention page, recurrent state and any required
indexer ring. Enable `--mamba-frontier-checkpoint` and use `kv_both` with
`kv_load_failure_policy: "recompute"`. Keep `load_async` and `lookup_async` enabled
(the defaults), and leave `save_decode_cache` disabled.
The model's FlashStates and context-parallel admission requirements still apply.
`unit_policy_url` and `external_launcher` with data parallelism are not supported
for host frontier checkpoints.

On minimal Debian/Ubuntu images, install `libibverbs1`, `librdmacm1` and
`ibverbs-providers` before loading the Mooncake wheel, including for TCP.
Start the native master installed by `tools/install_kv_connectors.sh`:

```bash
mooncake_master --rpc_port=50051 --metrics_port=50052 \
  --enable_http_metadata_server=true --http_metadata_server_port=50053
```

For a local TCP setup, save this Store configuration as `mooncake.json`.
Each worker contributes the configured host segment.

```json
{
  "master_server_address": "127.0.0.1:50051",
  "metadata_server": "http://127.0.0.1:50053/metadata",
  "protocol": "tcp",
  "device_name": "",
  "mode": "embedded",
  "global_segment_size": "8GB",
  "local_buffer_size": "64MB"
}
```

Launch a supported hybrid model with:

```bash
MC_FORCE_TCP=1 MOONCAKE_CONFIG_PATH="$PWD/mooncake.json" \
sonar serve "$MODEL" --enable-prefix-caching --mamba-cache-mode align \
  --mamba-frontier-checkpoint \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"frontier_write_through":true,"cache_prefix":"weights-and-build-version"}}'
```

Use an immutable weights/build identifier for `cache_prefix`. Frontiers require
matching parallel geometry and rank-local cache layouts. Engines must use the
same prefix-hash algorithm. xxHash also needs a shared `PYTHONHASHSEED`.
Missing or failed checkpoint loads recompute the request.

Each host checkpoint contains its full attention prefix, so size the Store for
the retained prefixes rather than just the recurrent states.

To reset GPU prefix caches while retaining host checkpoints, let pending saves
drain, then call `LLM.reset_prefix_cache(reset_connector=False)` or
`POST /reset_prefix_cache?reset_external=false`. An external reset clears
Mooncake too.

### CPU offload huge pages

`SimpleCPUOffloadConnector` accepts `cpu_hugepage_block_size: "2MB"` or `"1GB"`
in `kv_connector_extra_config` on Linux 5.14+. Reserve enough HugeTLB pages
for every rank and set matching container limits. Insufficient pages fail
startup rather than falling back to ordinary pages. Without the setting,
ordinary pages remain the default.

### Direct filesystem offload

`OffloadingConnector` can use `FSOffloadingSpec` for direct GPU/file transfers:

```bash
sonar serve MODEL \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"FSOffloadingSpec","fs_backend":"gds","root_dir":"/mnt/nvme/kv_cache","block_size":64}}'
```

This requires NVIDIA GPUDirect Storage, `libcufile`, and a compatible
filesystem. Files are indexed by block hash and can be reused across
compatible runs. `access_mode` selects `read`, `write`, or `readwrite`
(default), for this spec and other offload specs or secondary tiers.
`fs_index_size` bounds remembered keys, not stored files.

Only `TieringOffloadingSpec` supports `canonical_layout`. For portable
filesystem storage, use its `fs` secondary tier. If an older direct-filesystem
configuration wrote canonical-layout files, use a fresh directory rather
than reusing those incorrectly named entries.

Single-tier CPU offload supports `async_init: true` on CUDA/XPU to pin memory
in the background. Serving starts without offload until all workers are ready.
CPU caches are excluded from Linux core dumps except the plain pinned-tensor
single-tier path on other platforms.

### Sparse-attention host pools

`HiSparseConnector` uses `host_pool_gib` as logical capacity per DP replica.
MLA multiprocessing TP workers share one physical pool per node where
supported. QSA uses private per-rank K/V pools, so replicated heads and padding
increase physical memory beyond the logical budget.

Qwen4Exp QSA can offload its main K/V through HiSparse while retaining indexer
keys and recurrent state on GPU. QSA DCP and QSA P/D with HiSparse are
unsupported. On ROCm, sparse MLA HiSparse requires gfx950, BF16 computation,
the 512+64 head layout, and `auto`, `bfloat16`, or `fp8` KV, without sinks.
ROCm uses a private host pool per TP rank.

For supported MLA P/D, NIXL imports main KV into the host tier and promotes
pages according to device capacity. Mooncake's experimental decoder setup
uses `MultiConnector` with `HiSparseConnector` before `MooncakeConnector`;
set the former to `kv_both` and the latter to `kv_consumer`.

### Encoder cache transfer

`ECCPUConnector` uses `ec_enable_p2p: true` to enable peer transfers.
`ec_transport` selects `nixl` (default) or `moriio` on both peers. MoRI-IO
requires `amd-mori` and RDMA devices, not NIXL. Set reachable
`SONAR_EC_SIDE_CHANNEL_HOST` addresses. Local CPU offload needs neither
transport. Set `ec_cpu_bytes` in `ec_connector_extra_config` to size the
CPU pool. `consumer_ack_timeout_s` defaults to 30 seconds; size it for
producer step latency.

`ECMooncakeConnector` encodes locally when no `ec_transfer_params` is supplied
instead of waiting for a push.
Enable cache events separately with
`--ec-events-config '{"enable_ec_cache_events":true,"publisher":"zmq","topic":"ec-events"}'`.
The default endpoint is `tcp://*:6558`, offset by DP rank. Events describe
GPU and connector CPU entries by multimodal hash. Restrict the publisher to
trusted subscribers.

### Shared UMBP on ROCm

Start MORI's `umbp_standalone_server` separately with `UMBP_STANDALONE_ADDRESS`
and `UMBP_DRAM_CAPACITY`. Select `UMBPStoreConnector` with extra configuration
`{"mode":"standalone","endpoint":"/run/umbp/node.grpc.sock"}`.
The server must see every GPU used by its clients and share their host IPC
namespace. Restricting its visible GPUs can crash the shared pool.

The pool survives engine restarts. If the server restarts, restart attached
engines to restore GPU registrations. `reset_external=true` on a prefix-cache
reset clears the pool for every attached engine. Use a distinct `key_namespace`
for each weight version, and select `kv_load_failure_policy: "recompute"` if
requests should recompute failed loads.

Embedded UMBP defaults to high/low eviction watermarks `0.99`/`0.97`.
Set `UMBP_DRAM_HIGH_WM=0.99` and `UMBP_DRAM_LOW_WM=0.97` on the standalone
server to match. Setting only one embedded watermark leaves MORI's default
for the other.

On DeepSeek-V4 ROCm, `rebuild_sliding_window: true` stores compressed KV and
recomputes the last window after a hit, including GPU-local hits. Rebuilt
window state is approximate; the default restores all groups. This option
supports DSpark but requires output-quality validation.
MiniMax M3 monokernels need the hybrid cache manager enabled; M3.1-Flash
whole-layer decode needs it disabled. Both require prefix caching,
asynchronous loading, and canonical-KV-restoring connectors.

## Configure the proxy

Permit streaming responses and disable response buffering. Set the upstream
read timeout above the longest permitted request duration. Limit request body
size when clients can submit images, audio, or large prompts.

Do not retry a request after response bytes reach the client. A retry can run
the same generation twice. Retries are safe only before the proxy receives
response headers.

## Health and readiness

Use `/health` for process health. Data-parallel supervisor deployments also
provide `/ready` and `/readyz`.

Keep a new replica out of service until model loading and graph capture finish.
Send a small warm-up request before you add it to the load balancer.

The Python frontend's `/health_generate?timeout_s=20` checks generation
readiness and returns HTTP 503 for dead, sleeping, timed-out, or failed
engines. Busy engines need no extra GPU work. Idle engines run a dummy
forward, except DP MoE ranks, which only check responsiveness to avoid an
uncoordinated collective.

Use this endpoint for readiness, not liveness. Set an orchestrator's HTTP
timeout above `timeout_s` (20 seconds by default). A sleeping or temporarily
slow engine should leave rotation rather than be restarted. Neither health
route requires `--api-key`. For Rust, use its
[gRPC readiness service](/deployment/rust-frontend/#grpc-health-probes).

## Shut down without dropping requests

1. Remove the replica from load-balancer discovery.
2. Wait for active requests to finish.
3. Stop the Sonar process.
4. Start the replacement and wait for health checks.
5. Warm the replacement before you restore traffic.

Set the orchestrator termination grace period above the maximum request time.

## Protect state and caches

Mount the model cache and compilation cache on persistent storage. Give each
replica writable cache space or use a cache that supports concurrent writers.

Keep secrets outside command history. Inject API keys through a secret manager
or environment file with restricted permissions.

Sleep and cache-memory release reset external connector caches by default.
Use `reset_connector=False` only when weights remain unchanged, or isolate
requests with a `cache_salt` per weight version. Block hashes do not include
weight contents.

Level-2 sleep discards model parameters and KV contents while retaining other
model-loading state. After wake, reload every non-preserved parameter, including
unchanged ones. Preserve draft weights with `sleep_preserve_parameter_names`
when the update only reloads the target. A level-2 wake is not ready to serve
until the weight update completes.

Wait for `pause_generation()` to finish before resuming. This also applies to
data-parallel MoE deployments, which can reject an early resume.

Clearing a connector cache does not release its host allocation. To return a
Mooncake pool's memory during sleep, use `standalone-store`, stop the external
`mooncake_client` after sleeping, and restart it at the same address before
resuming. Cached KV is lost; per-rank `local_buffer_size` remains allocated.
`pause_generation(mode="keep", clear_cache=True)` clears KV and encoder
outputs and preempts running requests for recomputation, but retains
multimodal processor inputs.

## Capacity and overload

Set client deadlines. Apply an admission limit at the proxy when the request
queue causes unacceptable tail latency. Watch running requests, waiting
requests, KV cache pressure, and preemptions.

Scale replicas from sustained queue depth and latency. GPU utilization alone
does not show whether prompt processing or decode latency is the limit.

## Benchmark the complete topology

Send benchmark traffic through the public routing path:

```bash
sonar bench serve \
  --backend openai \
  --base-url http://router.internal:9000 \
  --model MODEL \
  --dataset-name random \
  --input-len 2048 \
  --output-len 256 \
  --request-rate 8 \
  --num-prompts 1000 \
  --save-result
```

Compare a complete replica with the disaggregated topology. Keep the model,
prompt distribution, output distribution, and offered load fixed. Report time
to first token, inter-token latency, end-to-end latency, and completed
throughput.

## Verify a release

Test these operations before production traffic:

- Authenticated chat request
- Streaming cancellation
- Request at the maximum permitted context
- Health check during model load and shutdown
- Metrics collection
- One failed replica behind the load balancer
- Failed prefill, decode, router, and KV transfer for a P/D deployment

See [Security](/deployment/security/) and
[Observability](/features/observability/) for the related controls.
