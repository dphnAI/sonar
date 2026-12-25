---
title: Observability
description: Monitor Sonar with health checks, metrics, logs, and traces.
---

Monitor client latency and engine state together. A client timeout can come from
queueing, prefill, decode, media loading, or a proxy.

## Health checks

Use `/health` for server health:

```bash
curl --fail http://localhost:2242/health
```

Data-parallel supervisor deployments also provide `/ready` and `/readyz`. Give
startup probes enough time for model loading, compilation, and graph capture.

The Python `/health_generate` endpoint checks readiness with engine
responsiveness and, when idle, a dummy forward. Use it for readiness rather
than liveness; a sleeping engine should not be restarted by that probe.
See [probe timeouts](/deployment/production/#health-and-readiness).

## Prometheus metrics

```bash
curl http://localhost:2242/metrics
```

Track these metric groups:

- Running and waiting requests
- Time to first token
- Inter-token latency
- End-to-end request latency
- Prompt and generation throughput
- KV cache occupancy and preemption
- Prefix-cache hits
- Speculative draft and acceptance counters

Alert on sustained queue growth and tail latency. A short GPU utilization spike
does not require an alert.

CPU offload publishes `sonar:kv_offload_cpu_cache_usage_perc` for chunks
pinned by in-flight transfers, with `_write_usage_perc` and `_read_usage_perc`
variants. These can fall to zero while the cache remains full.
`sonar:kv_offload_cpu_cache_resident_perc` measures occupied chunk slots;
`sonar:kv_offload_cpu_cache_retained_perc` measures the subset kept by leases.
All divide by `cpu_num_chunks` in `sonar:kv_offload_config_info`, not RSS.
Clearing entries need not release the allocated pool.

CPU chunk eviction metrics distinguish `ever_used`, residency lifetime,
idle time before eviction, and time to first demand. A demand is a scheduled
load, peer fetch, or KVCR pin, even if it later fails. Partial stores and
cache resets do not count as capacity evictions.

The tiered offload `sonar:kv_offload_tiering_lookup_sync_delay_seconds`
metric is deprecated. Divide the rates of
`sonar:kv_offload_tiering_lookup_sync_time_seconds` by
`sonar:kv_offload_tiering_lookup_keys_queried`, grouped by tier, for mean
blocking lookup time per key.

## Request correlation

Use `--enable-request-id-headers` to return `X-Request-Id`. Clients can send
their own value for correlation across a proxy and application.

Do not put user content in a request ID.

## Logs

Set `SONAR_LOGGING_LEVEL=DEBUG` for a bounded diagnostic run. Debug output
can be large and can contain workload details.

Request logging must follow the service privacy policy. Restrict access and
define retention before you enable prompt logging.

### Request completion timings

Python and Rust use the same definitions for request completion logs:

| Field | Definition |
| --- | --- |
| E2E time | Time from the frontend's recorded request arrival to completion. |
| TTFT | Time from the frontend's recorded request arrival to its first received engine token. |
| Prefill tokens/s | Prompt tokens divided by the engine interval from first scheduling to first output. This interval includes prefill preemptions. |
| Decode tokens/s | Generated tokens divided by the engine interval from first output to last output. |

Prefill throughput includes cached prompt tokens. It is an effective prompt
rate, not a measure of GPU compute throughput. Check the cache-hit count when
you compare requests.

Server-side TTFT is not client-side TTFT. Network latency and output buffering
can increase the time before a client receives its first text.

### Per-request API metrics

Enable `--enable-per-request-metrics` for the response `metrics` object.
Its TTFT starts at scheduling, unlike the arrival-based completion log.
`time_to_first_content_token_ms` measures the first engine output batch
that produces nonempty content, excluding reasoning and tool calls. It is
streaming-only and can exceed TTFT; non-streaming returns null.
No content means no observed first-content time. It does not measure the
final answer across multiple tool turns.

Chat/completion streams return metrics with final usage when requested.
Responses streams attach them to the final response in
`response.completed` or `response.incomplete`, not intermediate events.

## OpenTelemetry traces

Set `--otlp-traces-endpoint` to an OTLP collector. Keep the collector on a
reliable private network and test trace export under load.

Trace sampling reduces export overhead. Preserve full traces for errors and a
small sample of successful requests.

## Dashboard layout

Put request rate, errors, and latency in the first row. Add queue depth and
engine throughput below them. Put GPU memory, KV cache, prefix cache, and
speculative metrics in diagnostic rows.

Record deployment annotations for Sonar, model, and configuration changes. This
lets an operator match a performance change to a release.
