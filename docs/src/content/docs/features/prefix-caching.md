---
title: Prefix caching
description: Reuse KV cache blocks for repeated prompt prefixes.
---

Prefix caching is enabled by default. It avoids repeated prefill work when
requests begin with the same token sequence.

Common reusable prefixes include system prompts, tool definitions, shared
documents, and fixed few-shot examples.

## Get a cache hit

The cache key contains token IDs and request properties that affect model
execution. Two text strings must tokenize to the same prefix. Changing content
near the start prevents reuse of every block after that change.

Put stable content first. Put user-specific or time-varying content near the end
of the prompt.

## Measure the benefit

Send one request to populate the cache. Repeat the shared prefix with a different
suffix. Compare time to first token and prefix-cache metrics.

Prefix caching reduces prefill work. It does not make generated decode tokens
faster.

Use [`sonar bench`](/deployment/benchmarking/) with a prefix-repetition
dataset for a controlled comparison.

Divide the increase in `sonar:prefix_cache_hits` by the increase in
`sonar:prefix_cache_queries` for a token-based hit rate. Enable
`--enable-prompt-tokens-details` to return
`usage.prompt_tokens_details.cached_tokens` on Chat Completions and Completions.
Streaming also needs `stream_options: {"include_usage": true}`.
Responses reports `usage.input_tokens_details.cached_tokens`.

## Disable prefix caching

```bash
sonar serve MODEL --no-enable-prefix-caching
```

Disable it when you need a clean benchmark baseline or when a platform feature
requires it.

## Select a hash

The default hash is SHA-256. Reproducible CBOR variants are available for cache
systems that need canonical cross-language serialization. xxHash variants need
the optional `xxhash` package.

Use a cryptographic hash for an untrusted multi-tenant service unless you have
evaluated collision risk.

## Mamba ReplaySSM

For supported Mamba2 models, `--use-replayssm` reduces full-state writes during
decode. It is off by default and supports prefix caching with MTP speculation.
Set `--mamba-backend flashinfer --replayssm-buffer-len 16` for FlashInfer.

With prefix caching, FlashInfer's replay rings require BF16 model inputs.
The state dtype is independent. Its replay buffer is capped at 16 tokens and
must hold at least `1 + num_speculative_tokens`. Pipeline parallelism,
microbatching, and KV connectors are unsupported.

The Triton Mamba backend supports ReplaySSM speculation without the 16-token
cap, but does not support stochastic rounding. It has the same minimum buffer
size and parallelism restrictions.

Prefix reuse still needs a shared prefix with a saved Mamba checkpoint.

Gated DeltaNet models such as Qwen3.5 and Qwen4Exp also support ReplaySSM with
`--mamba-backend triton --use-replayssm`, with or without prefix caching.
This path does not support speculation, stochastic rounding, or replay
buffers above 32 tokens. Replay rings consume extra cache space, so compare
both latency and capacity at the expected concurrency.

## Hybrid checkpoint matching

`--prefix-match-unit` enables finer matches inside Mamba blocks when it is
smaller than the block size. It must divide every cacheable group's block
size, match groups requiring block-aligned lookup, and respect state
compression ratios. Invalid explicit values fail at startup.

Under sparse retention, the final decode checkpoint lies on the common
block grid. With DCP, a follow-up can recompute up to one common block.
Superseded Mamba checkpoints are deprioritized automatically. The previous
turn remains in normal LRU, as do shared-prefix junctions and fork points.
Older states keep their hashes until reused but are evicted before ordinary
cached blocks and after uncached blocks.

## Avoid ineffective layouts

Short shared prefixes save little work. Templates that insert a user ID, date,
or request identifier near the start produce poor reuse.

Large cached prefixes still occupy KV cache blocks. Watch cache pressure when
many unrelated prefixes compete for capacity.
