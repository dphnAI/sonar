---
title: Other APIs
description: Use Sonar endpoints outside the OpenAI-compatible API.
---

Sonar provides endpoint families for tasks that do not fit the OpenAI API.
Available routes depend on the model runner and server configuration.

## Pooling and scoring

Pooling models can provide embeddings, classifications, rewards, and token-level
representations. Use the task endpoint that matches the model runner.

The principal routes are:

| Route | Typical use |
| --- | --- |
| `/v1/embeddings` | OpenAI-compatible embeddings |
| `/v2/embed` | Native embedding requests |
| `/pooling` | Raw pooled model output |
| `/score` | Score one or more text pairs |
| `/rerank` and `/v2/rerank` | Rank documents against a query |
| `/generative_scoring` | Score candidates with a generation model |

Start a model with the runner and task required by that model. Check `/docs` on
a running server for the installed version's exact request schema.

Pooling APIs accept `cache_salt` and multimodal preprocessing options.
Non-empty online `media_io_kwargs` or `mm_processor_kwargs` require
`--trust-request-mm-kwargs`. Input lists are limited by
`SONAR_MAX_COMPLETION_PROMPTS` (1024 by default).
An `input_text` length error requires shortening or splitting the text even
when token truncation is enabled.

Reranking includes the original documents by default. Set
`return_documents: false` for indices and scores only.
Sentence Transformers cross-encoders now honor the saved `activation_fn`.
An `Identity` setting produces raw logits instead of sigmoid scores without
changing their ranking. To retain sigmoid scores, explicitly set
`--hf-overrides '{"sbert_ce_default_activation_function":"torch.nn.modules.activation.Sigmoid"}'`.

### Structured decisions

`/v1/decisions` and `/v1/systemone` use model-specific decision strategies.
Score levels retain request order and return a probability-weighted average
of their zero-based indices. Choice limits depend on the strategy.
`baselabs/mammoth-1` and `baselabs/elephant-1` accept up to 255 choices and
default to a 16384-token context. They use `TRITON_ATTN`, disable chunked
prefill, and reject media, speculation, KV connectors, context parallelism,
microbatching, and custom schedulers. Their prefix-cache path requires
FlashInfer GatedDeltaNet prefill on supported NVIDIA hardware.

### Rollout artifacts

The token API and offline API can return MoE routing rows for training.
Keep training deployments single-tenant. With an auxiliary output
`object_key_prefix`, rows go to a shared object store and final token-API
responses list `aux_objects` rather than inline rows. OpenAI routes and the
Rust frontend do not return these listings.

Use a fresh prefix on every deployment or restart. `cache_salt` becomes a
visible object-key scope, not a tenant secret. Use one scope per trajectory
or sample group, route it consistently, and retain its objects until every
sample settles. Never reuse a released scope. Responses can precede writes;
the trainer must wait within the write deadline and mask samples with missing
rows. A shared store needs atomic, first-write-wins, non-evicting objects and
capacity for every in-flight sample; use a separate Mooncake pool from KV.

This mode requires prefix caching and rejects prefix replay, PP, adaptive
verification, stop strings, and streaming input. Send one sample per request.
P/D and LMCache-family connectors are unsupported. DeepSeek-V4 requires
`--no-swa-bounded-replay`. After recomputation or concurrent replicas, the
first stored rows can differ from the latest computation; use the
[upstream artifact contract](https://docs.vllm.ai/en/latest/training/rollout_artifacts/aux_outputs/)
when implementing trainer splicing and release.

## Tokenization

Use `/tokenize` to convert text to token IDs. Use `/detokenize` for the reverse
operation. These endpoints use the tokenizer loaded by the server.

For tokenization without model weights or a GPU, use `sonar launch render <model>`.
The render server also provides `/tokenize` and `/detokenize`.

## Render and derender

The render API performs request preprocessing without model execution. The
derender API converts generated token IDs into a response. These endpoints help
separate CPU preprocessing from GPU inference.

OpenAI-compatible render routes include `/v1/chat/completions/render` and
`/v1/completions/render`. Sonar also provides
`/inference/v1/generate` for token-input and token-output workflows. These APIs
are useful when a gateway performs tokenization or when CPU preprocessing runs
separately from GPU workers.

Do not assume token IDs are portable between models. The tokenizer, added
tokens, chat template, and model revision must match.

Enable these scale-out routes on `sonar serve` with `--enable-scale-out`.
`SONAR_SERVER_DEV_MODE=1` also enables them unless `--disable-scale-out` is
passed. Dedicated render and `--tokens-only` modes always register their
required routes.

Send the render response's `parse_context` back to `/inference/v1/generate`
with `output_mode: "derender"` to parse reasoning and tool calls inline.
Streaming is supported, including multiple choices. Each choice carries a
chat `delta` instead of `text`. Inline derender uses the generate server's
`--response-role`; use a separate derender call for chat-history role or `echo`
behavior.

Separate chat derender calls must retain the original request, `prompt_tokens`,
and full `prompt_token_ids` when a reasoning or tool parser is configured.
Configure the same parsers, chat template, template kwargs, and response role
on render and derender servers. Forward every stream chunk, including finish
and usage-only chunks.

Parser replay runs off the event loop. `renderer_num_workers` defaults to
four for async serving and one for pooling models. Size the pool for parser
concurrency; long reasoning traces repeatedly transport and parse state.

`return_tokens_as_token_ids` on the original request overrides the derender
server's setting, including an explicit `false`. It changes logprob token
representation, not decoded response text.

On `/inference/v1/generate`, both frontends accept `X-Sonar-Priority` as an
override for body `priority`; both must fit signed 32-bit integers.
`bad_words` requires a tokenizer and returns HTTP 400 in tokenizer-free modes.

Inline derender returns the reasoning parser's summed
`usage.completion_tokens_details.reasoning_tokens`, including when reasoning
is hidden. In streams it appears in final usage, not continuous chunk usage.

### Multimodal Render Features

Multimodal render responses include a `features` object with per-modality
hashes, placeholder ranges, and serialized processor data. When the model
exposes placeholder-metadata or `keep_on_cpu` fields (for example
`image_grid_thw`), the response also includes `mm_metadata`. Each
`mm_metadata` entry is a base64-encoded `MultiModalKwargsItem` containing
only those fields, not encoder inputs such as `pixel_values`.

The arrays in `mm_hashes`, `mm_placeholders`, `kwargs_data`, and
`mm_metadata` use the same per-modality item order. Downstream workers
should split those fields:

- Encode requests keep `kwargs_data`.
- Prefill requests may omit `kwargs_data` and send `mm_metadata` only when
  `ec_transfer_params` is also set, so embeddings are loaded by the EC
  connector.
- Decode workers may instead receive `mm_metadata` with
  `kv_transfer_params` containing `do_remote_prefill: true`. The worker must
  be a multimodal KV consumer. Do not forward EC parameters or media tensors
  for that handoff. Missing encoder input fails if remote KV does not cover it.
- Legacy clients that ignore `mm_metadata` and keep sending `kwargs_data`
  continue to work.

The Python render request's `mm_payload` selects `tensors` (default),
`metadata`, or `none`. Metadata mode retains `mm_metadata` but omits processed
tensors, for EC/remote-prefill handoffs. If the model cannot supply metadata
for every modality, that mode returns HTTP 400. Use `tensors` instead.
`none` keeps hashes and placeholder ranges only, for routing. Do not send it
directly to `/inference/v1/generate`; forward the original media request.

With `return_token_ids`, generation also returns `mm_hashes`. Pass those
keys back unchanged for cached-media reuse. After eviction or with processor
caching disabled, resend the tensors. Rust still requires `kwargs_data` for
this workflow.

### Processed tensors in object storage

The Python frontend accepts per-item `features.kwargs_refs` for trusted
clients. Each reference supplies `uri`, `format: "safetensors-v1"`, `nbytes`,
and a SHA-256 `digest`. The object must contain the exact named tensors,
dtypes, and batch dimensions produced by the server's processor.
References parallel `mm_hashes`; an item cannot also contain `kwargs_data`.

Enable references with `--mm-tensor-refs-config` and an
`s3_allowed_uri_prefix` or `azure_allowed_uri_prefix`. S3 uses `s3://` URIs
and boto3; Azure uses `az://` and the `azure-storage-blob`/`azure-identity`
packages. Credentials and endpoints come only from the server environment.
Defaults limit each object and request to 1 GiB, reserve up to 8 GiB per API
server, and allow 32 concurrent download requests. Each request reserves
twice its declared bytes until completion. Size/digest/access failures return
HTTP 422. The server never deletes objects. See
[storage isolation](/deployment/security/#isolate-tenants).

### Render and generation example

The example below shows how a disaggregated encode / prefill coordinator can
split a multimodal render response. The render step returns both
`kwargs_data` (encoder tensors plus metadata) and `mm_metadata` (metadata
only). Encode keeps the full payload; prefill drops `kwargs_data` after the
EC connector has published embeddings.

```python
import httpx

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
RENDER = "http://localhost:8100"  # sonar launch render ...
ENCODE = "http://localhost:8200"  # encode worker
PREFILL = "http://localhost:8300"  # prefill worker

chat_request = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "<data-url>"}},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ],
}

with httpx.Client(timeout=120.0) as client:
    # 1. Render: preprocess into token IDs and multimodal features.
    render_response = client.post(
        f"{RENDER}/v1/chat/completions/render", json=chat_request
    ).json()

    features = render_response["features"]
    # features["kwargs_data"]["image"][0]  -> pixel_values + image_grid_thw
    # features["mm_metadata"]["image"][0]  -> image_grid_thw only

    # 2. Encode: send full kwargs_data so the encoder can run vision towers.
    encode_response = client.post(
        f"{ENCODE}/inference/v1/generate",
        json={
            "token_ids": render_response["token_ids"],
            "features": {
                "mm_hashes": features["mm_hashes"],
                "mm_placeholders": features["mm_placeholders"],
                "kwargs_data": features["kwargs_data"],
            },
            "sampling_params": {"max_tokens": 1},
        },
    ).json()
    ec_transfer_params = encode_response["ec_transfer_params"]

    # 3. Prefill: omit kwargs_data; load embeddings via EC connector.
    prefill_response = client.post(
        f"{PREFILL}/inference/v1/generate",
        json={
            "token_ids": render_response["token_ids"],
            "features": {
                "mm_hashes": features["mm_hashes"],
                "mm_placeholders": features["mm_placeholders"],
                "mm_metadata": features["mm_metadata"],
            },
            "ec_transfer_params": ec_transfer_params,
            "sampling_params": {"max_tokens": 64},
        },
    ).json()

print(prefill_response["choices"][0]["token_ids"])
```

Single-process clients can keep passing the full render response to
`/inference/v1/generate` unchanged; `mm_metadata` is optional when `kwargs_data` is present.

#### Payload shape

##### Render response

`/v1/chat/completions/render` returns both `kwargs_data` and `mm_metadata`.
The arrays share the same per-modality item order. Base64 blobs are truncated
below for readability.

```json
{
  "token_ids": [151644, 872],
  "features": {
    "mm_hashes": {"image": ["abc123..."]},
    "mm_placeholders": {"image": [{"offset": 0, "length": 256}]},
    "kwargs_data": {
      "image": ["<base64 MultiModalKwargsItem: pixel_values + image_grid_thw>"]
    },
    "mm_metadata": {
      "image": ["<base64 MultiModalKwargsItem: image_grid_thw only>"]
    }
  }
}
```

Forward `kwargs_data` to the encode worker. Keep `mm_metadata` for prefill.

##### Prefill request

Prefill omits `kwargs_data` and sends `mm_metadata` with
`ec_transfer_params` from the encode response:

```json
{
  "token_ids": [151644, 872],
  "features": {
    "mm_hashes": {"image": ["abc123..."]},
    "mm_placeholders": {"image": [{"offset": 0, "length": 256}]},
    "mm_metadata": {
      "image": ["<base64 MultiModalKwargsItem: image_grid_thw only>"]
    }
  },
  "ec_transfer_params": {
    "ec_items": [{"mm_hash": "abc123...", "peer_host": "10.0.0.1"}]
  },
  "sampling_params": {"max_tokens": 64}
}
```

## Anthropic Messages

Sonar provides `/v1/messages` and `/v1/messages/count_tokens` for
Anthropic-compatible clients. Confirm that the selected model has a suitable
chat template. Parser support for reasoning and tool calls remains
model-specific.

`max_tokens: 0` is rejected with HTTP 400. Use `max_tokens: 1` to warm a prompt
cache. See [thinking controls](/features/reasoning-and-tools/#anthropic-thinking-controls)
for the supported `thinking.type` behavior.

## Transcription

Audio transcription models expose `/v1/audio/transcriptions`. Use multipart
form data as required by the OpenAI-compatible transcription schema. Check the
[model matrix](/reference/models/) before you select a model.

The supported response formats are `json`, `text`, `verbose_json`, and, for
models with diarization support, `diarized_json`. The diarized format returns
speaker-attributed segments for supported models, including
`OpenMOSS-Team/MOSS-Transcribe-Diarize`, `microsoft/VibeVoice-ASR-HF`, and
`hf-audio/MOSS-Transcribe-Diarize-HF` with `--model-impl transformers`:

```json
{
  "task": "transcribe",
  "duration": 6.1,
  "text": "Hello. Hi, how are you?",
  "segments": [
    {
      "type": "transcript.text.segment",
      "id": "seg_0",
      "start": 0.0,
      "end": 2.8,
      "text": "Hello.",
      "speaker": "S01"
    }
  ],
  "usage": {"type": "duration", "seconds": 7}
}
```

With `stream=true`, diarized transcription emits one `transcript.text.delta`
and one `transcript.text.segment` per finalized segment, linked by
`segment_id`/`id`. These are segment-level, not token-level, deltas.
Their concatenation matches the final `transcript.text.done`, which includes
token usage. The Transformers backend emits segments after generation
finishes. A malformed transcript can terminate the stream with an error after
earlier valid segments.

Long-form single-pass models need `--max-model-len` large enough for both audio
and transcript. Above 600 seconds, raise `SONAR_MAX_AUDIO_DECODE_DURATION_S`;
long recordings may also need a larger `SONAR_MAX_AUDIO_DECODE_BYTES`.
Uncompressed uploads can reach the 25 MB request limit first.
`--limit-mm-per-prompt '{"audio": {"length": SAMPLES}}'` changes profiling size,
not the API's accepted duration.

Transcription through the Transformers backend requires Transformers 5.23+.
For `nvidia/canary-1b-v2`, pass `language` because the model cannot detect it.

## Kobold API

Use `--launch-kobold-api` to enable the Kobold-compatible routes. Check the
generated [server arguments](/reference/server-arguments/) for related options.
When `--api-key` is configured, Kobold `/api` requests must include
`Authorization: Bearer <key>`, just like OpenAI-compatible requests.

## Health and metrics

- `/health` reports server health.
- `/metrics` exports Prometheus metrics.
- `/docs` shows the interactive OpenAPI documentation.
- `/openapi.json` returns the machine-readable schema.

Do not expose administrative and diagnostic endpoints to an untrusted network.

## Discover routes on your server

The available routes depend on the selected model and server mode. Inspect the
schema instead of relying on a route from another deployment:

```bash
curl -fsS http://127.0.0.1:2242/openapi.json > openapi.json
```

Use the schema from the same Sonar commit that runs in production. This avoids
client drift when an endpoint gains a field or changes validation.
