---
title: OpenAI-compatible API
description: Serve models through OpenAI-compatible HTTP endpoints.
---

Start the server with a model repository or a local model path.

```bash
sonar serve Qwen/Qwen3-0.6B \
  --served-model-name qwen3 \
  --api-key "$SONAR_API_KEY"
```

Set the client base URL to `http://HOST:2242/v1`.

The value passed to `--served-model-name` is the model name that clients send.
If you omit it, clients must use the model path or repository name that started
the server.

Completions, Chat Completions, and Responses return HTTP 404 with
`NotFoundError` for unknown models. Error messages truncate the requested name
after 256 characters; lookup still uses the full name.

`--api-key` authenticates routes under `/v1`, `/v2`, `/inference`, `/cohere`,
and the Kobold `/api` prefix.
Protect other routes separately at the network or proxy boundary.

## Check the service

```bash
curl --fail http://127.0.0.1:2242/health
curl http://127.0.0.1:2242/v1/models \
  -H "Authorization: Bearer $SONAR_API_KEY"
```

Use `/health` for liveness. The Python frontend provides `/health_generate`
for generation readiness; Rust provides gRPC readiness probes. Use `/metrics`
for Prometheus collection. Protect these routes with network access controls.
See [production probes](/deployment/production/#health-and-readiness).

## Chat Completions

Use `/v1/chat/completions` for instruct and chat models.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:2242/v1",
    api_key="local-key",
)
response = client.chat.completions.create(
    model="qwen3",
    messages=[{"role": "user", "content": "Explain prefix caching."}],
    temperature=0.2,
)
print(response.choices[0].message.content)
```

Stream tokens by setting `stream=True`:

```python
stream = client.chat.completions.create(
    model="qwen3",
    messages=[{"role": "user", "content": "Explain continuous batching."}],
    stream=True,
)

for event in stream:
    text = event.choices[0].delta.content
    if text:
        print(text, end="", flush=True)
```

The Python frontend reserves `tokenize`, `padding`, `max_length`, and
`tokenizer_kwargs` in `chat_template_kwargs` for its HF, Mistral,
DeepSeek V3.2/V4/V4.1, and Kimi K3 renderers. HF and Kimi K3 also reserve
`return_dict` and `return_tensors`. Supplying these keys returns HTTP 400.
With the HF renderer, a non-empty top-level assistant `refusal` is rendered
when `content` is null or empty; non-empty content takes precedence.

With `--tokenizer-mode cohere`, configure templates at startup through
`--chat-template`. Request-supplied template source is rejected even with
`--trust-request-chat-template`.

## Responses

Use `/v1/responses` with clients that use the OpenAI Responses API. Model
features such as reasoning and tool calls depend on the selected parser.

Use Chat Completions when an existing client depends on its response schema.
Use Responses when the client needs the newer response-item format.

Responses also forwards sampling extensions such as `min_tokens`, `top_k`,
and `min_p`. Tools supplied through developer `additional_tools` input items
are appended to the top-level tools in input order.

## Completions

Use `/v1/completions` for a raw prompt.

```python
response = client.completions.create(
    model="qwen3",
    prompt="A KV cache stores",
    max_tokens=64,
)
```

`suffix` requires a model with fill-in-the-middle rendering, such as DeepSeek
V4. With the Python frontend, `echo=true` and prompt truncation echo only
retained tokens. Tokenizer-added special tokens are omitted from echoed text
and logprobs when a special-token mask is available, but remain in model input,
usage, and returned token IDs.

## Embeddings

Start Sonar with an embedding model. Then call `/v1/embeddings`.

```python
response = client.embeddings.create(
    model="intfloat/e5-small-v2",
    input=["first document", "second document"],
)
```

For models supporting `dimensions`, the value cannot exceed the output
embedding size, which may differ from the model's hidden size. Models declaring
`matryoshka_dimensions` also restrict it to the listed values.

## Audio and multimodal requests

Supported multimodal models accept OpenAI message content with image, audio, or
video items. Transcription models expose the compatible audio endpoints. Check
the [model matrix](/reference/models/) before you deploy a model.

## Tool calls and reasoning

Start the server with parsers that match the model:

```bash
sonar serve MODEL \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser deepseek_r1
```

Parser names and output formats are model-specific. Do not select a parser
only because the server accepts its name. Follow the model publisher's format
and test both streaming and non-streaming responses. See
[Reasoning and tool parsers](/features/reasoning-and-tools/).

With a reasoning parser, `/v1/chat/completions/batch` sums reasoning-token usage
across conversations, including when `include_reasoning` is false.

## Sonar request parameters

Sonar accepts additional sampling fields through `extra_body`.

```python
response = client.chat.completions.create(
    model="qwen3",
    messages=[{"role": "user", "content": "Hello"}],
    extra_body={
        "min_p": 0.05,
        "repetition_penalty": 1.05,
    },
)
```

Use the generated [server argument reference](/reference/server-arguments/) for
startup options. Use the server OpenAPI schema at `/openapi.json` for the current
request and response schemas.

## Timeouts, retries, and limits

Set a client timeout that permits the longest expected prompt and output. Retry
connection failures and temporary `5xx` responses with backoff. Do not retry a
non-idempotent request automatically unless the application can accept a
duplicate generation.

Limit input and output lengths at the application boundary. A server-wide
`--max-model-len` limits the combined sequence length. Per-request token limits
still control each response.

`SONAR_MAX_COMPLETION_PROMPTS` defaults to 1024 and limits completion batches,
the outer conversation list in `/v1/chat/completions/batch`, and pooling or
scoring input lists. Split larger batches or change the positive limit at
startup. Oversized chat batches fail before preprocessing.

With `--scheduling-policy priority`, lower `priority` values run first.
The body value and `X-Sonar-Priority` header use signed 32-bit integers.
The header overrides the body. Both frontends reject out-of-range values.

## Measure the deployed path

Test the same endpoint, proxy, authentication, and model name that production
uses:

```bash
sonar bench serve \
  --backend openai \
  --base-url http://127.0.0.1:2242 \
  --model qwen3 \
  --dataset-name random \
  --input-len 512 \
  --output-len 128 \
  --request-rate 4 \
  --num-prompts 500 \
  --save-result
```

Read [Benchmark with `sonar bench`](/deployment/benchmarking/) before you
compare configurations.
