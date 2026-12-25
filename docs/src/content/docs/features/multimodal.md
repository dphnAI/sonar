---
title: Multimodal inputs
description: Send images, audio, and video to supported models.
---

Select an architecture from the
[multimodal model registry](/reference/models/#multimodal). Each model defines
its accepted modalities, chat template, and preprocessing limits.

## Send an image

```python
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://assets.example.com/image.jpg"},
                },
            ],
        }
    ],
)
```

Use a data URL only for small inputs. Base64 increases request size and proxy
memory use.

## Restrict remote media

```bash
sonar serve MODEL \
  --allowed-media-domains assets.example.com images.example.net
```

Allow only hosts that you control. Remote fetching increases request latency
and can access unexpectedly large files.

Use `--allowed-local-media-path` only for a trusted application. Point it at a
dedicated read-only directory.

Set `SONAR_MEDIA_CACHE` to a directory to cache URL downloads on disk. It is
disabled by default. Keep source URLs accessible because an evicted entry may
need to be downloaded again.

Failed remote image, audio, or video fetches return HTTP 422. The Python
frontend retries eligible failures according to `SONAR_MEDIA_FETCH_MAX_RETRIES`
(default `3`); the Rust frontend makes one attempt. Synchronous body streaming
and retries are bounded by twice the modality's configured per-read timeout.

## Limit items per prompt

```bash
sonar serve MODEL \
  --limit-mm-per-prompt '{"image": 4, "video": 1, "audio": 1}'
```

Limits protect encoder memory and preprocessing capacity. The model processor
can impose a lower limit.

With `--enable-mm-embeds`, a zero item count disables raw media but still
accepts embeddings and reserves encoder cache for them. EC/KV consumers can
enable embeddings automatically. To disable a modality completely, use:

```bash
sonar serve MODEL --enable-mm-embeds \
  --limit-mm-per-prompt '{"image": 0, "video": {"count": 0, "allow_embeds": false}}'
```

Only accept precomputed embeddings from trusted clients. Invalid serialized
payloads return HTTP 400; valid payloads can still exhaust server memory.
NumPy image/video embeddings support either byte order, but not object arrays.

## Configure preprocessing

`--mm-processor-kwargs` passes model-specific settings to the processor. Use
settings documented by the model implementation. Image resolution, video frame
count, and audio duration affect both latency and memory.

For Qwen2-VL-family models, a larger `--max-model-len` can increase the video
size used for memory profiling. Set video hints in `--limit-mm-per-prompt` to
profile the workload you expect, within the processor's pixel and frame limits.

Offline audio inputs can be one-dimensional PyTorch tensors, including CUDA
tensors or tensors requiring gradients. Sonar detaches them and moves them to
CPU for preprocessing.

For supported encoder CUDA graphs,
`compilation_config.encoder_cudagraph_max_token_budget` caps automatically
generated capture budgets at `5120` tokens by default. Larger batches run
eagerly. Explicit `encoder_cudagraph_token_budgets` override this cap.

Qwen3-ASR and Qwen3-Omni audio towers can capture their transformer layers and
output projection with `FLASH_ATTN` or `TRITON_ATTN`. Their convolution frontend
stays eager. Budgets count encoder output tokens, with a minimum of one
104-token attention window. `encoder_cudagraph_max_vision_items_per_batch`
also limits audio clips.

Nemotron VL supports opt-in GPU resizing with CV-CUDA and
`--mm-processor-kwargs '{"device_resize": true}'`. Install the `cvcuda` extra
for the installed Sonar build. This uploads source-resolution pixels and
reserves up to 512 MiB of CV-CUDA scratch during startup profiling.

For supported encoders, `--mm-encoder-tp-mode data` replicates encoder weights
across TP ranks and splits media work. Supported models include Gemma 4,
HY4 VL/Flash VL, Kimi-K2.5/K2.6, and MiMo-V2.6. Account for replicated
encoder memory and benchmark the actual media batch.

### Image decoding

Pillow is the default. To decode supported JPEG, PNG, WebP, and AVIF inputs
into CHW `uint8` tensors, use TorchCodec 0.16 or newer:

```bash
sonar serve Qwen/Qwen2.5-VL-7B-Instruct \
  --media-io-kwargs '{"image": {"image_backend": "torchcodec"}}'
```

Missing TorchCodec, transparency, CMYK, 16-bit or animated inputs, and non-RGB
image modes fall back to Pillow. Processors that require PIL images, including
InternVL, DeepSeek-VL2, DeepSeek-OCR, Step3-VL, and Kimi-VL, cannot use this path.

### Model-specific inputs

GLM-5.3-Flash image/video inputs require the Rust frontend:

```bash
SONAR_USE_RUST_FRONTEND=1 sonar serve zai-org/GLM-5.3-Flash
```

Selecting `glm5_next` tokenizer mode alone does not enable it. For Python
text-only inference, disable both image and video inputs with
`--limit-mm-per-prompt '{"image": 0, "video": 0}'`.
Nemotron Nano VL/Omni checkpoints support image/video inputs through Rust,
but audio requires the Python frontend.

Gemma 4 uses checkpoint resize settings. With `do_resize: false`, image
dimensions must be divisible by the pooled patch size (normally 48) and fit
`max_soft_tokens`. Unresized video frames are limited to 70 soft tokens each.
Granite Docling checkpoints with a fine-route connector accept
`fine_route: true`, using four times as many image tokens per tile.
Per-request processor overrides require `--trust-request-mm-kwargs`.

With the Transformers modeling backend, configure `load_audio_from_video`
at engine startup rather than per request. Set `--limit-mm-per-prompt.audio 1`
for processors that accept only one audio, such as OmniASR.

### Media identities

Client-supplied UUIDs replace content-based media identity. Sonar does not
verify that a UUID matches the media, and matching cache keys can share
processor or encoder outputs across callers. Never reuse an ID for changing
content. Disabling processor and prefix caches does not discard supplied IDs.
See [tenant isolation](/deployment/security/#isolate-tenants).

## Configure video decoding

Sonar decodes video bytes into frames using a selectable decoding backend.

| Backend | Device | Description |
| --- | --- | --- |
| `opencv` (default) | CPU | OpenCV-based decoder |
| `torchcodec` | CPU | TorchCodec (PyTorch-native) decoder |
| `pynvvideocodec` | GPU | NVIDIA PyNvVideoCodec decoder |
| `deepstream` | GPU | NVIDIA DeepStream decoder |

`torchcodec` lets you choose the FFmpeg version. `opencv` uses the FFmpeg
build it was linked against.

Select the decoder with `--media-io-kwargs`:

```bash
sonar serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "torchcodec"}}'
```

### GPU video decoding with PyNvVideoCodec

The `pynvvideocodec` backend uses NVIDIA NVDEC to decode sampled video frames
on the GPU before copying them into host memory for multimodal preprocessing.
For workloads with large videos and relatively light inference, such as video
tagging, this can alleviate bottlenecks in CPU-based video decoders.

> **Warning:** [CUDA Multi-Process Service
> (MPS)](https://docs.nvidia.com/deploy/mps/quick-start.html) is required when
> using this backend. Video decoding runs in the API server process while model
> serving runs in the engine process, so multiple CUDA processes share the same
> GPU. Configure and start MPS before starting Sonar.

You must also set a positive `--mm-ipc-gpu-memory-gb` value to reserve VRAM for
video decoding. Sonar carves this budget out of the memory available to the
KV cache and uses it to bound concurrent frontend decode allocations. If the
budget is exhausted, decode work waits instead of consuming the engine's VRAM
headroom and potentially causing an out-of-memory error while serving requests.

Select the backend with an environment variable and specify a
workload-appropriate VRAM budget. For example, to reserve 1 GiB:

```bash
export SONAR_VIDEO_LOADER_BACKEND=pynvvideocodec
sonar serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --mm-ipc-gpu-memory-gb 1
```

Alternatively, select it with `--media-io-kwargs`:

```bash
sonar serve Qwen/Qwen3-VL-30B-A3B-Instruct \
  --media-io-kwargs '{"video": {"backend": "pynvvideocodec"}}' \
  --mm-ipc-gpu-memory-gb 1
```

Choose a budget large enough for the largest sampled video that a single API
server process must decode. When using multiple API server processes,
Sonar divides the configured budget evenly among them.

To select keyframes nearest to uniformly spaced positions, set
`"keyframe_sampling": "nearest"` in the video options. Frames remain distinct
and chronological. Videos with too few keyframes use uniform sampling instead:

```bash
sonar serve Qwen/Qwen3-VL-8B-Instruct \
  --media-io-kwargs '{"video": {"backend": "pynvvideocodec", "keyframe_sampling": "nearest"}}' \
  --mm-ipc-gpu-memory-gb 1
```

For streaming video sources, use the `deepstream` backend instead.

## Benchmark media

Text-only tests do not measure encoder or download cost. Use
`sonar bench mm-processor` for preprocessing and a multimodal serving
dataset for end-to-end latency.

Warm media caches before a warm-cache test. Keep a separate cold-media result.

## Troubleshoot inputs

Check the model chat template when text works and media fails. Confirm MIME
type, URL access from the server, item count, and processor limits.

Set a request body limit at the proxy. Return a client error before the server
downloads media that violates policy.
