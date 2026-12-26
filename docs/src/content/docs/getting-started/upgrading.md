---
title: Upgrade Sonar
description: Upgrade Sonar while preserving a working rollback.
---

Test an upgrade with the production model and configuration before you replace
a running replica.

## Migrate from Aphrodite

Install `sonar` in a fresh virtual environment using the
[installer or release index](/getting-started/installation/). Keep the previous
environment available for rollback. The old `aphrodite-engine` PyPI package
does not install the renamed release.

Update application imports from `aphrodite` to `sonar`, CLI invocations from
`aphrodite` to `sonar`, and environment variables from `APHRODITE_*` to
`SONAR_*`. Python identifiers also change, for example `AphroditeConfig` becomes
`SonarConfig`. Plugin authors must change entry-point groups from `aphrodite.*`
to `sonar.*` and rebuild native extensions against the renamed package.

Third-party connectors and plugins need versions compatible with the `sonar`
namespace. An external integration named `aphrodite` is not automatically
compatible. Check the provider's support before migrating.

Rebuild container images from this source before deploying the renamed CLI.
The EFA Dockerfile expects a Sonar base image built with
`INSTALL_KV_CONNECTORS=true`, not a pre-migration Aphrodite image.

Update deployment configuration and clients that use engine-specific names,
including `sonar_xargs`, `--model-impl sonar`, `--generation-config sonar`,
and the `sonar:` Prometheus metric prefix. Rebuild dashboards and recording
rules that refer to the old metric names.

The `aphrodite` command and `sonar run` alias are gone. Use `sonar serve`.
For tokenization without weights, use `sonar launch render` and call
`/tokenize` or `/detokenize`. The versioned aliases and `/v1/capacity` are gone.

The Python SMG server (`--grpc`) is no longer bundled. To use the Rust
frontend's `--grpc-port` listener, regenerate clients from the `sonar` protobuf
package. The two services use different protocols. Rust clients using extended
sampling must also regenerate their bindings. `GenerateRequest.sonar_sampling`
moved from field 19 to 1000 so fields 19 through 21 match upstream.

Replace `minimax_m3_rust` with `minimax_m3`. BitsAndBytes checkpoints require
a quantization plugin registered with Sonar. For per-layer quantization, use
`targets` or `ignore` instead of ordered `overrides`.

## Record the current deployment

Save the Sonar version, commit, model revision, tokenizer revision, PyTorch
version, CUDA or ROCm version, and complete server arguments.

Export a small set of representative requests with expected output properties.
Exact generated text can vary because of floating-point and batching changes.

## Upgrade a wheel installation

```bash
uv pip install --upgrade sonar \
  --extra-index-url https://sonar.dphn.ai/whl/release/cuda/x86_64/simple \
  --index-strategy first-index \
  --torch-backend cu132
```

For a nightly build:

```bash
uv pip install --upgrade sonar \
  --extra-index-url https://sonar.dphn.ai/whl/nightly/cuda/x86_64/simple \
  --index-strategy first-index \
  --torch-backend cu132
```

For CUDA 13.0 on Linux x86-64, replace `cuda/x86_64` with `cu130/x86_64`
and use `--torch-backend cu130` in either command.

On Linux ARM64, replace `cuda/x86_64` with `cuda/aarch64` in either index URL.

Use a fresh virtual environment when core dependencies change. Keep the old
environment until the replacement passes validation.

## Upgrade a source checkout

```bash
git fetch origin
git switch main
git pull --ff-only
uv pip install --editable . --torch-backend=cu132
```

Regenerate the CMake preset when Python, CUDA, the compiler, or the virtual
environment changes. Rebuild native extensions after CMake or `csrc/` changes.

## Validate compatibility

Check startup warnings for renamed flags and deprecated values. Compare the
generated [server argument reference](/reference/server-arguments/) with the
saved command.

CUDA/ROCm execution uses the unified model runner. Remove
`SONAR_USE_V2_MODEL_RUNNER` from launch environments. Replace obsolete graph-size fields with the separate
prefill-token and decode-request controls described in
[optimization](/deployment/optimization/#select-compilation-behavior).

Review explicit GPU memory caps because CUDA/ROCm extensible caching now
defaults to `1.0`. Keep headroom for other processes and unified-memory hosts.
Suffix decoding no longer needs Arctic Inference. Custom GPU logits processors
must implement `sonar.v1.worker.gpu.sample.logits_processor.LogitsProcessor`;
the old batch-update interface remains available only on Metal.
`custom_class` proposers, heterogeneous-vocabulary drafting, `fp_quant`, and
`SONAR_MARLIN_INPUT_DTYPE` are no longer supported.

Run chat, streaming, structured output, tool calling, LoRA, and multimodal
requests that the service supports. Compare latency and memory with the saved
baseline.

## Roll back

Keep the old image or virtual environment and its model revision. Remove the
failed replacement from traffic, then restore the old replica.

Do not reuse a compilation cache across incompatible PyTorch or CUDA builds
when a rollback produces loader or symbol errors. Use separate cache keys for
each build stack.
