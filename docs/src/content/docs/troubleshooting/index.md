---
title: Troubleshooting
description: Diagnose common Sonar startup, memory, model, and runtime failures.
---

Capture the complete command, Sonar commit, model revision, platform, Python
version, PyTorch version, and accelerator runtime before you change the system.
Keep the first error in the log. Later errors often describe cleanup failures.

## Inspect selected backends

After loading, Sonar logs one table per model with attention, linear, and MoE
backends and their layer ranges. MoE rows include weight and activation
precision; `a=none` means unquantized activations. Unfused shared experts
appear as linear layers. If loading fails, a partial table is logged first.

Use `SONAR_LOGGING_LEVEL=DEBUG` to see individual selections and rejected
candidates. Fallback and override explanations remain at INFO/WARNING.
For the full module tree, use `SONAR_LOG_MODEL_INSPECTION=1` or
`LLM.get_model_inspection()`.

## CUDA out of memory during startup

Reduce `--max-num-seqs`. Then set a smaller context or use
`--max-model-len auto`. Lower `--gpu-memory-utilization` when another process
uses the GPU.

Explicit utilization fractions cap total device-memory use. CUDA/ROCm's
extensible cache normally sizes itself after warmup. See
[memory budgeting](/deployment/optimization/#set-the-gpu-memory-budget) for
fallback paths and allocations that still need reserved headroom.

## CUDA out of memory during requests

Check KV cache preemptions and request length. Reduce concurrency or the maximum
context. Test FP8 KV cache when the platform supports it.

An unusually large multimodal input can allocate encoder memory outside the
normal text-only workload. Set per-prompt modality limits.

## Unsupported model architecture

Read `architectures` in the model `config.json`. Compare it with the
[supported-model table](/reference/models/). Try the Transformers backend only
when the model has a compatible Transformers implementation.

Pin the model revision. A repository owner can change its architecture without
changing your command.

## Missing native extension or undefined symbol

Confirm that the wheel matches the Python and PyTorch environment. Rebuild
after a source checkout changes native code:

```bash
cmake --build --preset release --target install
```

Remove stale build output only after you record the failing command. A clean
build hides whether the incremental dependency graph is wrong.

With the Rust frontend, a startup warning can indicate that the installed
binary was built from a different `rust/` tree than the checkout. Rebuild
the Rust binary after changing those sources; a precompiled Python/native
installation does not update it automatically.

## Server starts but requests hang

Check `/health` locally. Inspect waiting requests and GPU activity. For a
distributed job, verify that every rank joined and that firewalls permit the
selected ports.

Set NCCL debug logging for a suspected collective hang:

```bash
export NCCL_DEBUG=INFO
```

Do not leave verbose collective logs enabled during normal production traffic.

The DP coordinator's `Received stats for out-of-order step` diagnostic is
DEBUG-level information. By itself it does not indicate a failed request.

## Unexpected GPU-CPU synchronization

Set `SONAR_GPU_SYNC_CHECK=error` before launch to report unexpected
synchronizations after warmup. The error identifies the synchronization path.
Remove the setting after diagnosis rather than treating it as a performance
tuning option.

## Tool calls or reasoning text parse incorrectly

Confirm that the selected parser matches the model family. Test one known
request without sampling. Disable automatic tool choice to separate parser
behavior from model output.

## Incorrect output on SM120 sparse-attention models

Short requests can pass while longer requests produce incorrect text. Older
SM120 sparse-indexer code did not account for a KV-cache view's offset in shared
storage when it read quantization scales. Use a Sonar build with the shared-KV
scale-offset correction, then restart every model worker to recapture CUDA graphs.
Changing sampling settings or memory utilization does not correct this error.

## Incorrect output on Rubin

CUDA 13.5.0's `ptxas` 13.5.37 can silently miscompile `sm_107a`, corrupting
VR200/R100 output. FlashInfer can redirect Triton to `ptxas` on `PATH`.
With affected installations, point `TRITON_PTXAS_BLACKWELL_PATH` at Triton's
bundled `ptxas-blackwell` 13.4 instead. Locate it in the active environment;
do not copy a Python-version-specific path from another image. This override
affects Triton's SM90-and-newer targets.

## Output is slow

Separate time to first token from inter-token latency. Long time to first token
usually indicates prefill, queueing, or media preprocessing. Slow inter-token
latency points to decode kernels, communication, or low speculative acceptance.

Use the [optimization guide](/deployment/optimization/) with a fixed workload.

## Report a reproducible issue

Include a minimal command and a public model when possible. Remove secrets,
prompts, and private storage paths. Include the complete first traceback and the
result of the same request with optional features disabled.
