# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode: a decode executor over the stock backbone for
uniform decode steps, every request verifying `1 + num_speculative_tokens`
tokens (9 with the released DSpark draft), enabled by
`additional_config={"decode_backend": "latency_specialized"}`. A captured
decode graph runs specialized when every kernel takes its rows."""

from dataclasses import dataclass

# The one text config the providers are built for.
ERGO_CONFIG = {
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 4096,
    "shared_intermediate_size": 8192,
    "num_dense_blocks": 1,
}
TP_SIZES = (8,)


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    tp: int
    # Tokens per request in a step (1 + draft tokens).
    q: int
    # Rows of the uniform decode graphs the runner captures (requests * q).
    rows: tuple[int, ...]


def decode_backend(sonar_config) -> str:
    """The requested `decode_backend` (`additional_config`), "auto" if unset."""
    extra = sonar_config.additional_config
    return extra.get("decode_backend", "auto") if isinstance(extra, dict) else "auto"


def specialized_decode_config(sonar_config) -> DecodeConfig | None:
    """The deployment's specialized decode settings, None for the stock decode.
    Raises when the specialized decode is requested for an unsupported
    deployment."""
    backend = decode_backend(sonar_config)
    if backend == "auto":
        return None
    if backend != "latency_specialized":
        raise ValueError("Supported decode_backend values are auto/latency_specialized")
    reason = unsupported(sonar_config)
    if reason is not None:
        raise ValueError(f"Ergo specialized decode does not support {reason}")
    spec = sonar_config.speculative_config
    if spec is not None and spec.method == "dspark":
        # The draft loads after this target: build it as the specialized GQA
        # DSpark drafter.
        from .drafter import register

        register()
    from sonar.config.compilation import (
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    q = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    compilation = sonar_config.compilation_config
    # The uniform decode graphs the runner captures, from its own helper.
    shapes = decode_cudagraph_capture_shapes(
        compilation.decode_cudagraph_capture_request_sizes or (),
        sonar_config.get_decode_cudagraph_query_lens(q),
        decode_cudagraph_capture_max_tokens(compilation),
    )
    rows = tuple(n * q for n, query_len in shapes if query_len == q)
    from .qkv_front import MAX_ROWS

    if not any(b <= MAX_ROWS for b in rows):
        raise ValueError(
            f"Ergo specialized decode needs a captured decode graph of at most "
            f"{MAX_ROWS} rows (requests * {q} tokens); captured rows: {rows}"
        )
    return DecodeConfig(tp=sonar_config.parallel_config.tensor_parallel_size, q=q, rows=rows)


def unsupported(sonar_config) -> str | None:
    """The first reason this deployment cannot run the specialized decode, or
    None. Reads the config only, so every rank gets the same answer."""
    from sonar import envs
    from sonar.config import CUDAGraphMode
    from sonar.platforms import current_platform

    parallel, spec = sonar_config.parallel_config, sonar_config.speculative_config
    model = sonar_config.model_config
    compilation = sonar_config.compilation_config
    graphs = compilation.cudagraph_mode
    tp = parallel.tensor_parallel_size
    checks = (
        (not current_platform.is_device_capability_family(100), "this GPU (SM100/103)"),
        (
            any(getattr(model.hf_text_config, name, None) != value for name, value in ERGO_CONFIG.items()),
            "text configs but Ergo's",
        ),
        (tp not in TP_SIZES, "TP other than 8"),
        (parallel.pipeline_parallel_size != 1, "pipeline parallelism"),
        (
            not parallel.enable_expert_parallel or parallel.data_parallel_size != 1,
            "expert parallelism other than EP = TP",
        ),
        # The routing places expert e on rank e // (experts / EP).
        (parallel.enable_eplb, "EPLB"),
        (parallel.use_ubatching, "DBO"),
        (parallel.decode_context_parallel_size != 1, "decode context parallel"),
        (model.enable_sleep_mode, "sleep mode"),
        (sonar_config.lora_config is not None, "LoRA"),
        (
            sonar_config.kernel_config.moe_backend == "deep_gemm_mega_moe",
            "the MegaMoE backend",
        ),
        # The loop runs only under graph capture; PIECEWISE steps run stock.
        (
            graphs is not None and graphs.decode_mode() == CUDAGraphMode.PIECEWISE,
            "PIECEWISE decode CUDA graphs",
        ),
        (
            spec is not None and spec.enable_adaptive_verification,
            "adaptive verification",
        ),
        (sonar_config.kv_transfer_config is not None, "KV transfer"),
        (envs.SONAR_BATCH_INVARIANT, "batch-invariant mode"),
    )
    return next((reason for failed, reason in checks if failed), None)
