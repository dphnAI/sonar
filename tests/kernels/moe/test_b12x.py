# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the b12x tensor-parallel MoE integration."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sonar.model_executor.layers.fused_moe.modular_kernel as mk
import sonar.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_oracle
import sonar.model_executor.layers.fused_moe.oracle.nvfp4 as nvfp4_oracle
from sonar import _custom_ops as ops
from sonar.config import (
    KernelConfig,
    ParallelConfig,
    SonarConfig,
    set_current_sonar_config,
)
from sonar.model_executor.layers.fused_moe import b12x_fused_decode, fused_topk
from sonar.model_executor.layers.fused_moe.activation import MoEActivation
from sonar.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from sonar.model_executor.layers.fused_moe.b12x import B12xExperts
from sonar.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    mxfp4_w4a16_moe_quant_config,
    nvfp4_w4a16_moe_quant_config,
)
from sonar.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    select_deepseek_v4_mxfp4_moe_backend,
    select_mxfp4_moe_backend,
)
from sonar.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    nvfp4_backend_supports_csf_scales,
    select_nvfp4_moe_backend,
)
from sonar.model_executor.layers.quantization.utils import mxfp4_csf
from sonar.model_executor.layers.quantization.utils.b12x_moe import (
    prepare_nvfp4_moe_layer_for_b12x,
)
from sonar.model_executor.layers.quantization.utils.mxfp4_csf import (
    MXFP4_CSF_ROWS,
    encode_mxfp4_csf_scales,
)
from sonar.model_executor.layers.quantization.utils.mxfp4_utils import mxfp4_quantize
from sonar.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from sonar.model_executor.warmup.b12x_warmup import warmup_b12x_model
from sonar.platforms import current_platform
from sonar.utils.b12x import get_b12x_fused_moe, get_b12x_preparation
from sonar.utils.torch_utils import set_random_seed
from tests.kernels.moe.utils import make_dummy_moe_config
from tests.kernels.quantization.nvfp4_utils import (
    convert_swizzled_to_linear,
    dequantize_nvfp4_to_dtype,
    quant_nvfp4_tensor,
)
from tests.kernels.utils import torch_moe
from tests.quantization.reference_mxfp4 import dq_mxfp4_torch


def _quantize_nvfp4_linear(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weights_q = []
    scales = []
    global_scales = []
    for expert_weight in weight:
        weight_q, scale, global_scale = quant_nvfp4_tensor(
            expert_weight,
            is_sf_swizzled_layout=False,
        )
        weights_q.append(weight_q)
        scales.append(scale)
        global_scales.append(global_scale)
    return torch.stack(weights_q), torch.stack(scales), torch.stack(global_scales)


def _dequantize_nvfp4_linear(
    tensor_fp4: torch.Tensor,
    tensor_sf: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    return dequantize_nvfp4_to_dtype(
        tensor_fp4,
        tensor_sf,
        global_scale,
        dtype=dtype,
        device=tensor_fp4.device,
        is_sf_linear_layout=True,
    )


def _nvfp4_activation_reference(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    a1_scale: torch.Tensor,
    a2_scale: torch.Tensor,
) -> torch.Tensor:
    tokens, hidden_size = hidden_states.shape
    topk = topk_ids.shape[1]
    routed_input = hidden_states[:, None, :].expand(-1, topk, -1).reshape(tokens * topk, hidden_size)
    routed_output = torch.zeros(
        tokens * topk,
        hidden_size,
        dtype=torch.float32,
        device=hidden_states.device,
    )
    flat_ids = topk_ids.reshape(-1)

    for expert in range(w1.shape[0]):
        mask = flat_ids == expert
        if not mask.any():
            continue
        a1_q, a1_block_scale = ops.scaled_fp4_quant(
            routed_input[mask],
            a1_scale[expert],
            is_sf_swizzled_layout=False,
        )
        a1 = _dequantize_nvfp4_linear(
            a1_q,
            a1_block_scale,
            a1_scale[expert],
            torch.float32,
        )
        fc1 = a1 @ w1[expert].float().t()
        gate, up = fc1.chunk(2, dim=-1)
        intermediate = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
        a2_q, a2_block_scale = ops.scaled_fp4_quant(
            intermediate,
            a2_scale[expert],
            is_sf_swizzled_layout=False,
        )
        a2 = _dequantize_nvfp4_linear(
            a2_q,
            a2_block_scale,
            a2_scale[expert],
            torch.float32,
        )
        routed_output[mask] = a2 @ w2[expert].float().t()

    return routed_output.view(tokens, topk, hidden_size).mul(topk_weights[..., None]).sum(dim=1).to(hidden_states.dtype)


def _has_b12x_csf() -> bool:
    fused_moe = get_b12x_fused_moe()
    return (
        hasattr(fused_moe, "Mxfp4CsfWeights")
        and hasattr(fused_moe, "ExecutionCapacity")
        and get_b12x_preparation() is not None
    )


def _has_b12x_moe() -> bool:
    return (
        torch.cuda.is_available()
        and current_platform.is_device_capability_family(120)
        and B12xExperts._supports_current_device()
    )


def _count_fp4_negative_zeros(packed: torch.Tensor) -> int:
    low = (packed & 0x0F) == 0x08
    high = (packed & 0xF0) == 0x80
    return int(low.sum().item() + high.sum().item())


def _make_b12x_moe_kernel(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk: int,
    activation: MoEActivation,
    quant_config: FusedMoEQuantConfig,
    *,
    layer: torch.nn.Module | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    max_num_tokens: int = 512,
    csf_scales: bool = False,
) -> mk.FusedMoEKernel:
    num_experts = w1.shape[0]
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_states.shape[1],
        intermediate_size=w2.shape[2]
        * (
            32
            if quant_config.weight_quant_dtype == "q8_0"
            else 256
            if quant_config.weight_quant_dtype in ("iq2_xs", "iq2_xxs")
            else 2
        ),
        in_dtype=hidden_states.dtype,
        activation=activation,
        max_num_tokens=max_num_tokens,
    )
    moe_config.swiglu_limit = swiglu_limit
    moe_config.swiglu_alpha = swiglu_alpha
    moe_config.swiglu_beta = swiglu_beta
    experts = B12xExperts(moe_config, quant_config, csf_scales=csf_scales)
    if layer is None:
        layer = torch.nn.Module()
    layer.activation = activation
    layer.apply_router_weight_on_input = False
    layer.w13_weight = torch.nn.Parameter(w1, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
    if quant_config.w1_scale is not None:
        layer.w13_weight_scale = torch.nn.Parameter(quant_config.w1_scale, requires_grad=False)
    if quant_config.w2_scale is not None:
        layer.w2_weight_scale = torch.nn.Parameter(quant_config.w2_scale, requires_grad=False)
    if quant_config.weight_quant_dtype == "nvfp4":
        layer.w13_weight_scale_2 = quant_config.g1_alphas
        layer.w2_weight_scale_2 = quant_config.g2_alphas
        if quant_config.quant_dtype is not None:
            assert quant_config.a1_gscale is not None
            assert quant_config.a2_gscale is not None
            layer.w13_input_scale = 1.0 / quant_config.a1_gscale
            layer.w2_input_scale = 1.0 / quant_config.a2_gscale
    experts.process_weights_after_loading(layer)
    return mk.FusedMoEKernel(
        maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        experts,
    )


def _run_b12x_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    score: torch.Tensor,
    topk: int,
    activation: MoEActivation,
    quant_config: FusedMoEQuantConfig,
) -> torch.Tensor:
    num_experts = w1.shape[0]
    kernel = _make_b12x_moe_kernel(
        hidden_states,
        w1,
        w2,
        topk,
        activation,
        quant_config,
    )
    topk_weights, topk_ids, _ = fused_topk(hidden_states, score, topk, renormalize=False)
    return kernel.apply(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )


def _quant_config(weight_dtype: str, activation_dtype: str | None):
    scale = torch.ones(1, dtype=torch.float32)
    return FusedMoEQuantConfig.make(
        quant_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        w1_scale=scale,
        w2_scale=scale,
        g1_alphas=scale,
        g2_alphas=scale,
        a1_gscale=scale,
        a2_gscale=scale,
    )


@pytest.mark.parametrize(
    "hidden_size,expected",
    [
        (128, False),
        (256, False),
        (512, True),
        (768, False),
        (1024, True),
        (5120, True),
        (8192, True),
        (8448, False),
        (8704, False),
    ],
)
def test_b12x_fused_decode_hidden_size_eligibility(hidden_size: int, expected: bool) -> None:
    assert (
        b12x_fused_decode._supported(
            n=576,
            k=hidden_size,
            num_topk=6,
            max_tokens=8,
            ids_dtype=torch.int32,
            csf_inline=False,
            experts=384,
            swiglu_limit=10.0,
        )
        is expected
    )


def test_b12x_moe_supports_only_tensor_parallel() -> None:
    parallel = FusedMoEParallelConfig.make_no_parallel()

    assert B12xExperts._supports_parallel_config(parallel)
    assert not B12xExperts._supports_parallel_config(replace(parallel, use_ep=True, ep_size=2))
    all2all = replace(parallel, use_ep=True, dp_size=2)
    assert all2all.use_all2all_kernels
    assert not B12xExperts._supports_parallel_config(all2all)
    assert not B12xExperts._supports_parallel_config(replace(parallel, enable_eplb=True))


@pytest.mark.parametrize(
    "config_kwargs,overrides,weight_key,activation_key,expected_supported",
    [
        pytest.param(
            {"hidden_dim": 128, "activation": MoEActivation.SWIGLUOAI},
            {},
            kMxfp4Static,
            None,
            False,
            id="interleaved-swigluoai",
        ),
        pytest.param(
            {
                "hidden_dim": 128,
                "activation": MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            },
            {},
            kMxfp4Static,
            kMxfp8Dynamic,
            False,
            id="mxfp4-w4a8-uninterleaved-swigluoai",
        ),
        pytest.param(
            {
                "hidden_dim": 128,
                "activation": MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            },
            {},
            kMxfp4Static,
            None,
            True,
            id="w4a16-uninterleaved-swigluoai",
        ),
        pytest.param(
            {"activation": MoEActivation.RELU2_NO_MUL},
            {},
            kMxfp4Static,
            kMxfp8Dynamic,
            False,
            id="mxfp4-w4a8-relu2",
        ),
        pytest.param(
            {"hidden_dim": 128},
            {},
            kMxfp4Static,
            kMxfp8Dynamic,
            False,
            id="mxfp4-w4a8-alignment",
        ),
        pytest.param(
            {"hidden_dim": 128, "intermediate_size": 48},
            {"intermediate_size_per_partition": 64},
            kMxfp4Static,
            None,
            False,
            id="mxfp4-tp-scale-groups",
        ),
        pytest.param(
            {"activation": MoEActivation.SITU},
            {"activation_situ_beta": 3.0, "activation_situ_linear_beta": 25.0},
            kMxfp4Static,
            None,
            False,
            id="situ-beta",
        ),
        pytest.param(
            {"activation": MoEActivation.SITU},
            {"activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0},
            kMxfp4Static,
            None,
            True,
            id="situ-standard-parameters",
        ),
    ],
)
def test_b12x_moe_config_support(
    monkeypatch: pytest.MonkeyPatch,
    config_kwargs,
    overrides,
    weight_key,
    activation_key,
    expected_supported: bool,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    config = make_dummy_moe_config(**{"hidden_dim": 256, "intermediate_size": 64, **config_kwargs})
    for name, value in overrides.items():
        setattr(config, name, value)

    supported, _ = B12xExperts.is_supported_config(
        B12xExperts,
        config,
        weight_key,
        activation_key,
        mk.FusedMoEActivationFormat.Standard,
    )

    assert supported is expected_supported


_COMPACT_N64_REASON = (
    "compact N64 MXFP4 W4A8 (per-rank intermediate size 64 modulo 128) supports only BF16 input and SiLU"
)


@pytest.mark.parametrize(
    "intermediate_size,in_dtype,activation,expected_reason",
    [
        (192, torch.bfloat16, MoEActivation.SILU, None),
        (192, torch.float16, MoEActivation.SILU, _COMPACT_N64_REASON),
        (192, torch.bfloat16, MoEActivation.SITU, _COMPACT_N64_REASON),
        (192, torch.float16, MoEActivation.SITU, _COMPACT_N64_REASON),
        (256, torch.float16, MoEActivation.SILU, None),
        (256, torch.bfloat16, MoEActivation.SITU, None),
        (256, torch.float16, MoEActivation.SITU, None),
    ],
)
def test_b12x_mxfp4_w4a8_compact_n64_support(
    monkeypatch: pytest.MonkeyPatch,
    intermediate_size: int,
    in_dtype: torch.dtype,
    activation: MoEActivation,
    expected_reason: str | None,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    config = make_dummy_moe_config(
        hidden_dim=256,
        intermediate_size=intermediate_size,
        in_dtype=in_dtype,
        activation=activation,
    )
    # The kernel supports SiTU only with these parameters.
    config.activation_situ_beta = 4.0
    config.activation_situ_linear_beta = 25.0

    supported, reason = B12xExperts.is_supported_config(
        B12xExperts,
        config,
        kMxfp4Static,
        kMxfp8Dynamic,
        mk.FusedMoEActivationFormat.Standard,
    )

    assert (supported, reason) == (expected_reason is None, expected_reason)


@pytest.mark.parametrize(
    "activation_key,force_a16,expected_backend",
    [
        (kMxfp8Dynamic, False, Mxfp4MoeBackend.B12X_MXFP4_MXFP8),
        (None, False, Mxfp4MoeBackend.B12X_MXFP4_MXFP8),
    ],
)
def test_explicit_b12x_mxfp4_selection(
    monkeypatch: pytest.MonkeyPatch,
    activation_key,
    force_a16: bool,
    expected_backend: Mxfp4MoeBackend,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        force_a16,
    )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=64)
    config.moe_backend = "b12x"

    backend, experts_cls = select_mxfp4_moe_backend(
        config,
        activation_key=activation_key,
    )

    assert backend == expected_backend
    assert experts_cls is B12xExperts


def test_explicit_b12x_mxfp4_force_a16_uses_a16_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        True,
    )
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=64)
    config.moe_backend = "b12x"

    backend, experts_cls = select_mxfp4_moe_backend(
        config,
        activation_key=kMxfp8Dynamic,
    )

    assert backend == Mxfp4MoeBackend.B12X_MXFP4_BF16
    assert experts_cls is B12xExperts


def test_explicit_b12x_mxfp4_force_a16_is_rejected_under_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forcing A16 drops a requested activation quantization, which
    SONAR_STRICT_QUANT_SCHEME forbids like any other BF16 fallback."""
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(mxfp4_oracle.envs, "SONAR_B12X_MOE_FP4_FORCE_A16", True)
    monkeypatch.setenv("SONAR_STRICT_QUANT_SCHEME", "1")
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=64)
    config.moe_backend = "b12x"

    with pytest.raises(ValueError, match="SONAR_STRICT_QUANT_SCHEME"):
        select_mxfp4_moe_backend(config, activation_key=kMxfp8Dynamic)


@pytest.mark.parametrize(
    "force_a16,expected_backend",
    [
        (False, Mxfp4MoeBackend.B12X_MXFP4_MXFP8),
        (True, Mxfp4MoeBackend.B12X_MXFP4_BF16),
    ],
)
def test_deepseek_v4_b12x_activation_selection(
    monkeypatch: pytest.MonkeyPatch,
    force_a16: bool,
    expected_backend: Mxfp4MoeBackend,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(
        mxfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        force_a16,
    )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=64)
    config.moe_backend = "b12x"

    backend, experts_cls = select_deepseek_v4_mxfp4_moe_backend(config)

    assert backend == expected_backend
    assert experts_cls is B12xExperts


def test_deepseek_v4_flashinfer_cutlass_falls_through_to_w4a8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit flashinfer_cutlass must try the W4A8 variant when the BF16
    variant is unsupported (the BF16 variant is gated to SM90)."""
    from sonar.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )

    monkeypatch.setattr(FlashInferExperts, "_supports_current_device", lambda: True)

    def sm120_quant_gate(weight_key, activation_key):
        return (weight_key, activation_key) == (
            mxfp4_oracle.kMxfp4Static,
            mxfp4_oracle.kMxfp8Dynamic,
        )

    monkeypatch.setattr(FlashInferExperts, "_supports_quant_scheme", staticmethod(sm120_quant_gate))
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=64)
    config.moe_backend = "flashinfer_cutlass"

    backend, experts_cls = select_deepseek_v4_mxfp4_moe_backend(config)

    assert backend == Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8
    assert experts_cls is FlashInferExperts


@pytest.mark.parametrize("backend", mxfp4_oracle.B12X_BACKENDS)
def test_compressed_tensors_mxfp4_preserves_checkpoint_packing(backend) -> None:
    """The shared b12x converter preserves packed CT and INC checkpoint bytes."""
    generator = torch.Generator().manual_seed(0)
    tensors = [
        torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
        for shape in ((2, 64, 32), (2, 64, 16), (2, 64, 2), (2, 64, 1))
    ]
    w13, w2, s13, s2 = tensors
    converted = mxfp4_oracle.convert_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=backend,
        experts_cls=mxfp4_oracle.backend_to_kernel_cls(backend)[0],
        layer=torch.nn.Module(),
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=s13,
        w2_weight_scale=s2,
    )
    for actual, expected in zip(converted[:4], tensors):
        assert actual.data_ptr() == expected.data_ptr()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "activation,strict,force_a16,expected",
    [
        ("default", False, False, list(mxfp4_oracle.B12X_BACKENDS)),
        ("default", False, True, [Mxfp4MoeBackend.B12X_MXFP4_BF16]),
        (None, False, False, [Mxfp4MoeBackend.B12X_MXFP4_BF16]),
        ("mxfp8", True, False, [Mxfp4MoeBackend.B12X_MXFP4_MXFP8]),
        ("mxfp4", True, False, []),
    ],
)
def test_b12x_packed_mxfp4_precision_policy(
    default_sonar_config,
    monkeypatch,
    activation,
    strict,
    force_a16,
    expected,
):
    """b12x keeps its default precision while honoring explicit overrides."""
    from sonar.config.quantization import QuantSpec, layer_target_spec_scope

    monkeypatch.setitem(vars(mxfp4_oracle.envs), "SONAR_STRICT_QUANT_SCHEME", strict)
    monkeypatch.setitem(vars(mxfp4_oracle.envs), "SONAR_B12X_MOE_FP4_FORCE_A16", force_a16)
    spec = None if activation == "default" else QuantSpec(activation=activation)
    with layer_target_spec_scope(spec):
        key = mxfp4_oracle._resolve_activation_key(mxfp4_oracle.kMxfp4Dynamic)
        assert mxfp4_oracle._get_requested_backends("b12x", key) == expected


def test_b12x_mxfp4_falls_back_to_a16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        False,
    )
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=64)
    config.moe_backend = "b12x"

    backend, experts_cls = select_mxfp4_moe_backend(config)

    assert backend == Mxfp4MoeBackend.B12X_MXFP4_BF16
    assert experts_cls is B12xExperts


@pytest.mark.parametrize(
    "activation_key,force_a16,activation,expected_supported",
    [
        (kNvfp4Dynamic, False, MoEActivation.SILU, True),
        (kMxfp8Dynamic, False, MoEActivation.SILU, True),
        (kNvfp4Dynamic, False, MoEActivation.SWIGLUOAI_UNINTERLEAVE, False),
        (kNvfp4Dynamic, True, MoEActivation.SWIGLUOAI_UNINTERLEAVE, True),
    ],
)
def test_explicit_b12x_nvfp4_selection(
    monkeypatch: pytest.MonkeyPatch,
    activation_key,
    force_a16: bool,
    activation: MoEActivation,
    expected_supported: bool,
) -> None:
    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(
        nvfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        force_a16,
    )
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=64, activation=activation)
    config.moe_backend = "b12x"

    if not expected_supported:
        with pytest.raises(ValueError, match="does not support swigluoai_uninterleave"):
            select_nvfp4_moe_backend(config, weight_key=kNvfp4Static, activation_key=activation_key)
        return

    backend, experts_cls = select_nvfp4_moe_backend(
        config,
        weight_key=kNvfp4Static,
        activation_key=activation_key,
    )

    assert backend == NvFp4MoeBackend.B12X
    assert experts_cls is B12xExperts


@pytest.mark.parametrize(
    "compressed,nvfp4,mxfp4",
    [(None, True, False), (True, True, True), (False, False, False)],
)
def test_compressed_scales_resolve_per_backend_default(compressed: bool | None, nvfp4: bool, mxfp4: bool) -> None:
    # B12X keeps NVFP4 `csf` scales compressed by default, and MXFP4 scales not.
    kernel_config = KernelConfig(enable_compressed_scales=compressed)
    assert kernel_config.compressed_scales_enabled(backend_default=True) is nvfp4
    assert kernel_config.compressed_scales_enabled(backend_default=False) is mxfp4


def test_b12x_uncompressed_scales_conflicts_with_compressed_scales() -> None:
    with pytest.raises(ValueError, match="conflicts"):
        KernelConfig(enable_compressed_scales=True, b12x_moe_uncompressed_scales=True)


@pytest.mark.parametrize(
    "fields,compressed",
    [
        ({}, True),
        ({"enable_compressed_scales": True}, True),
        ({"enable_compressed_scales": False}, False),
        ({"b12x_moe_uncompressed_scales": True}, False),
    ],
)
def test_csf_scales_stay_compressed_only_on_b12x_w4a4(fields: dict, compressed: bool) -> None:
    config = make_dummy_moe_config(hidden_dim=2560, intermediate_size=640)
    kernel_config = KernelConfig(**fields)
    with set_current_sonar_config(SonarConfig(kernel_config=kernel_config)):
        assert nvfp4_backend_supports_csf_scales(NvFp4MoeBackend.B12X, config, False) is compressed
        assert not nvfp4_backend_supports_csf_scales(NvFp4MoeBackend.B12X, config, True)
        assert not nvfp4_backend_supports_csf_scales(NvFp4MoeBackend.FLASHINFER_CUTLASS, config, False)


@pytest.mark.parametrize("force_a16", [False, True])
def test_b12x_nvfp4_uninterleave_support_follows_executed_activation(
    monkeypatch: pytest.MonkeyPatch,
    force_a16: bool,
) -> None:
    """Force-A16 runs W4A4 layers unquantized, so the W4A8-only uninterleave
    rejection must not apply to them."""
    monkeypatch.setattr(
        nvfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        force_a16,
    )
    monkeypatch.setattr(B12xExperts, "_supports_current_device", staticmethod(lambda: True))
    config = make_dummy_moe_config(
        hidden_dim=128,
        intermediate_size=64,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
    )

    supported, reason = B12xExperts.is_supported_config(
        B12xExperts,
        config,
        kNvfp4Static,
        kNvfp4Dynamic,
        mk.FusedMoEActivationFormat.Standard,
    )

    assert force_a16 == (reason is None or "swigluoai" not in reason)
    assert not force_a16 or supported


@pytest.mark.parametrize("force_a16,expected_quant_dtype", [(False, "nvfp4"), (True, None)])
def test_b12x_nvfp4_force_a16_updates_quant_config(
    monkeypatch: pytest.MonkeyPatch,
    force_a16: bool,
    expected_quant_dtype,
) -> None:
    monkeypatch.setattr(
        nvfp4_oracle.envs,
        "SONAR_B12X_MOE_FP4_FORCE_A16",
        force_a16,
    )
    scale = torch.ones(1)

    quant_config = nvfp4_oracle.make_nvfp4_moe_quant_config(
        backend=NvFp4MoeBackend.B12X,
        w13_scale=scale,
        w2_scale=scale,
        w13_scale_2=scale,
        w2_scale_2=scale,
        a13_scale=scale,
        a2_scale=scale,
    )

    assert quant_config.quant_dtype == expected_quant_dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("force_a16", [False, True])
def test_b12x_nvfp4_preparation_pads_each_gated_half(monkeypatch, force_a16: bool) -> None:
    monkeypatch.setattr(nvfp4_oracle.envs, "SONAR_B12X_MOE_FP4_FORCE_A16", force_a16)
    device = torch.device("cuda")
    num_experts, hidden_size, intermediate_size = 2, 64, 48
    w13 = torch.ones(
        num_experts,
        2 * intermediate_size,
        hidden_size // 2,
        dtype=torch.uint8,
        device=device,
    )
    w13_scale = torch.ones(
        num_experts,
        2 * intermediate_size,
        hidden_size // 16,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    w2 = torch.ones(
        num_experts,
        hidden_size,
        intermediate_size // 2,
        dtype=torch.uint8,
        device=device,
    )
    w2_scale = torch.ones(
        num_experts,
        hidden_size,
        intermediate_size // 16,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    w13[:, intermediate_size:].fill_(0x22)
    w13_scale[:, intermediate_size:].fill_(2.0)
    global_scale = torch.ones(num_experts, device=device)
    input_scale = torch.tensor([[1.0, 2.0], [3.0, 1.0]], device=device)

    prepared = nvfp4_oracle.convert_to_nvfp4_moe_kernel_format(
        NvFp4MoeBackend.B12X,
        torch.nn.Module(),
        w13,
        w13_scale,
        global_scale,
        input_scale,
        w2,
        w2_scale,
        global_scale,
        input_scale,
        is_act_and_mul=True,
    )

    prepared_w13, prepared_w13_scale, _, prepared_a13 = prepared[:4]
    prepared_w2, prepared_w2_scale, _, prepared_a2 = prepared[4:]
    assert prepared_w13.shape == (num_experts, 128, hidden_size // 2)
    assert prepared_w13_scale.shape == (num_experts, 128, hidden_size // 16)
    assert prepared_w2.shape == (num_experts, hidden_size, 32)
    assert prepared_w2_scale.shape == (num_experts, 128, 4)
    expected_w13 = torch.zeros_like(prepared_w13)
    expected_w13[:, :intermediate_size] = 0x22
    expected_w13[:, 64 : 64 + intermediate_size] = 0x01
    torch.testing.assert_close(prepared_w13, expected_w13, rtol=0, atol=0)
    torch.testing.assert_close(prepared_w2[:, :, : intermediate_size // 2], w2, rtol=0, atol=0)
    assert not prepared_w2[:, :, intermediate_size // 2 :].count_nonzero()
    for expert in range(num_experts):
        scale13 = convert_swizzled_to_linear(prepared_w13_scale[expert], 128, hidden_size, 16).float()
        expected_scale13 = torch.zeros_like(scale13)
        expected_scale13[:intermediate_size] = 2.0
        expected_scale13[64 : 64 + intermediate_size] = 1.0
        torch.testing.assert_close(scale13, expected_scale13, rtol=0, atol=0)
        scale2 = convert_swizzled_to_linear(prepared_w2_scale[expert], 128, 64, 16).float()
        expected_scale2 = torch.zeros_like(scale2)
        expected_scale2[:hidden_size, : intermediate_size // 16] = 1.0
        torch.testing.assert_close(scale2, expected_scale2, rtol=0, atol=0)
    torch.testing.assert_close(prepared_a13, torch.tensor([2.0, 3.0], device=device))
    torch.testing.assert_close(prepared_a2, torch.tensor([2.0, 3.0], device=device))


def test_b12x_moe_uses_minimax_swiglu_parameters() -> None:
    config = make_dummy_moe_config(
        hidden_dim=128,
        intermediate_size=64,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
    )
    config.swiglu_limit = 7.0
    config.swiglu_alpha = 1.702
    config.swiglu_beta = 1.0
    experts = B12xExperts(config, _quant_config("mxfp4", None))

    assert experts._swiglu_params(config.activation) == (7.0, 1.702, 1.0)


def test_b12x_source_release_preserves_prepared_storage_owner() -> None:
    layer = torch.nn.Module()
    for name, shape in (
        ("w13_weight", (4, 32, 16)),
        ("w2_weight", (4, 64, 8)),
        ("w13_weight_scale", (4, 32, 2)),
        ("w2_weight_scale", (4, 64, 1)),
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.empty(shape, dtype=torch.uint8),
                requires_grad=False,
            ),
        )
    experts = B12xExperts(
        make_dummy_moe_config(hidden_dim=128, intermediate_size=64),
        _quant_config("mxfp4", None),
    )
    owner = SimpleNamespace(
        w1_fp4=layer.w13_weight,
        w2_fp4=layer.w2_weight,
        w1_blockscale=layer.w13_weight_scale,
        w2_blockscale=layer.w2_weight_scale,
    )
    experts._prepared_experts = owner
    owner_tensors = (
        owner.w1_fp4,
        owner.w2_fp4,
        owner.w1_blockscale,
        owner.w2_blockscale,
    )
    owner_ptrs = tuple(tensor.untyped_storage().data_ptr() for tensor in owner_tensors)

    experts._release_source_parameters(layer)
    experts._release_source_parameters(layer)

    assert layer.w13_weight.numel() == 0
    assert layer.w2_weight.numel() == 0
    assert layer.w13_weight_scale.numel() == 0
    assert layer.w2_weight_scale.numel() == 0
    assert tuple(tensor.untyped_storage().data_ptr() for tensor in owner_tensors) == owner_ptrs


def test_b12x_moe_rejects_router_weight_on_input_for_w4a8() -> None:
    experts = B12xExperts(
        make_dummy_moe_config(hidden_dim=256, intermediate_size=64),
        _quant_config("mxfp4", "mxfp8"),
    )
    layer = SimpleNamespace(
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=True,
    )

    with pytest.raises(
        ValueError,
        match="apply_router_weight_on_input only with W4A16",
    ):
        experts.process_weights_after_loading(layer)


@dataclass(slots=True)
class _B12xMoeCase:
    hidden_states: torch.Tensor
    score: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    w1_ref: torch.Tensor
    w2_ref: torch.Tensor
    quant_config: FusedMoEQuantConfig
    activation: MoEActivation
    activation_dtype: str | None
    topk: int = 2


def _make_b12x_moe_case(
    weight_dtype: str,
    activation_dtype: str | None,
    *,
    activation: MoEActivation = MoEActivation.SILU,
    tokens: int = 16,
    seed: int = 19,
    num_experts: int = 4,
    hidden_size: int = 512,
    intermediate_size: int = 128,
    topk: int = 2,
) -> _B12xMoeCase:
    set_random_seed(seed)
    dtype = torch.bfloat16
    hidden_states = torch.randn((tokens, hidden_size), device="cuda", dtype=dtype) / 10
    w1_rows = 2 * intermediate_size if activation.is_gated else intermediate_size
    w1 = (
        torch.randn(
            (num_experts, w1_rows, hidden_size),
            device="cuda",
            dtype=dtype,
        )
        / 15
    )
    w2 = (
        torch.randn(
            (num_experts, hidden_size, intermediate_size),
            device="cuda",
            dtype=dtype,
        )
        / 15
    )

    if weight_dtype == "mxfp4":
        w1_q, w1_scale = mxfp4_quantize(w1)
        w2_q, w2_scale = mxfp4_quantize(w2)
        w1_ref = torch.stack([dq_mxfp4_torch(w1_q[e], w1_scale[e], dtype) for e in range(num_experts)])
        w2_ref = torch.stack([dq_mxfp4_torch(w2_q[e], w2_scale[e], dtype) for e in range(num_experts)])
        if activation_dtype is None:
            quant_config = mxfp4_w4a16_moe_quant_config(
                w1_scale=w1_scale,
                w2_scale=w2_scale,
            )
        else:
            quant_config = FusedMoEQuantConfig.make(
                quant_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
            )
    elif weight_dtype == "nvfp4":
        w1_q, w1_scale, w1_global_scale = _quantize_nvfp4_linear(w1)
        w2_q, w2_scale, w2_global_scale = _quantize_nvfp4_linear(w2)
        w1_ref = torch.stack(
            [_dequantize_nvfp4_linear(w1_q[e], w1_scale[e], w1_global_scale[e], dtype) for e in range(num_experts)]
        )
        w2_ref = torch.stack(
            [_dequantize_nvfp4_linear(w2_q[e], w2_scale[e], w2_global_scale[e], dtype) for e in range(num_experts)]
        )
        input_scale = torch.full(
            (num_experts,),
            1.0 if activation_dtype is None else 1.0 / 1024.0,
            device="cuda",
            dtype=torch.float32,
        )
        prepared = prepare_nvfp4_moe_layer_for_b12x(
            w1_q,
            w1_scale,
            1.0 / w1_global_scale,
            input_scale,
            w2_q,
            w2_scale,
            1.0 / w2_global_scale,
            input_scale,
            is_act_and_mul=activation.is_gated,
        )
        w1_q, w1_scale, w1_alpha, a1_scale = prepared[:4]
        w2_q, w2_scale, w2_alpha, a2_scale = prepared[4:]
        if activation_dtype is None:
            quant_config = nvfp4_w4a16_moe_quant_config(
                g1_alphas=w1_alpha,
                g2_alphas=w2_alpha,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
            )
        else:
            quant_config = FusedMoEQuantConfig.make(
                quant_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                g1_alphas=w1_alpha,
                g2_alphas=w2_alpha,
                a1_gscale=1.0 / a1_scale,
                a2_gscale=1.0 / a2_scale,
            )
    else:
        raise ValueError(f"unsupported test weight dtype {weight_dtype}")

    return _B12xMoeCase(
        hidden_states=hidden_states,
        score=torch.randn((tokens, num_experts), device="cuda", dtype=dtype),
        w1=w1_q,
        w2=w2_q,
        w1_ref=w1_ref,
        w2_ref=w2_ref,
        quant_config=quant_config,
        activation=activation,
        activation_dtype=activation_dtype,
        topk=topk,
    )


@pytest.mark.skipif(not _has_b12x_moe(), reason="requires b12x MoE on SM120")
@pytest.mark.parametrize(
    "weight_dtype,activation_dtype,activation",
    [
        pytest.param("mxfp4", "mxfp8", MoEActivation.SILU, id="mxfp4-mxfp8"),
        pytest.param("mxfp4", None, MoEActivation.SILU, id="mxfp4-bf16"),
        pytest.param("nvfp4", "nvfp4", MoEActivation.SILU, id="nvfp4-nvfp4"),
        pytest.param("nvfp4", "mxfp8", MoEActivation.SILU, id="nvfp4-mxfp8"),
        pytest.param("nvfp4", None, MoEActivation.SILU, id="nvfp4-bf16-silu"),
        pytest.param(
            "nvfp4",
            None,
            MoEActivation.RELU2_NO_MUL,
            id="nvfp4-bf16-relu2",
        ),
    ],
)
@torch.inference_mode()
def test_b12x_moe_matches_torch(
    weight_dtype: str,
    activation_dtype: str | None,
    activation: MoEActivation,
    workspace_init,
) -> None:
    with set_current_sonar_config(SonarConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        case = _make_b12x_moe_case(
            weight_dtype,
            activation_dtype,
            activation=activation,
        )
        reference = torch_moe(
            case.hidden_states,
            case.w1_ref,
            case.w2_ref,
            case.score,
            case.topk,
            activation=case.activation,
        )
        if activation_dtype == "nvfp4":
            topk_weights, topk_ids, _ = fused_topk(
                case.hidden_states,
                case.score,
                case.topk,
                renormalize=False,
            )
            reference = _nvfp4_activation_reference(
                case.hidden_states,
                case.w1_ref,
                case.w2_ref,
                topk_weights,
                topk_ids,
                case.quant_config.a1_gscale,
                case.quant_config.a2_gscale,
            )

        checks_zero_canonicalization = weight_dtype == "nvfp4" and activation_dtype is None
        if checks_zero_canonicalization:
            assert _count_fp4_negative_zeros(case.w1) > 0
            assert _count_fp4_negative_zeros(case.w2) > 0
        output = _run_b12x_moe(
            case.hidden_states,
            case.w1,
            case.w2,
            case.score,
            case.topk,
            case.activation,
            case.quant_config,
        )
        if checks_zero_canonicalization:
            assert _count_fp4_negative_zeros(case.w1) == 0
            assert _count_fp4_negative_zeros(case.w2) == 0

    torch.testing.assert_close(output, reference, atol=2e-1, rtol=2e-1)
    cosine = torch.nn.functional.cosine_similarity(
        output.flatten().float(),
        reference.flatten().float(),
        dim=0,
    )
    assert cosine > 0.99


def _assert_b12x_normwise_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    relative_l2: float,
    cosine: float,
) -> None:
    actual, expected = actual.float().flatten(), expected.float().flatten()
    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) <= relative_l2
    assert torch.nn.functional.cosine_similarity(actual, expected, dim=0) >= cosine


def _mxfp8_activation_roundtrip(tensor: torch.Tensor) -> torch.Tensor:
    blocks = tensor.float().reshape(*tensor.shape[:-1], tensor.shape[-1] // 32, 32)
    scale_bits = (blocks.abs().amax(dim=-1, keepdim=True) * (1.0 / 448)).contiguous().view(torch.int32)
    # UE8M0 rounds the FP32 exponent upward whenever any mantissa bit is set.
    rounded_bits = torch.where(
        (scale_bits & 0x007FFFFF) != 0,
        (scale_bits + 0x00800000) & 0x7F800000,
        scale_bits,
    )
    scale = rounded_bits.view(torch.float32)
    exponent = (rounded_bits >> 23) & 0xFF
    inverse = ((254 - exponent).clamp(min=0) << 23).view(torch.float32)
    inverse = torch.where(exponent == 0, 0.0, inverse)
    payload = (blocks * inverse).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (payload * scale).reshape(tensor.shape)


def _clamped_swiglu_reference(
    case: _B12xMoeCase,
    *,
    swiglu_limit: float | None = 10.0,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
) -> torch.Tensor:
    weights, ids = case.score.float().softmax(dim=-1).topk(case.topk)
    output = torch.zeros_like(case.hidden_states, dtype=torch.float32)
    hidden_states = case.hidden_states.float()
    if case.activation_dtype == "mxfp8":
        hidden_states = _mxfp8_activation_roundtrip(hidden_states)
    for expert in range(case.w1_ref.shape[0]):
        token_ids, slots = torch.where(ids == expert)
        projections = (hidden_states[token_ids] @ case.w1_ref[expert].float().t()).to(case.hidden_states.dtype)
        gate, up = projections.float().chunk(2, dim=-1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        intermediate = (gate * torch.sigmoid(swiglu_alpha * gate) * (up + swiglu_beta)).to(case.hidden_states.dtype)
        intermediate = intermediate.float()
        if case.activation_dtype == "mxfp8":
            intermediate = _mxfp8_activation_roundtrip(intermediate)
        expert_output = intermediate @ case.w2_ref[expert].float().t()
        output.index_add_(0, token_ids, expert_output * weights[token_ids, slots, None])
    return output.to(case.hidden_states.dtype)


@pytest.mark.skipif(not _has_b12x_moe(), reason="requires b12x MoE on SM120")
@pytest.mark.parametrize(
    "weight_dtype,activation_dtype,tokens,hidden_size,intermediate_size,num_experts,topk,activation",
    [
        pytest.param("mxfp4", "mxfp8", 4, 512, 128, 4, 2, MoEActivation.SILU, id="w4a8"),
        pytest.param("nvfp4", None, 4, 512, 128, 4, 2, MoEActivation.SILU, id="w4a16"),
        pytest.param("nvfp4", None, 4, 512, 128, 4, 2, MoEActivation.SWIGLUOAI_UNINTERLEAVE, id="w4a16-swigluoai"),
        pytest.param("mxfp4", "mxfp8", 1, 5120, 576, 8, 6, MoEActivation.SILU, id="compact-m1"),
        pytest.param("mxfp4", "mxfp8", 6, 5120, 576, 8, 6, MoEActivation.SILU, id="compact-m6"),
        pytest.param("mxfp4", "mxfp8", 48, 5120, 576, 8, 6, MoEActivation.SILU, id="compact-m48"),
    ],
)
@torch.inference_mode()
def test_b12x_moe_cuda_graph_replay(
    weight_dtype: str,
    activation_dtype: str | None,
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: MoEActivation,
    workspace_init,
) -> None:
    from sonar.v1.worker.workspace import lock_workspace

    with set_current_sonar_config(SonarConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        case = _make_b12x_moe_case(
            weight_dtype,
            activation_dtype,
            activation=activation,
            tokens=tokens,
            seed=23,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            topk=topk,
        )
        layer = torch.nn.Module()
        swiglu_params = {
            "swiglu_limit": 0.1 if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE else 10.0,
            "swiglu_alpha": 1.3 if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE else 1.0,
            "swiglu_beta": 0.75 if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE else 0.0,
        }
        kernel = _make_b12x_moe_kernel(
            case.hidden_states,
            case.w1,
            case.w2,
            case.topk,
            case.activation,
            case.quant_config,
            layer=layer,
            **swiglu_params,
            max_num_tokens=48,
        )
        topk_weights, topk_ids, _ = fused_topk(
            case.hidden_states,
            case.score,
            case.topk,
            renormalize=False,
        )
        assert topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()

        def apply() -> torch.Tensor:
            return kernel.apply(
                hidden_states=case.hidden_states,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=case.activation,
                global_num_experts=case.w1.shape[0],
                expert_map=None,
                apply_router_weight_on_input=False,
            )

        warmup_counts = (1, 6, 48) if intermediate_size == 576 and tokens == 6 else (tokens,)
        warmup_b12x_model(layer, warmup_counts, case.hidden_states.dtype)
        expected = apply().clone()
        lock_workspace()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.graph(graph, stream=stream):
            actual = apply()

        for changed_input in (False, True):
            if changed_input:
                case.hidden_states.normal_(std=0.1)
                case.score.normal_()
                new_weights, new_ids, _ = fused_topk(case.hidden_states, case.score, case.topk, renormalize=False)
                topk_weights.copy_(new_weights)
                topk_ids.copy_(new_ids)
                expected = apply().clone()
            for _ in range(2):
                graph.replay()
            torch.accelerator.synchronize()
            # BF16 atomic reduction order varies in eager too; elementwise
            # relative error is unstable near cancellation.
            _assert_b12x_normwise_close(actual, expected, relative_l2=0.01, cosine=0.9999)
            reference = _clamped_swiglu_reference(case, **swiglu_params)
            _assert_b12x_normwise_close(actual, reference, relative_l2=0.05, cosine=0.999)

        if intermediate_size == 576 and tokens == 6:
            partial_case = replace(case, hidden_states=case.hidden_states[:5], score=case.score[:5])
            partial_weights, partial_ids = topk_weights[:5], topk_ids[:5]
            partial_graph = torch.cuda.CUDAGraph()
            # M5 is deliberately absent from warmup: capture cannot prepare a
            # new exact-M plan and must use the already-prepared capacity plan.
            with torch.cuda.graph(partial_graph, stream=stream):
                partial_output = kernel.apply(
                    hidden_states=partial_case.hidden_states,
                    w1=layer.w13_weight,
                    w2=layer.w2_weight,
                    topk_weights=partial_weights,
                    topk_ids=partial_ids,
                    activation=case.activation,
                    global_num_experts=num_experts,
                    expert_map=None,
                    apply_router_weight_on_input=False,
                )
            reference = _clamped_swiglu_reference(partial_case, **swiglu_params)
            for _ in range(2):
                partial_graph.replay()
            torch.accelerator.synchronize()
            _assert_b12x_normwise_close(partial_output, reference, relative_l2=0.05, cosine=0.999)
            partial_graph.reset()
            assert layer.w13_weight.numel() == layer.w2_weight.numel() == 0
            assert layer.w13_weight_scale.numel() == layer.w2_weight_scale.numel() == 0
            replacement = _make_b12x_moe_case(
                weight_dtype,
                activation_dtype,
                tokens=tokens,
                seed=29,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                topk=topk,
            )
            layer.w13_weight = torch.nn.Parameter(replacement.w1, requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(replacement.w2, requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(replacement.quant_config.w1_scale, requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(replacement.quant_config.w2_scale, requires_grad=False)
            layer.b12x_warmup_provider.process_weights_after_loading(layer)
            case.w1_ref = replacement.w1_ref
            case.w2_ref = replacement.w2_ref
            expected = apply().clone()
            graph.replay()
            torch.accelerator.synchronize()
            _assert_b12x_normwise_close(actual, expected, relative_l2=0.01, cosine=0.9999)
            _assert_b12x_normwise_close(
                actual, _clamped_swiglu_reference(case, **swiglu_params), relative_l2=0.05, cosine=0.999
            )
        graph.reset()


@pytest.mark.skipif(not _has_b12x_moe(), reason="requires b12x MoE on SM120")
@torch.inference_mode()
def test_b12x_moe_warmup_prepares_each_owner_for_static_decode(workspace_init) -> None:
    with set_current_sonar_config(SonarConfig()):
        layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        cases = [
            _make_b12x_moe_case(
                "mxfp4",
                "mxfp8",
                tokens=tokens,
                seed=seed,
                hidden_size=512,
                intermediate_size=128,
                num_experts=4,
                topk=2,
            )
            for tokens, seed in ((7, 41), (8, 43))
        ]
        kernels = [
            _make_b12x_moe_kernel(
                case.hidden_states,
                case.w1,
                case.w2,
                case.topk,
                case.activation,
                case.quant_config,
                layer=layer,
                # Both declared graph sizes exceed the initial capacity.
                max_num_tokens=4,
            )
            for layer, case in zip(layers, cases)
        ]
        warmup_b12x_model(layers, (7, 8), torch.bfloat16)
        owners: list[B12xExperts] = []
        for kernel in kernels:
            assert isinstance(kernel.fused_experts, B12xExperts)
            owners.append(kernel.fused_experts)
        first = cases[0]
        _, scratch_shape, _ = owners[0].workspace_shapes(8, 256, 512, first.topk, 4, 4, None, first.activation)
        scratch = torch.empty(scratch_shape, device="cuda", dtype=torch.bfloat16)
        outputs = [torch.empty_like(case.hidden_states) for case in cases]
        routes = [fused_topk(case.hidden_states, case.score, case.topk, renormalize=False)[:2] for case in cases]
        graph = torch.cuda.CUDAGraph()
        # Equal geometry must not deduplicate layer-owned plans. Neither owner
        # has had a serving invocation before this capture.
        with torch.cuda.graph(graph):
            for layer, experts, case, output, (weights, ids) in zip(layers, owners, cases, outputs, routes):
                experts.apply(
                    output=output,
                    hidden_states=case.hidden_states,
                    w1=layer.w13_weight,
                    w2=layer.w2_weight,
                    topk_weights=weights,
                    topk_ids=ids,
                    activation=case.activation,
                    global_num_experts=4,
                    expert_map=None,
                    a1q_scale=None,
                    a2_scale=None,
                    workspace13=None,
                    workspace2=scratch,
                    expert_tokens_meta=None,
                    apply_router_weight_on_input=False,
                )
        for _ in range(2):
            for case, (weights, ids) in zip(cases, routes):
                case.hidden_states.normal_(std=0.1)
                case.score.normal_()
                new_weights, new_ids, _ = fused_topk(case.hidden_states, case.score, case.topk, renormalize=False)
                weights.copy_(new_weights)
                ids.copy_(new_ids)
            allocated = torch.accelerator.memory_allocated()
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.accelerator.memory_allocated() == allocated
            for case, output in zip(cases, outputs):
                # W4A8 rounds both activation boundaries to MXFP8; an A16
                # reference measures quantization error, not owner isolation.
                reference = _clamped_swiglu_reference(case, swiglu_limit=None)
                _assert_b12x_normwise_close(output, reference, relative_l2=0.05, cosine=0.999)
        graph.reset()


@pytest.mark.skipif(not _has_b12x_moe(), reason="requires b12x MoE on SM120")
@pytest.mark.parametrize("codec", ["iq2_xxs", "q8_0"])
@pytest.mark.parametrize("tokens", [1, 2, 4])
@torch.inference_mode()
def test_b12x_block_quant_relu2_moe_graph(codec, tokens, workspace_init):
    from b12x.testing.iq2_xs_reference import moe_reference_iq2_xs

    from tests.model_executor.kernels.test_b12x_linear import _block_weights

    with set_current_sonar_config(SonarConfig()):
        torch.manual_seed(71)
        e, h, i, topk = 4, 256, 256, 2
        raw1, raw2 = _block_weights(e * i, h, codec), _block_weights(e * h, i, codec)
        w1 = raw1.view(e, i, *raw1.shape[1:]).cuda()
        w2 = raw2.view(e, h, *raw2.shape[1:]).cuda()
        x = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16) * 0.125
        scores = torch.randn(tokens, e, device="cuda", dtype=torch.bfloat16)
        from sonar.model_executor.layers.fused_moe.config import FusedMoEQuantDesc

        quant = FusedMoEQuantConfig(
            _a1=FusedMoEQuantDesc(),
            _a2=FusedMoEQuantDesc(),
            _w1=FusedMoEQuantDesc(dtype=codec),
            _w2=FusedMoEQuantDesc(dtype=codec),
        )
        activation = MoEActivation.RELU2_NO_MUL
        kernel = _make_b12x_moe_kernel(x, w1, w2, topk, activation, quant)
        weights, ids, _ = fused_topk(x, scores, topk, renormalize=False)

        def apply():
            return kernel.apply(
                hidden_states=x,
                w1=w1,
                w2=w2,
                topk_weights=weights,
                topk_ids=ids,
                activation=activation,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

        apply()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = apply()
        for _ in range(2):
            x.normal_(std=0.125)
            scores.normal_()
            new_weights, new_ids, _ = fused_topk(x, scores, topk, renormalize=False)
            weights.copy_(new_weights)
            ids.copy_(new_ids)
            allocated = torch.accelerator.memory_allocated()
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.accelerator.memory_allocated() == allocated
            expected = moe_reference_iq2_xs(
                x,
                raw1.view(e, i, *raw1.shape[1:]),
                raw2.view(e, h, *raw2.shape[1:]),
                ids,
                weights,
                activation="relu2",
            )
            assert torch.isfinite(output).all()
            relative_l2 = (output.float() - expected.float()).norm() / expected.float().norm()
            cosine = torch.nn.functional.cosine_similarity(output.float().flatten(), expected.float().flatten(), dim=0)
            assert cosine >= 0.999 and relative_l2 <= 0.01
        graph.reset()


@pytest.mark.skipif(not _has_b12x_moe(), reason="requires b12x MoE on SM120")
# Qwen3.8-Flash-Next routed-expert shards at TP1, TP2 and TP4.
@pytest.mark.parametrize("intermediate_size", [640, 320, 160])
@torch.inference_mode()
def test_b12x_compressed_csf_scales_match_decoded_scales(intermediate_size: int, workspace_init) -> None:
    from sonar.v1.worker.workspace import lock_workspace

    set_random_seed(29)
    num_experts, hidden_size, topk = 512, 2560, 10
    w13 = torch.randint(256, (num_experts, 2 * intermediate_size, hidden_size // 2), device="cuda").to(torch.uint8)
    w2 = torch.randint(256, (num_experts, hidden_size, intermediate_size // 2), device="cuda").to(torch.uint8)
    # Spread over 32 E4M3 codes, so many scales are CSF exceptions.
    w13_scale, w2_scale = (
        torch.randint(0x28, 0x48, (*w.shape[:2], w.shape[2] // 8), device="cuda")
        .to(torch.uint8)
        .view(torch.float8_e4m3fn)
        for w in (w13, w2)
    )
    alpha = torch.full((num_experts,), 1 / 64, device="cuda")
    input_scale = torch.ones(num_experts, device="cuda")
    kernels = {}
    with set_current_sonar_config(SonarConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        for csf_scales in (False, True):
            prepared = prepare_nvfp4_moe_layer_for_b12x(
                w13,
                w13_scale,
                alpha,
                input_scale,
                w2.clone(),
                w2_scale,
                alpha,
                input_scale,
                is_act_and_mul=True,
            )
            if csf_scales:
                expected_scales = (prepared[1].clone(), prepared[5].clone())
            quant_config = FusedMoEQuantConfig.make(
                quant_dtype="nvfp4",
                weight_dtype="nvfp4",
                w1_scale=prepared[1],
                w2_scale=prepared[5],
                g1_alphas=prepared[2],
                g2_alphas=prepared[6],
                a1_gscale=1.0 / prepared[3],
                a2_gscale=1.0 / prepared[7],
            )
            kernel = _make_b12x_moe_kernel(
                torch.empty(0, hidden_size, dtype=torch.bfloat16),
                prepared[0],
                prepared[4],
                topk,
                MoEActivation.SILU,
                quant_config,
                csf_scales=csf_scales,
                max_num_tokens=64,
            )
            kernels[csf_scales] = (kernel, prepared[0], prepared[4])

        experts = kernels[True][0].fused_experts
        assert isinstance(experts, B12xExperts)
        csf = experts._prepared()._impl
        csf.nvfp4_csf.decode_all(csf.w1_blockscale, csf.w2_blockscale)
        for expanded, expected in zip((csf.w1_blockscale, csf.w2_blockscale), expected_scales):
            assert torch.equal(expanded.view(torch.uint8), expected.view(torch.uint8))

        hidden_states = torch.randn(64, hidden_size, device="cuda", dtype=torch.bfloat16)
        scores = torch.randn(64, num_experts, device="cuda", dtype=torch.bfloat16)
        topk_weights, topk_ids, _ = fused_topk(hidden_states, scores, topk, False)

        def apply(csf_scales: bool, tokens: int) -> torch.Tensor:
            kernel, w1, w2 = kernels[csf_scales]
            return kernel.apply(
                hidden_states=hidden_states[:tokens],
                w1=w1,
                w2=w2,
                topk_weights=topk_weights[:tokens],
                topk_ids=topk_ids[:tokens],
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

        # The eager calls also build the b12x plans that capture needs.
        # One token runs the micro kernel, 64 the dynamic one. The dynamic
        # kernel sums the experts with atomics, so only the micro kernel is
        # bit-reproducible run to run, with decoded or with compressed scales.
        token_counts = (64, 1)
        tolerance = {64: 0.25, 1: 0.0}
        for tokens in token_counts:
            expected = apply(False, tokens)
            assert torch.isfinite(expected).all() and torch.count_nonzero(expected)
            torch.testing.assert_close(apply(True, tokens), expected, rtol=0, atol=tolerance[tokens])

        lock_workspace()
        graphs, outputs = [], []
        for tokens in token_counts:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                outputs.append(apply(True, tokens))
            graphs.append(graph)
        # Replays must expand the newly routed experts' scales themselves.
        hidden_states.neg_()
        topk_ids.copy_(topk_ids.roll(1, dims=0))
        for tokens, graph, output in zip(token_counts, graphs, outputs):
            csf.w1_blockscale.view(torch.uint8).fill_(0x7F)
            csf.w2_blockscale.view(torch.uint8).fill_(0x7F)
            graph.replay()
            torch.testing.assert_close(output, apply(False, tokens), rtol=0, atol=tolerance[tokens])


@pytest.mark.skipif(not _has_b12x_moe(), reason="requires b12x MoE on SM120")
@pytest.mark.parametrize("intermediate_size", [192, 256])
@torch.inference_mode()
def test_b12x_mxfp4_w4a8_prepared_runs(workspace_init, intermediate_size) -> None:
    # W4A8 MXFP4 runs through the prepared native path. b12x repacks 192, which
    # is 64 modulo 128, to compact N64 weights; 256 keeps full N128 tiles.
    with set_current_sonar_config(SonarConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        case = _make_b12x_moe_case("mxfp4", "mxfp8", intermediate_size=intermediate_size)
        layer = torch.nn.Module()
        kernel = _make_b12x_moe_kernel(
            case.hidden_states,
            case.w1,
            case.w2,
            case.topk,
            case.activation,
            case.quant_config,
            layer=layer,
            max_num_tokens=64,
        )
        experts = kernel.fused_experts
        assert isinstance(experts, B12xExperts)
        topk_weights, topk_ids, _ = fused_topk(case.hidden_states, case.score, case.topk, renormalize=False)

        def check_output(weights: _B12xMoeCase) -> None:
            output = kernel.apply(
                hidden_states=case.hidden_states,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=case.activation,
                global_num_experts=case.w1.shape[0],
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            reference = torch_moe(
                case.hidden_states, weights.w1_ref, weights.w2_ref, case.score, case.topk, activation=case.activation
            )
            torch.testing.assert_close(output, reference, atol=2e-1, rtol=2e-1)
            cosine = torch.nn.functional.cosine_similarity(output.flatten().float(), reference.flatten().float(), dim=0)
            assert cosine > 0.99

        experts.warmup_launches(layer, token_counts=(1, 16, 64))
        check_output(case)
        prepared = experts._prepared()
        replacement = _make_b12x_moe_case("mxfp4", "mxfp8", intermediate_size=intermediate_size, seed=23)
        for name, value in (
            ("w13_weight", replacement.w1),
            ("w2_weight", replacement.w2),
            ("w13_weight_scale", replacement.quant_config.w1_scale),
            ("w2_weight_scale", replacement.quant_config.w2_scale),
        ):
            layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
        experts.process_weights_after_loading(layer)
        assert experts._prepared() is prepared
        check_output(replacement)


@pytest.mark.skipif(
    not _has_b12x_moe() or not _has_b12x_csf(),
    reason="requires b12x MXFP4 CSF kernels on SM120/SM121",
)
@pytest.mark.parametrize("intermediate", [192, 256])
def test_b12x_mxfp4_csf_checkpoint_loading_preserves_generation(tmp_path, monkeypatch, sonar_runner, intermediate):
    """Loading packed weights preserves generation with one routed row per call."""
    from safetensors.torch import save_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from sonar import SamplingParams
    from sonar.model_executor.layers.fused_moe import RoutedExperts
    from sonar.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    monkeypatch.setenv("SONAR_ALLOW_INSECURE_SERIALIZATION", "1")
    # Compare matching GEMM layouts to isolate scale storage from arithmetic.
    monkeypatch.setenv("B12X_W4A8_CSF_INLINE", str(int(intermediate % 128 == 64)))
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=intermediate,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=1,
        max_position_embeddings=64,
    )
    config.architectures = ["Qwen3MoeForCausalLM"]
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        weights = {
            name: tensor.contiguous()
            for name, tensor in Qwen3MoeForCausalLM(config).to(torch.bfloat16).state_dict().items()
            if ".mlp.experts." not in name
        }
        for index in range(2):
            for expert in range(8):
                for projection, rows, cols in (
                    ("gate_proj", intermediate, 256),
                    ("up_proj", intermediate, 256),
                    ("down_proj", 256, intermediate),
                ):
                    prefix = f"model.layers.{index}.mlp.experts.{expert}.{projection}"
                    weights[f"{prefix}.weight"] = torch.randint(256, (rows, cols // 2), dtype=torch.uint8)
                    weights[f"{prefix}.weight_scale"] = torch.randint(118, 122, (rows, cols // 32), dtype=torch.uint8)
    config.quantization_config = {"quant_method": "mxfp4"}
    config.save_pretrained(tmp_path)
    save_file(weights, str(tmp_path / "model.safetensors"))

    results = []
    for compressed in (False, True):

        def check_resident_scales(model, compressed=compressed):
            layers = [m for m in model.modules() if isinstance(m, RoutedExperts)]
            assert len(layers) == 2
            pointers = []
            for layer in layers:
                assert isinstance(layer.quant_method, Mxfp4MoEMethod)
                assert layer.quant_method.mxfp4_backend == Mxfp4MoeBackend.B12X_MXFP4_MXFP8
                assert layer.w13_weight_scale.numel() == 0
                assert layer.w2_weight_scale.numel() == 0
                prepared = layer._b12x_prepared_experts._impl
                inline = intermediate % 128 == 64
                assert (prepared.mxfp4_csf_inline is not None) == (compressed and inline)
                assert (prepared.mxfp4_csf is not None) == (compressed and not inline)
                pointers.append(
                    (
                        prepared.w1_blockscale.data_ptr(),
                        prepared.w2_blockscale.data_ptr(),
                    )
                )
            if compressed:
                assert pointers[0] == pointers[1]

        with sonar_runner(
            str(tmp_path),
            dtype="bfloat16",
            moe_backend="b12x",
            skip_tokenizer_init=True,
            enable_flashinfer_autotune=False,
            max_model_len=32,
            max_num_seqs=1,
            max_num_batched_tokens=32,
            kv_cache_memory_bytes=16 << 20,
            # The model is tiny. Unified-memory GPUs cannot provide the default
            # utilization at startup.
            gpu_memory_utilization=0.5,
            seed=29,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4]},
            kernel_config={"enable_compressed_scales": compressed},
        ) as llm:
            llm.apply_model(check_resident_scales)
            completion = (
                llm.get_llm()
                .generate(
                    [{"prompt_token_ids": [1]}],
                    SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=4),
                )[0]
                .outputs[0]
            )
            assert len(completion.token_ids) == 4
            results.append(
                (
                    completion.token_ids,
                    [{token: value.logprob for token, value in step.items()} for step in completion.logprobs],
                )
            )
    assert results[0] == results[1]


@pytest.mark.parametrize(
    "hidden,intermediate,activation,dtype,expected",
    [
        (256, 192, MoEActivation.SILU, torch.bfloat16, True),
        (256, 256, MoEActivation.SILU, torch.bfloat16, True),
        (4096, 1024, MoEActivation.SILU, torch.bfloat16, True),
        (256, 224, MoEActivation.SILU, torch.bfloat16, False),
        (8192, 192, MoEActivation.SILU, torch.bfloat16, False),
        (256, 8192, MoEActivation.SILU, torch.bfloat16, False),
        (256, 192, MoEActivation.SITU, torch.bfloat16, False),
        (256, 192, MoEActivation.SILU, torch.float16, False),
        (256, 256, MoEActivation.SITU, torch.bfloat16, True),
        (256, 256, MoEActivation.SILU, torch.float16, True),
    ],
)
def test_mxfp4_csf_requires_unpadded_scale_geometry(hidden, intermediate, activation, dtype, expected):
    config = make_dummy_moe_config(
        hidden_dim=hidden,
        intermediate_size=intermediate,
        activation=activation,
        in_dtype=dtype,
    )
    # Only the shape decides; the backend is selected only where b12x runs.
    assert mxfp4_oracle.mxfp4_backend_supports_csf_scales(Mxfp4MoeBackend.B12X_MXFP4_MXFP8, config) == expected
    assert not mxfp4_oracle.mxfp4_backend_supports_csf_scales(Mxfp4MoeBackend.B12X_MXFP4_BF16, config)


@pytest.mark.skipif(
    not _has_b12x_moe() or not _has_b12x_csf(),
    reason="requires b12x MXFP4 CSF kernels on SM120/SM121",
)
@pytest.mark.parametrize("intermediate", [192, 256])
@pytest.mark.parametrize("tokens,topk", [(1, 2), (3, 1), (7, 1), (64, 2)])
@torch.inference_mode()
def test_b12x_mxfp4_resident_scales_match_plain_scales(intermediate, tokens, topk, monkeypatch, workspace_init):
    """CSF preserves scales and outputs for cached live capacities and graph replays."""
    from sonar.v1.worker.workspace import lock_workspace

    monkeypatch.setenv("B12X_W4A8_CSF_INLINE", str(int(intermediate % 128 == 64)))
    set_random_seed(29)
    num_experts, hidden = 8, 256
    config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
    )
    backend = Mxfp4MoeBackend.B12X_MXFP4_MXFP8
    weights = [
        torch.randint(256, shape, device="cuda", dtype=torch.uint8)
        for shape in (
            (num_experts, 2 * intermediate, hidden // 2),
            (num_experts, hidden, intermediate // 2),
        )
    ]
    scales = [
        torch.randint(118, 122, (*w.shape[:2], w.shape[2] // 16), device="cuda", dtype=torch.uint8) for w in weights
    ]
    kernels, layers = [], []
    with set_current_sonar_config(SonarConfig()):
        for compressed in (False, True):
            layer = torch.nn.Module()
            layer.activation = MoEActivation.SILU
            layer.apply_router_weight_on_input = False
            for name, value in zip(
                ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"),
                (*weights, *scales),
            ):
                layer.register_parameter(name, torch.nn.Parameter(value.clone(), requires_grad=False))
            quant = mxfp4_oracle.make_mxfp4_moe_quant_config(backend, layer.w13_weight_scale, layer.w2_weight_scale)
            kernel_config = KernelConfig(enable_compressed_scales=compressed)
            with set_current_sonar_config(SonarConfig(kernel_config=kernel_config)):
                kernel = mxfp4_oracle.make_mxfp4_moe_kernel(quant, config, B12xExperts, backend)
            kernel.fused_experts.process_weights_after_loading(layer)
            kernels.append(kernel)
            layers.append(layer)

        plain_experts = kernels[0].fused_experts
        resident_experts = kernels[1].fused_experts
        assert isinstance(plain_experts, B12xExperts)
        assert isinstance(resident_experts, B12xExperts)
        plain = plain_experts._prepared()._impl
        resident = resident_experts._prepared()._impl
        inline = intermediate % 128 == 64
        assert (resident.mxfp4_csf_inline is not None) == inline
        assert layers[1].w13_weight_scale.numel() == layers[1].w2_weight_scale.numel() == 0

        if inline:
            assert resident.mxfp4_csf is None
        else:
            assert resident.mxfp4_csf is not None
            resident.mxfp4_csf.decode(
                torch.arange(num_experts, device="cuda", dtype=torch.int32),
                resident.w1_blockscale,
                resident.w2_blockscale,
            )
        for expanded, expected in zip(
            (resident.w1_blockscale, resident.w2_blockscale),
            (plain.w1_blockscale, plain.w2_blockscale),
        ):
            assert torch.equal(expanded.view(torch.uint8), expected.view(torch.uint8))
        with pytest.raises(NotImplementedError, match="reloading"):
            kernels[1].fused_experts.process_weights_after_loading(layers[1])

        for experts, layer in zip((plain_experts, resident_experts), layers):
            experts.warmup_launches(layer, token_counts=(1, 64))

        def reject_runtime_preparation(*args, **kwargs):
            pytest.fail("a new live batch tried to prepare kernels during inference")

        monkeypatch.setattr(get_b12x_preparation(), "prepare_default", reject_runtime_preparation)

        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(tokens * topk, device="cuda", dtype=torch.int32)
        ids = ids.view(tokens, topk).remainder(num_experts)
        routing = torch.full((tokens, topk), 1.0 / topk, device="cuda")

        def apply(index):
            return kernels[index].apply(
                hidden_states=x,
                w1=layers[index].w13_weight,
                w2=layers[index].w2_weight,
                topk_weights=routing,
                topk_ids=ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

        def assert_outputs_match(csf_out, plain_out):
            if inline:
                torch.testing.assert_close(csf_out, plain_out, rtol=0, atol=0)
                return
            torch.testing.assert_close(csf_out, plain_out, atol=2e-3, rtol=2e-2)
            cosine = torch.nn.functional.cosine_similarity(
                csf_out.float().flatten(), plain_out.float().flatten(), dim=0
            )
            assert cosine > 0.9999

        expected = apply(0)
        assert torch.isfinite(expected).all() and torch.count_nonzero(expected)
        assert_outputs_match(apply(1), expected)
        lock_workspace()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            output = apply(1)
        for _ in range(2):
            x.neg_()
            ids.add_(2).remainder_(num_experts)
            resident.w1_blockscale.view(torch.uint8).fill_(0x7F)
            resident.w2_blockscale.view(torch.uint8).fill_(0x7F)
            graph.replay()
            assert_outputs_match(output, apply(0))
        graph.reset()


def _decode_mxfp4_csf_scales(fixed: torch.Tensor, exceptions: torch.Tensor, cols: int) -> torch.Tensor:
    """Rebuild one CPU `[rows, cols]` E8M0 matrix from its b12x planes."""
    if (
        fixed.dtype != torch.uint8
        or fixed.dim() != 2
        or fixed.shape[0] == 0
        or exceptions.dtype != torch.uint32
        or not 1 <= cols <= 255
        or fixed.shape[0] * MXFP4_CSF_ROWS * cols > 1 << 24
    ):
        raise ValueError("Invalid MXFP4 CSF planes")
    row_bytes = -(-cols // 8)
    if fixed.shape[1] != MXFP4_CSF_ROWS * (1 + row_bytes):
        raise ValueError("MXFP4 CSF fixed plane does not match the column count")
    rows = fixed.shape[0] * MXFP4_CSF_ROWS
    planes = fixed.numpy()
    bases = planes[:, :MXFP4_CSF_ROWS].reshape(rows, 1).astype(np.int16)
    bits = np.unpackbits(planes[:, MXFP4_CSF_ROWS:].reshape(rows, row_bytes), axis=1, bitorder="little")[:, :cols]
    out = (bases + bits).reshape(-1)
    if (out > 255).any():
        raise ValueError("MXFP4 CSF selector exceeds the byte range")
    out = out.astype(np.uint8)
    words = exceptions.reshape(-1).numpy()
    positions = words & 0xFFFFFF
    if positions.size and (positions[-1] >= rows * cols or (positions[1:] <= positions[:-1]).any()):
        raise ValueError("CSF exception positions must be increasing and in range")
    out[positions] = (words >> 24).astype(np.uint8)
    return torch.from_numpy(out.reshape(rows, cols))


def _mxfp4_scales(experts: int, rows: int, cols: int, seed: int = 0) -> np.ndarray:
    """E8M0 bytes clustered on two neighbours, as in real checkpoints, plus outliers."""
    rng = np.random.default_rng(seed)
    shape = (experts, rows, cols)
    raw = 118 + rng.binomial(1, 0.4, shape)
    outliers = rng.random(shape) < 0.02
    raw[outliers] += rng.integers(-5, 6, int(outliers.sum()))
    return raw.astype(np.uint8)


_CSF_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device"),
    ),
]


@pytest.mark.parametrize("device", _CSF_DEVICES)
@pytest.mark.parametrize("rows, cols", [(16, 1), (32, 7), (64, 90), (16, 255)])
def test_mxfp4_csf_round_trips(rows, cols, device):
    raw = _mxfp4_scales(3, rows, cols)
    fixed, exceptions = encode_mxfp4_csf_scales(torch.from_numpy(raw).to(device))

    row_bytes = -(-cols // 8)
    for expert in range(3):
        assert fixed[expert].dtype == torch.uint8
        assert fixed[expert].shape == (rows // 16, 16 * (1 + row_bytes))
        assert exceptions[expert].dtype == torch.uint32
        decoded = _decode_mxfp4_csf_scales(fixed[expert], exceptions[expert], cols)
        assert np.array_equal(decoded.numpy(), raw[expert])


def test_mxfp4_csf_picks_the_window_with_fewest_exceptions():
    # Every row holds only two neighbouring bytes, so no exceptions are needed,
    # including at the top of the byte range.
    raw = np.empty((1, 32, 10), dtype=np.uint8)
    raw[0, :16] = [120, 121] * 5
    raw[0, 16:] = [254, 255] * 5
    fixed, exceptions = encode_mxfp4_csf_scales(torch.from_numpy(raw))
    assert exceptions[0].numel() == 0
    assert list(fixed[0][0, :16]) == [120] * 16
    assert list(fixed[0][1, :16]) == [254] * 16
    assert torch.equal(
        fixed[0][0, 16:].reshape(16, 2),
        torch.tensor([[0xAA, 0x02]], dtype=torch.uint8).expand(16, 2),
    )
    decoded = _decode_mxfp4_csf_scales(fixed[0], exceptions[0], 10)
    assert np.array_equal(decoded.numpy(), raw[0])


@pytest.mark.parametrize("device", _CSF_DEVICES)
def test_mxfp4_csf_keeps_arbitrary_bytes_exact(device):
    raw = np.random.default_rng(1).integers(0, 256, (2, 32, 33), dtype=np.uint8)
    fixed, exceptions = encode_mxfp4_csf_scales(torch.from_numpy(raw).to(device))
    for expert in range(2):
        words = exceptions[expert].numpy()
        assert (np.diff(words & 0xFFFFFF) > 0).all()
        decoded = _decode_mxfp4_csf_scales(fixed[expert], exceptions[expert], 33)
        assert np.array_equal(decoded.numpy(), raw[expert])


def test_mxfp4_csf_encodes_experts_in_chunks(monkeypatch):
    raw = _mxfp4_scales(5, 32, 9, seed=3)
    whole = encode_mxfp4_csf_scales(torch.from_numpy(raw))
    # A one-byte budget encodes one expert per chunk.
    monkeypatch.setattr(mxfp4_csf, "_MAX_HISTOGRAM_BYTES", 1)
    chunked = encode_mxfp4_csf_scales(torch.from_numpy(raw))
    for planes, expected in zip(chunked, whole):
        assert len(planes) == len(expected) == 5
        for actual, reference in zip(planes, expected):
            assert actual.dtype == reference.dtype
            assert torch.equal(actual.to(torch.int64), reference.to(torch.int64))


@pytest.mark.parametrize("shape", [(1, 15, 4), (1, 16, 256), (16, 4), (0, 16, 4), (1, 0, 4)])
def test_mxfp4_csf_rejects_unsupported_shapes(shape):
    with pytest.raises(ValueError):
        encode_mxfp4_csf_scales(torch.zeros(shape, dtype=torch.uint8))
