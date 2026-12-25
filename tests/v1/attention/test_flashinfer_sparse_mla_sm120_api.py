# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behavior checks for FlashInfer SM120 sparse MLA backend selection."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from sonar.config import set_current_sonar_config
from sonar.models.deepseek_v4.nvidia.flashinfer_sparse import (
    required_sm120_sparse_topk,
)
from sonar.platforms.interface import DeviceCapability
from sonar.utils import flashinfer as fi_utils
from sonar.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from sonar.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
)
from sonar.v1.attention.backends.mla.indexer import Glm5NextIndexerBackend, KpoolTailBackend
from sonar.v1.attention.backends.registry import AttentionBackendEnum
from sonar.v1.attention.backends.utils import get_supported_kv_cache_layouts
from sonar.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from sonar.model_executor.layers.linear import ColumnParallelLinear


def _fake_sonar_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type, index_topk=2048),
        ),
    )


def test_sm120_backend_uses_dedicated_backend_name() -> None:
    assert FlashInferMLASparseSM120Backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
    assert AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120.get_class() is FlashInferMLASparseSM120Backend


def test_sm120_dense_prefill_requires_rope_tail(monkeypatch) -> None:
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    sonar_config = _fake_sonar_config("deepseek_v32")
    sonar_config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)

    def build_impl(qk_rope_head_dim: int):
        def fake_common_init(self, *args, **kwargs) -> None:
            self.qk_rope_head_dim = qk_rope_head_dim
            self.topk_indices_buffer = kwargs["topk_indices_buffer"]

        monkeypatch.setattr(
            "sonar.model_executor.layers.attention.sparse_mla_attention."
            "SparseMLACommonImpl.__init__",
            fake_common_init,
        )
        with set_current_sonar_config(sonar_config):
            return FlashInferMLASparseSM120Impl(
                num_heads=64,
                head_size=512 + qk_rope_head_dim,
                scale=1.0,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8_ds_mla",
                logits_soft_cap=None,
                attn_type="decoder",
                kv_sharing_target_layer_name=None,
                q_lora_rank=None,
                kv_lora_rank=512,
                qk_nope_head_dim=128,
                qk_rope_head_dim=qk_rope_head_dim,
                qk_head_dim=128 + qk_rope_head_dim,
                v_head_dim=512,
                kv_b_proj=cast("ColumnParallelLinear", None),
                topk_indices_buffer=torch.empty(1, dtype=torch.int32),
            )

    assert build_impl(qk_rope_head_dim=64).supports_dense_mha_prefill
    assert not build_impl(qk_rope_head_dim=0).supports_dense_mha_prefill


def test_sm120_backend_supports_glm5next_cache_layout() -> None:
    layouts = get_supported_kv_cache_layouts(
        [Glm5NextIndexerBackend, KpoolTailBackend, FlashInferMLASparseSM120Backend]
    )
    assert KVCacheLayout.BLHNC in layouts


def test_v32_glm_sm120_backend_accepts_glm_block_size(
    monkeypatch,
) -> None:
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)

    with set_current_sonar_config(_fake_sonar_config("glm4_moe")):
        invalid_reasons = FlashInferMLASparseSM120Backend.validate_configuration(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=256,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(12, 0),
            attn_type="decoder",
        )

    assert invalid_reasons == []


def test_sm120_dsv4_capability_checks_exact_dispatch_shape(monkeypatch) -> None:
    fake_module = SimpleNamespace(_DECODE_DSV4_DISPATCH=frozenset({(32, 128), (32, 192)}))
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    monkeypatch.setattr(fi_utils, "_get_submodule", lambda _name: fake_module)
    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()

    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 128)
    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 192)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 256)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(16, 192)

    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()


def test_sm120_dsv4_required_topk_tracks_dspark_width() -> None:
    causal = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    dspark = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )

    assert required_sm120_sparse_topk(causal, 128) == 128
    assert required_sm120_sparse_topk(dspark, 128) == 192


@pytest.mark.parametrize("lse_shape", [(2, 4), (2, 4, 1), (2, 1, 4), (1, 2, 4)])
def test_sm120_dcp_kernel_preserves_gathered_heads_and_empty_rank(
    monkeypatch, lse_shape
) -> None:
    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.num_heads = 2
    impl.kv_lora_rank = 8
    impl.qk_nope_head_dim = 8
    impl.qk_rope_head_dim = 0
    impl.scale = 0.5
    impl.kv_scale_format = "arbitrary"
    impl.need_to_return_lse_for_decode = True
    impl._workspace_buffer = torch.empty(1, dtype=torch.uint8)
    q = torch.zeros(2, 4, 8)
    cache = torch.zeros(1, 64, 656, dtype=torch.uint8)
    indices = torch.tensor([[-1, -1], [0, -1]], dtype=torch.int32)
    lengths = torch.tensor([0, 1], dtype=torch.int32)

    def run_kernel(**kwargs):
        assert kwargs["seq_lens"] is lengths
        assert kwargs["return_lse"]
        assert kwargs["out"].shape == (2, 1, 4, 8)
        kwargs["out"].fill_(3)
        return kwargs["out"], torch.full(lse_shape, 5.0)

    monkeypatch.setattr(fi_utils, "flashinfer_trtllm_batch_decode_with_kv_cache_mla", run_kernel)
    output, lse = impl._run_mqa_kernel(q, cache, indices, lengths)
    assert output.shape == (2, 4, 8)
    assert lse is not None and lse.shape == (2, 4)
    assert torch.equal(output[0], torch.zeros_like(output[0]))
    assert torch.isneginf(lse[0]).all()
    assert torch.equal(output[1], torch.full_like(output[1], 3))
    assert torch.equal(lse[1], torch.full_like(lse[1], 5))


def test_sm120_dcp_rejects_unrecognized_lse_shape() -> None:
    with pytest.raises(RuntimeError, match="Unexpected FlashInfer sparse MLA LSE shape"):
        FlashInferMLASparseSM120Impl._normalize_lse(torch.zeros(4, 2), 2, 4)
