# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA attention backend for sm89 (Ada, e.g. RTX 4090) GPUs.

The stock DeepSeek sparse attention stack is kernel-gated to sm90+; this
backend drives the dedicated sm89 CUDA ops instead. The KV cache must use the
`fp8_ds_mla` 656-byte-per-token layout (see flashmla_sparse for the format).
The forward kernel gathers rows directly from the fp8 pool by physical slot
for decode and prefill-extend alike, so there is no separate bf16 prefill
path and no upconvert workspace.
"""

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

import sonar.envs as envs
from sonar import _custom_ops as ops
from sonar.config import SonarConfig, get_current_sonar_config
from sonar.config.cache import CacheDType
from sonar.logger import init_logger
from sonar.platforms import current_platform
from sonar.platforms.interface import DeviceCapability
from sonar.utils.torch_utils import np_to_pinned_tensor
from sonar.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
    SparseMLAAttentionImpl,
)
from sonar.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from sonar.v1.attention.backends.utils import split_decodes_and_prefills
from sonar.v1.kv_cache_interface import AttentionSpec, KVCacheLayout
from sonar.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from sonar.model_executor.models.deepseek_v2 import Indexer

logger = init_logger(__name__)


@cache
def use_sm89_dsa() -> bool:
    """Whether the sm89 DeepSeek sparse attention kernels should be used.

    The sparse-indexer logits and metadata paths key off this, so non-sm89
    builds are unaffected.
    """
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability((8, 9))
        and ops.supports_sm89_dsa()
        and not envs.SONAR_DISABLE_SM89_DSA
    )


class Sm89MLASparseBackend(AttentionBackend):
    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Native SM89 kernels flatten the packed token pool across blocks.
        return (KVCacheLayout.LBHNC,)

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    # No bf16 cache path; the forward kernel reads the fp8_ds_mla pool
    # directly, so `--kv-cache-dtype fp8_ds_mla` (or `fp8`) is required.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [64]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return align_blocks_to_rows(spec, 64)

    @staticmethod
    def get_name() -> str:
        return "SM89_MLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["Sm89MLASparseMetadataBuilder"]:
        return Sm89MLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[SparseMLAAttentionImpl[Any]]:
        return Sm89MLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V3.2 layout, 512 NoPE + 64 RoPE = 576.
        return [576]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return (capability.major, capability.minor) == (8, 9)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if envs.SONAR_DISABLE_SM89_DSA:
            return "SM89 MLA Sparse is disabled via SONAR_DISABLE_SM89_DSA"

        if not ops.supports_sm89_dsa():
            return "sm89 DSA kernels are not compiled into this build"

        from sonar.config import get_current_sonar_config_or_none

        sonar_config = get_current_sonar_config_or_none()
        if sonar_config is not None and sonar_config.model_config is not None:
            hf_config = sonar_config.model_config.hf_config
            if not hasattr(hf_config, "index_topk"):
                return "SM89 MLA Sparse requires model with index_topk"
        return None


@dataclass
class Sm89MLASparseMetadata(AttentionMetadata):
    num_reqs: int
    max_query_len: int
    max_seq_len: int

    num_actual_tokens: int  # Number of tokens excluding padding.
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor

    block_table: torch.Tensor
    req_id_per_token: torch.Tensor
    seq_lens: torch.Tensor
    num_decodes: int
    num_prefills: int
    num_decode_tokens: int
    block_size: int = 64
    topk_tokens: int = 2048
    cp_kv_cache_interleave_size: int = 1
    pcp_partitioned: bool = False


class Sm89MLASparseMetadataBuilder(AttentionMetadataBuilder[Sm89MLASparseMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    requires_block_table_width = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        sonar_config: SonarConfig,
        device: torch.device,
        *,
        block_table_width: int,
    ) -> None:
        self.sonar_config = sonar_config
        self.layer_names = layer_names
        self.kv_cache_spec = kv_cache_spec
        self.model_config = sonar_config.model_config
        self.device = device

        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

        self.topk_tokens = sonar_config.model_config.hf_config.index_topk
        self.req_id_per_token_buffer = torch.empty(
            (sonar_config.scheduler_config.max_num_batched_tokens,),
            dtype=torch.int32,
            device=device,
        )
        parallel_config = sonar_config.parallel_config
        if parallel_config.decode_context_parallel_size > 1:
            self._warmup_dcp_kernels(block_table_width)

    def _warmup_dcp_kernels(self, block_table_width: int) -> None:
        """Pre-compile the Triton index-conversion kernel variants used under DCP.

        The startup profile/capture dummy runs never execute the sparse
        prefill branches (they carry no attention metadata), so without this
        the first real prefill pays the Triton JIT for each kernel variant,
        serialized across pipeline stages. Token count only enters the launch
        grid, never the compile key, so a single 1-token launch per variant
        covers every batch shape. All dummy indices are -1 (invalid), so the
        kernels write only -1 sentinels into throwaway buffers.
        """
        from sonar.distributed import get_dcp_group

        try:
            device = self.device
            parallel_config = self.sonar_config.parallel_config
            block_size = self.kv_cache_spec.block_size
            num_topk = self.topk_tokens
            req_id = torch.zeros(1, dtype=torch.int32, device=device)
            block_table = torch.zeros((1, block_table_width), dtype=torch.int32, device=device)
            indices = torch.full((1, num_topk), -1, dtype=torch.int32, device=device)
            # Decode/mixed DCP filter + compact conversion; mirrors forward_mqa
            # (also warmed by CUDA graph capture, kept for enforce-eager runs).
            block_n = num_topk if num_topk & (num_topk - 1) == 0 else 128
            triton_filter_and_convert_dcp_index(
                req_id,
                block_table,
                indices,
                dcp_size=parallel_config.decode_context_parallel_size,
                dcp_rank=get_dcp_group().rank_in_group,
                cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
                BLOCK_SIZE=block_size,
                NUM_TOPK_TOKENS=num_topk,
                BLOCK_N=block_n,
                compact_valid_to_front=True,
                return_valid_counts=True,
            )
        except Exception:
            logger.warning(
                "sm89 DCP Triton kernel warmup failed; kernels will be JIT-compiled on first use instead.",
                exc_info=True,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Sm89MLASparseMetadata:
        cm = common_attn_metadata
        num_tokens = cm.num_actual_tokens
        starts = np.asarray(cm.query_start_loc_cpu, dtype=np.int32)
        seg_lengths = np.diff(starts)
        req_id_per_token = np.repeat(np.arange(seg_lengths.shape[0], dtype=np.int32), seg_lengths)
        # Zero-fill for cudagraphs
        self.req_id_per_token_buffer.fill_(0)
        self.req_id_per_token_buffer[: req_id_per_token.shape[0]].copy_(
            np_to_pinned_tensor(req_id_per_token), non_blocking=True
        )

        # Match the indexer split for MQA routing and DCP merging.
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            cm,
            decode_threshold=self.reorder_batch_threshold or 1,
            require_uniform=True,
        )

        return Sm89MLASparseMetadata(
            num_reqs=cm.num_reqs,
            max_query_len=cm.max_query_len,
            max_seq_len=cm.max_seq_len,
            num_actual_tokens=num_tokens,
            query_start_loc=cm.query_start_loc,
            slot_mapping=cm.slot_mapping,
            block_table=cm.block_table_tensor,
            req_id_per_token=self.req_id_per_token_buffer[:num_tokens],
            seq_lens=cm.seq_lens,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk_tokens,
            cp_kv_cache_interleave_size=(self.sonar_config.parallel_config.cp_kv_cache_interleave_size),
            num_decode_tokens=num_decode_tokens,
            pcp_partitioned=cm.pcp_partitioned,
        )


class Sm89MLASparseImpl(SparseMLAAttentionImpl[Sm89MLASparseMetadata]):
    # The kernel emits a natural-log LSE (lse_base_on_e default), which the
    # DCP cross-rank softmax combine consumes.
    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True

    def get_fp8_ds_mla_row_bytes(self) -> int:
        return 656

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args: Any,
    ) -> None:
        unsupported_features = [alibi_slopes, sliding_window, logits_soft_cap]
        if any(unsupported_features):
            raise NotImplementedError("Sm89MLASparseImpl does not support alibi, sliding window, or logits soft cap.")
        if kv_cache_dtype != "fp8_ds_mla":
            raise NotImplementedError(
                "SM89 MLA Sparse requires the fp8_ds_mla KV cache layout; launch with --kv-cache-dtype fp8_ds_mla."
            )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_lora_rank: int = mla_args["kv_lora_rank"]
        self.softmax_scale = float(scale)
        # The indexer carries the shared buffer for normal layers and tests;
        # the explicitly-passed buffer covers backbone skip layers, whose
        # indexer is not constructed (see deepseek_v2.py).
        self.topk_indices_buffer: torch.Tensor | None = (
            indexer.topk_indices_buffer if indexer is not None else topk_indices_buffer
        )
        assert self.topk_indices_buffer is not None, "Indexer or topk_indices_buffer required for sparse MLA"
        # The kernel takes a bf16 query and dequantizes KV internally.
        self.supports_quant_query_input = False

        sonar_config = get_current_sonar_config()
        max_tokens = sonar_config.scheduler_config.max_num_batched_tokens
        (self.q_concat_buffer,) = current_workspace_manager().get_simultaneous(
            ((max_tokens, num_heads, head_size), torch.bfloat16),
        )

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: Sm89MLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q = self.q_concat_buffer[: ql_nope.shape[0]]
            ops.concat_mla_q(ql_nope, q_pe, q)

        num_actual_toks = q.shape[0]
        kv_pool, block_stride_rows = flat_kv_row_view(kv_c_and_k_pe_cache.view(torch.uint8), attn_metadata.block_size)

        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_actual_toks]
        topk_lens: torch.Tensor | None = None
        if self.dcp_world_size > 1:
            # Keep only the slots this DCP rank owns, mapped to local physical
            # cache slots and compacted to a per-row prefix (tail -1). The
            # per-token valid counts go to the kernel as topk_lens so it stops
            # after the owned prefix (~topk/dcp_world_size slots) instead of
            # scanning all topk candidates. BLOCK_N == topk compacts each row
            # in a single tile, which keeps the prefix in column order and the
            # pass run-to-run deterministic (the multi-tile atomic slot
            # allocator would not); fall back to the default tile width if
            # topk is not a power of two (tl.arange constraint).
            num_topk = topk_indices.shape[1]
            block_n = num_topk if num_topk & (num_topk - 1) == 0 else 128
            topk_indices, topk_lens = triton_filter_and_convert_dcp_index(
                attn_metadata.req_id_per_token[:num_actual_toks],
                attn_metadata.block_table,
                topk_indices,
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=num_topk,
                BLOCK_N=block_n,
                compact_valid_to_front=True,
                return_valid_counts=True,
            )
        else:
            # Per-request token indices -> physical cache slots. -1 padding
            # stays -1; the kernel zero-outputs fully masked rows, so no
            # valid-count side channel is needed.
            topk_indices = triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[:num_actual_toks],
                attn_metadata.block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
            )

        # Under DCP the caller all-gathers q across the group in the head dim,
        # so q carries num_heads * dcp_world_size heads; size outputs from q.
        num_heads = q.shape[1]
        attn_out = q.new_empty((num_actual_toks, num_heads, self.kv_lora_rank))
        lse = q.new_empty((num_actual_toks, num_heads), dtype=torch.float32)
        # topk_lens (like the converted indices) is allocated per call, so
        # under CUDA-graph capture it lives in the graph pool and the captured
        # conversion kernels rewrite it on every replay, same as attn_out/lse.
        ops.sm89_sparse_mla_fwd(q, kv_pool, topk_indices, attn_out, lse, self.softmax_scale, topk_lens)
        return attn_out, lse if self.need_to_return_lse_for_decode else None

