# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from collections.abc import Iterable
from math import lcm, prod

import torch

from sonar.config import SonarConfig, get_layers_from_sonar_config
from sonar.model_executor.layers.attention_layer_base import AttentionLayerBase
from sonar.utils.math_utils import round_up
from sonar.utils.torch_utils import get_dtype_size
from sonar.v1.attention.backend import AttentionBackend
from sonar.v1.attention.backends.registry import MambaAttentionBackendEnum
from sonar.v1.attention.selector import get_mamba_attn_backend
from sonar.v1.core.single_type_kv_cache_manager import MambaManager
from sonar.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec


class MambaBase(AttentionLayerBase):
    """Base class for Mamba-like layers which support the v1 engine.
    Inherit from this class if you implement a custom layer.
    """

    # Contains the KV cache (mamba state) for the layer
    # in the shape specified by `self.get_state_shape`.
    kv_cache: tuple[torch.Tensor, ...]
    # Every Mamba layer must support verification without per-draft states
    # before its model can declare SupportsCompactSpecState.
    supports_compact_spec_state: bool = False
    use_replayssm: bool = False
    use_flashinfer_replayssm: bool = False
    use_replayssm_trackers: bool = False
    state_alignment: int = 1
    _replayssm_ring_start: torch.Tensor
    _replayssm_prev_num_accepted: torch.Tensor

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Unpack a raw `[B, 1, 1, C]` int8 page view into per-state views.

        Each block's `C` bytes hold the layer's states (e.g. conv, ssm)
        packed by dtype/shape with the layer's state alignment.
        """
        pages = kv_cache.squeeze(dim=(1, 2))
        states: list[torch.Tensor] = []
        offset = 0
        for shape, dtype in zip(self.get_state_shape(), self.get_state_dtype()):
            nbytes = prod(shape) * get_dtype_size(dtype)
            state = pages[:, offset : offset + nbytes].view(dtype)
            states.append(state.view(-1, *shape))
            offset += round_up(nbytes, self.state_alignment)
        self.kv_cache = tuple(states)

    @abstractmethod
    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        """Defines the shape of the state.
        For mamba layers this is usually a (conv_state, ssm_state) tuple.
        In this case, returns (conv_state_shape, ssm_state_shape).
        """
        pass

    @property
    @abstractmethod
    def mamba_type(self) -> MambaAttentionBackendEnum:
        pass

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return False

    @abstractmethod
    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        pass

    def get_prefill_checkpoint_alignment(self) -> int | None:
        """Token alignment of the checkpoint offsets this layer can export from
        inside a prefill, if any; with prefix caching, the platform makes Mamba blocks
        multiples of it.
        """
        return None

    def get_kv_cache_checkpoint_alignment(self, sonar_config: SonarConfig) -> int | None:
        """Token alignment of the prefill checkpoints this layer's KV cache
        reserves a block for, or None to reserve none. Read by both the KV
        cache manager config and the layer's metadata builder.
        """
        return None

    def get_kv_cache_config(self, sonar_config: SonarConfig) -> KVCacheLayerConfig | None:
        mamba_block_size = sonar_config.cache_config.mamba_block_size
        assert mamba_block_size is not None
        page_size_padded = sonar_config.cache_config.mamba_page_size_padded
        spec = MambaSpec(
            shapes=tuple(self.get_state_shape()),
            dtypes=self.get_state_dtype(),
            state_alignment=self.state_alignment,
            block_stride_alignment=self.state_alignment,
            block_size=mamba_block_size,
            page_size_padded=page_size_padded,
            mamba_type=self.mamba_type,
            tp_replicated=self.is_kv_cache_tp_replicated,
        )
        checkpoint_alignment = self.get_kv_cache_checkpoint_alignment(sonar_config)
        return MambaManager.layer_config(
            spec,
            enable_prefix_caching=sonar_config.cache_config.enable_prefix_caching,
            num_speculative_blocks=get_mamba_num_speculative_blocks(sonar_config),
            num_prefill_checkpoint_blocks=int(checkpoint_alignment is not None),
            prefill_checkpoint_alignment=checkpoint_alignment,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this Mamba layer."""
        return get_mamba_attn_backend(self.mamba_type)


def get_mamba_num_speculative_blocks(sonar_config: SonarConfig) -> int:
    """State blocks each request reserves for draft tokens."""
    # ReplaySSM verifies the whole window off one checkpoint, so it never
    # writes the baseline's per-draft-token state slots.
    if sonar_config.cache_config.use_replayssm:
        return 0
    return sonar_config.num_speculative_tokens


def get_kv_cache_checkpoint_alignment(sonar_config: SonarConfig, layer_names: list[str]) -> int | None:
    """The checkpoint alignment the Mamba layers in `layer_names` share."""
    alignments = {
        layer.get_kv_cache_checkpoint_alignment(sonar_config)
        for layer in get_layers_from_sonar_config(
            sonar_config,
            MambaBase,  # type: ignore[type-abstract]
            layer_names,
        ).values()
    }
    assert len(alignments) <= 1, f"Mixed checkpoint alignments: {alignments}"
    return alignments.pop() if alignments else None


def get_mamba_prefill_checkpoint_alignment(sonar_config: SonarConfig) -> int | None:
    """LCM of the Mamba layers' prefill checkpoint alignments.

    None unless every Mamba layer declares one: the scheduler takes internal
    checkpoints only when every Mamba group can export them.
    """
    alignment = 1
    for layer in get_layers_from_sonar_config(
        sonar_config,
        MambaBase,  # type: ignore[type-abstract]
    ).values():
        layer_alignment = layer.get_prefill_checkpoint_alignment()
        if layer_alignment is None:
            return None
        alignment = lcm(alignment, layer_alignment)
    return alignment


def get_mamba_prefill_checkpoint_grid(sonar_config: SonarConfig) -> int:
    """Token grid every Mamba layer keeps its prefill checkpoint offsets on.

    Prefix-cache boundaries, made multiples of the layers' checkpoint alignment
    (the platform already keeps blocks on it). The scheduler checks offsets
    against one alignment, so every Mamba spec must use this one.
    """
    alignment = get_mamba_prefill_checkpoint_alignment(sonar_config)
    assert alignment is not None
    cache_config = sonar_config.cache_config
    if cache_config.prefix_match_unit is not None:
        return lcm(cache_config.prefix_match_unit, alignment)
    assert cache_config.mamba_block_size is not None
    return cache_config.mamba_block_size
