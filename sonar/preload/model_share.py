# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified engine for sharing and loading post-processed model weights."""

from collections.abc import Callable, Iterable
from contextlib import ExitStack, suppress
from weakref import WeakKeyDictionary

import torch

from sonar.config import ModelConfig, SonarConfig
from sonar.distributed.parallel_state import (
    get_dp_group,
    get_pp_group,
    get_tp_group,
)
from sonar.logger import init_logger
from sonar.platforms import current_platform
from sonar.preload.ipc_backends.base import IPCBackendBase, StorageRecord
from sonar.preload.protocol import WeightCacheState, check_weight_cache_loader_support
from sonar.preload.transport import Seedable, SeedConfig, SeedTransport
from sonar.preload.utils import (
    build_weight_cache_key,
    collect_tensors,
    export_model_attrs,
)
from sonar.preload.weight_seed.core import acknowledge_lease, get_mover
from sonar.preload.weight_seed.seed import WeightShardSeed
from sonar.preload.weight_seed.utils import build_manifest
from sonar.tracing import instrument

logger = init_logger(__name__)

_WORKER_SHUTDOWN_TIMEOUT_S = 30.0

_PENDING_ASYNC_LOADS: WeakKeyDictionary[torch.nn.Module, Callable[[], None]] = WeakKeyDictionary()


def wait_for_async_model_load(model: torch.nn.Module | None) -> None:
    if model is not None and (finish := _PENDING_ASYNC_LOADS.pop(model, None)):
        finish()


def abort_async_model_load(model: torch.nn.Module | None) -> None:
    with suppress(Exception):
        wait_for_async_model_load(model)


class ModelShareEngine:
    """High-level interface to share or load one rank's weights across peers."""

    def __init__(
        self,
        sonar_config: SonarConfig,
        model_config: ModelConfig,
        seed_config: SeedConfig | None = None,
        *,
        global_rank: int = 0,
        role: str = "target",
        device_index: int | None = None,
        is_draft: bool = False,
        ipc_backend: IPCBackendBase | None = None,
        extra_seedables: Iterable[Seedable] = (),
    ) -> None:
        self.sonar_config = sonar_config
        self.model_config = model_config
        self.is_draft = is_draft
        self.cache_key = build_weight_cache_key(sonar_config, model_config, is_draft=is_draft)
        self.seed = WeightShardSeed(
            cache_key=self.cache_key,
            model_name=model_config.model,
            global_rank=global_rank,
            role=role,
            device_index=device_index,
            ipc_backend=ipc_backend,
        )
        self.transport = SeedTransport([*extra_seedables, self.seed], seed_config)
        self.seed.transport = self.transport

    @classmethod
    def from_config(
        cls,
        sonar_config: SonarConfig,
        model_config: ModelConfig | None = None,
        *,
        export: bool = False,
    ) -> "ModelShareEngine":
        """Create a model share engine from `sonar_config.model_share_config`."""
        config = sonar_config.model_share_config
        if config is None:
            raise ValueError("model_share requires `model_share_config`")
        parallel_config = sonar_config.parallel_config
        if parallel_config.enable_elastic_ep or parallel_config.enable_eplb:
            raise ValueError("model_share does not support elastic EP or EPLB")
        target_model_config = model_config or sonar_config.model_config
        check_weight_cache_loader_support(sonar_config, target_model_config, is_draft=False)
        if export and target_model_config.enable_sleep_mode:
            raise ValueError("model_share export does not support sleep mode")
        dp, pp, tp = get_dp_group(), get_pp_group(), get_tp_group()
        rank = (dp.rank_in_group * pp.world_size + pp.rank_in_group) * tp.world_size + tp.rank_in_group
        device_index = torch.accelerator.current_device_index()
        source = None if export else config.peer_address(rank, torch.accelerator.device_count())
        listen = config.listen_address(rank, device_index) if export else None
        seed_config = SeedConfig(listen=listen, source=source, token=config.resolve_token())
        return cls(
            sonar_config,
            target_model_config,
            seed_config,
            global_rank=rank,
            device_index=device_index,
        )

    @instrument(span_name="Load model")
    def load_model(self, prefix: str = "") -> torch.nn.Module:
        """Fetch this rank's post-processed weights from the configured peer."""
        from sonar.model_executor.model_loader.utils import (
            build_model_from_processed_weights,
        )

        check_weight_cache_loader_support(self.sonar_config, self.model_config, is_draft=self.is_draft)
        payload = self.transport.fetch(self.seed, None)
        assert payload is not None
        manifest, seed = payload["manifest"], payload["seed"]
        device = torch.device(current_platform.device_type, torch.accelerator.current_device_index())
        mover = get_mover(seed["backend"])
        can_overlap = (
            self.sonar_config.speculative_config is None and not self.model_config.word_embeddings_untied_by_checkpoint
        )
        with ExitStack() as stack:
            if can_overlap:
                tensors, wait_copy = mover.fill_async(manifest, seed, device)
                stack.callback(acknowledge_lease, self.transport)
                stack.callback(wait_copy)
            else:
                tensors = mover.fill(manifest, seed, device)
                acknowledge_lease(self.transport)

            model = build_model_from_processed_weights(
                self.sonar_config,
                self.model_config,
                prefix,
                tensors,
                manifest,
                aliases=dict(payload["aliases"]),
                attrs=dict(payload["attrs"]),
                load_config=self.sonar_config.load_config,
            )
            if can_overlap:
                _PENDING_ASYNC_LOADS[model] = stack.pop_all().close
        logger.info("Loaded %d tensors from peer (%s)", len(tensors), seed["backend"])
        return model

    def share(self, target: torch.nn.Module | WeightCacheState) -> None:
        """Register post-processed weights and start serving peers."""
        if isinstance(target, torch.nn.Module):
            wait_for_async_model_load(target)
        if isinstance(target, WeightCacheState):
            state = target
        else:
            tensors, kinds, aliases = collect_tensors(target)
            manifest, storages = build_manifest(tensors, kinds)
            records = [StorageRecord(storage, storage) for storage in storages]
            state = WeightCacheState(manifest, records, aliases, export_model_attrs(target))
        self.seed.state = state
        bound = self.transport.start_listener()
        if bound is not None:
            logger.info(
                "Shared %d weight storage(s) for rank %d on port %d",
                len(state.storages),
                self.seed.global_rank,
                bound[1],
            )

    def shutdown(
        self,
        *,
        drain: Callable[[], None] | None = None,
        timeout_s: float = _WORKER_SHUTDOWN_TIMEOUT_S,
        raise_on_timeout: bool = False,
    ) -> None:
        """Drain active peer copies, unregister movers, and close listener."""
        try:
            self.seed.release(drain=drain, timeout_s=timeout_s, raise_on_timeout=raise_on_timeout)
        finally:
            self.transport.close()
