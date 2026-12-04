# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import pytest
import torch
from transformers import OPTConfig

from sonar.config import CacheConfig, ModelConfig, SchedulerConfig, SonarConfig
from sonar.config.cache import PrefixCacheEviction
from sonar.sampling_params import SamplingParams
from sonar.utils.hashing import sha256
from sonar.v1.core.kv_cache_utils import KVCacheBlock, get_request_block_hasher, init_none_hash
from sonar.v1.core.sched.scheduler import Scheduler
from sonar.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from sonar.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from sonar.v1.request import Request
from sonar.v1.structured_output import StructuredOutputManager

pytestmark = pytest.mark.cpu_test
BLOCK = 16
PAGE = 2 * BLOCK


def request(name: str, *pages: int) -> Request:
    return Request(
        request_id=name,
        prompt_token_ids=[token for token in pages for _ in range(PAGE)] + [0],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


@pytest.fixture
def make_scheduler(tmp_path: Path):
    init_none_hash(sha256)
    OPTConfig(architectures=["OPTForCausalLM"], max_position_embeddings=512).save_pretrained(tmp_path)

    def make(
        eviction: PrefixCacheEviction = "swa_gds",
        *,
        groups: tuple[str, ...] = ("history", "window"),
        policy: str = "fcfs",
        admission: int = 0,
        offload: float | None = None,
        coefficients: tuple[float, float] = (1.0, 0.0),
        retention: int | None = None,
        window_size: int = PAGE,
    ) -> Scheduler:
        config = SonarConfig(
            model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True),
            scheduler_config=SchedulerConfig(
                max_num_seqs=1,
                max_num_batched_tokens=64,
                max_model_len=512,
                watermark=0.0,
                is_encoder_decoder=False,
                policy=policy,
                cache_aware_admission_window=admission,
            ),
            cache_config=CacheConfig(
                block_size=PAGE,
                enable_prefix_caching=True,
                prefix_cache_eviction=eviction,
                prefill_cost_coefficients=coefficients if eviction == "swa_gds" else None,
                kv_offloading_size=offload,
            ),
        )
        config.cache_config.num_gpu_blocks = 64
        register_all_kvcache_specs(config)
        history = MLAAttentionSpec(block_size=PAGE, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
        window = SlidingWindowMLASpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.bfloat16,
            sliding_window=window_size,
        )
        replay = SlidingWindowMLASpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.bfloat16,
            sliding_window=window_size,
            bounded_replay=True,
        )
        ring = CircularBufferSpec(block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
        specs = {"history": history, "window": window, "replay": replay, "ring": ring}
        cache = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec([f"layer{i}"], specs[kind]) for i, kind in enumerate(groups)],
            prefix_cache_retention_interval=retention,
        )
        hash_block_size = specs[groups[0]].block_size if len(groups) == 1 else BLOCK
        return Scheduler(
            config, cache, StructuredOutputManager(config), block_size=PAGE, hash_block_size=hash_block_size
        )

    return make


def publish(scheduler: Scheduler, req: Request, shared: KVCacheBlock | None = None):
    """Publish full history and only the last aligned window, like sparse APC."""
    pool = scheduler.kv_cache_manager.block_pool
    count = (req.num_tokens - 1) // PAGE
    history = pool.get_new_blocks(count - int(shared is not None))
    if shared is not None:
        pool.touch([shared])
        history.insert(0, shared)
    pool.cache_full_blocks(req, history, int(shared is not None), count, PAGE, 0)
    tail = pool.get_new_blocks(2)
    windows = [pool.null_block] * (count * 2 - 2) + tail
    pool.cache_full_blocks(req, windows, len(windows) - 2, len(windows), BLOCK, 1)
    return history, tail


def consume_unused(scheduler: Scheduler) -> list[KVCacheBlock]:
    pool = scheduler.kv_cache_manager.block_pool
    return pool.get_new_blocks(pool.get_num_free_blocks())


@pytest.mark.parametrize("mode,survives", [("lru", False), ("swa_gds", True)])
def test_early_window_release_does_not_strand_waiting_history(make_scheduler, mode, survives):
    scheduler = make_scheduler(mode)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    head = request("head", 1, 2, 3, 4)
    idle = request("idle", 5, 6)
    head_history, head_tail = publish(scheduler, head)
    idle_history, idle_tail = publish(scheduler, idle)
    consume_unused(scheduler)
    # Early window pages age out while the full prefix is still running.
    pool.free_blocks(head_tail)
    pool.free_blocks(idle_tail)
    pool.free_blocks(head_history)
    pool.free_blocks(idle_history)
    scheduler.add_request(head)
    assert manager.get_num_cached_tokens(head) == 4 * PAGE
    pool.get_new_blocks(1)
    assert manager.get_num_cached_tokens(head) == (4 * PAGE if survives else 0)
    if survives:
        # Allocating one block retires the whole victim, not just its window.
        assert all(b.block_hash is None for b in idle_history + idle_tail)
        assert manager.get_num_cached_tokens(idle) == 0
        assert scheduler.swa_gds.num_evicted_units == 1


def test_shared_ancestor_and_queue_head_survive_whole_sibling_eviction(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    head, back = request("head", 1, 2), request("back", 1, 3)
    history_a, tail_a = publish(scheduler, head)
    history_b, tail_b = publish(scheduler, back, shared=history_a[0])
    consume_unused(scheduler)
    pool.free_blocks(tail_a + history_a)
    pool.free_blocks(tail_b + history_b)
    scheduler.add_request(head)
    scheduler.add_request(back)
    pool.get_new_blocks(1)
    assert manager.get_num_cached_tokens(head) == 2 * PAGE
    assert manager.get_num_cached_tokens(back) == 0
    assert history_a[0].block_hash is not None
    assert history_a[0].ref_cnt == 0
    assert all(b.block_hash is None for b in [history_b[1], *tail_b])


def test_running_unit_is_kept_before_inactive_waiter(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    active, waiting = request("active", 1, 2), request("waiting", 1, 3)
    active_history, active_tail = publish(scheduler, active)
    waiting_history, waiting_tail = publish(scheduler, waiting, shared=active_history[0])
    consume_unused(scheduler)
    pool.free_blocks(active_tail)
    pool.free_blocks(waiting_history + waiting_tail)
    scheduler.add_request(waiting)
    pool.get_new_blocks(1)
    assert manager.get_num_cached_tokens(active) == 2 * PAGE
    assert manager.get_num_cached_tokens(waiting) == 0
    assert all(b.ref_cnt == 1 and b.block_hash is not None for b in active_history)
    assert scheduler.swa_gds.num_active_evictions == 0


def test_all_units_active_still_allocate_without_changing_running_references(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    active = request("active", 1, 2)
    history, tail = publish(scheduler, active)
    consume_unused(scheduler)
    pool.free_blocks(tail)
    assert pool.get_new_blocks(1)[0] in tail
    assert all(b.ref_cnt == 1 and b.block_hash is not None for b in history)
    assert all(b.block_hash is None for b in tail)
    assert manager.get_num_cached_tokens(active) == 0
    assert scheduler.swa_gds.num_active_evictions == 1
    # The running request remains usable; on release its now-stranded history
    # is reclaimed as orphans rather than retained indefinitely.
    pool.free_blocks(history)
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert not scheduler.swa_gds.pages
    assert not scheduler.swa_gds.units


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (1, 3, 0, 2), (3, 2, 1, 0)])
def test_publication_waits_for_every_history_and_window_group(make_scheduler, order):
    scheduler = make_scheduler(groups=("history", "window", "history", "window"))
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    req = request("all-groups", 1, 2)
    for position, group in enumerate(order):
        if group % 2 == 0:
            blocks = pool.get_new_blocks(2)
            pool.cache_full_blocks(req, blocks, 0, 2, PAGE, group)
        else:
            blocks = [pool.null_block, pool.null_block, *pool.get_new_blocks(2)]
            pool.cache_full_blocks(req, blocks, 2, 4, BLOCK, group)
        assert manager.get_num_cached_tokens(req) == (2 * PAGE if position == 3 else 0)
        assert sum(u.live for u in scheduler.swa_gds.units.values()) == int(position == 3)


def test_duplicate_copies_and_missing_ancestor_republication(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    req = request("copies", 1, 2)
    history_a, tail_a = publish(scheduler, req)
    history_b, tail_b = publish(scheduler, req)
    policy = scheduler.swa_gds
    assert len(policy.units) == 1
    pool.evict_blocks({history_a[0].block_id, tail_a[-1].block_id})
    assert manager.get_num_cached_tokens(req) == 2 * PAGE
    assert next(iter(policy.units.values())).live
    pool.evict_blocks({history_b[0].block_id})
    assert manager.get_num_cached_tokens(req) == 0
    assert not next(iter(policy.units.values())).live
    # Restore only the missing ancestor; the retained tail becomes usable
    # without needing the rest of the prompt to be published a second time.
    pool.cache_full_blocks(req, history_a, 0, 1, PAGE, 0)
    assert manager.get_num_cached_tokens(req) == 2 * PAGE
    assert next(iter(policy.units.values())).live
    pool.evict_blocks({tail_b[-1].block_id})
    assert manager.get_num_cached_tokens(req) == 0
    assert not policy.units
    pool.cache_full_blocks(req, [pool.null_block, pool.null_block, *tail_a], 3, 4, BLOCK, 1)
    assert manager.get_num_cached_tokens(req) == 2 * PAGE
    assert next(iter(policy.units.values())).live


def test_sparse_mask_never_publishes_incomplete_window(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    req = request("sparse", 1, 2)
    history = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, history, 0, 2, PAGE, 0)
    tail = [pool.null_block, pool.null_block, *pool.get_new_blocks(2)]
    pool.cache_full_blocks(req, tail, 2, 4, BLOCK, 1, block_mask=[False, True])
    assert manager.get_num_cached_tokens(req) == 0
    assert not scheduler.swa_gds.units
    pool.cache_full_blocks(req, tail, 2, 3, BLOCK, 1)
    assert manager.get_num_cached_tokens(req) == 2 * PAGE
    assert next(iter(scheduler.swa_gds.units.values())).live


def test_nested_unit_removal_preserves_deeper_hit(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    short, long = request("short", 1), request("long", 1, 2)
    short_history, short_tail = publish(scheduler, short)
    long_history, long_tail = publish(scheduler, long, shared=short_history[0])
    consume_unused(scheduler)
    pool.free_blocks(short_tail + short_history + long_tail + long_history)
    scheduler.add_request(long)
    pool.get_new_blocks(1)
    assert manager.get_num_cached_tokens(short) == 0
    assert manager.get_num_cached_tokens(long) == 2 * PAGE
    assert short_history[0].block_hash is not None
    assert all(b.block_hash is None for b in short_tail)


def test_reset_only_clears_policy_after_success(make_scheduler):
    scheduler = make_scheduler()
    pool = scheduler.kv_cache_manager.block_pool
    req = request("reset", 1, 2)
    history, tail = publish(scheduler, req)
    policy = scheduler.swa_gds
    assert not scheduler.reset_prefix_cache()
    assert policy.units
    pool.free_blocks(history + tail)
    assert scheduler.reset_prefix_cache()
    assert not policy.units and not policy.pages and not policy.heap
    assert not policy.orphans and policy.clock == 0
    history, tail = publish(scheduler, req)
    assert scheduler.kv_cache_manager.get_num_cached_tokens(req) == 2 * PAGE
    pool.free_blocks(history + tail)


@pytest.mark.parametrize("coefficients,expected", [((1.0, 0.0), "long"), ((1.0, 10000.0), "short")])
def test_prefill_cost_coefficients_change_unit_ranking(make_scheduler, coefficients, expected):
    scheduler = make_scheduler(coefficients=coefficients)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    short, long = request("short", 1), request("long", 2, 3, 4)
    short_history, short_tail = publish(scheduler, short)
    long_history, long_tail = publish(scheduler, long)
    # Add physical copies to the longer unit: linear cost per freed page
    # favors evicting it, whereas quadratic attention cost favors the short one.
    duplicate_history, duplicate_tail = publish(scheduler, long)
    consume_unused(scheduler)
    pool.free_blocks(short_history + short_tail + long_history + long_tail + duplicate_history + duplicate_tail)
    pool.get_new_blocks(1)
    assert manager.get_num_cached_tokens(short if expected == "short" else long) == 0
    survivor = long if expected == "short" else short
    assert manager.get_num_cached_tokens(survivor) == survivor.num_tokens - 1


def test_queue_owner_departure_releases_its_unit(make_scheduler):
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    policy = scheduler.swa_gds
    head, back = request("head", 1, 2), request("back", 3, 4)
    waiting = [head, back]
    policy.waiting = lambda: waiting
    history_a, tail_a = publish(scheduler, head)
    history_b, tail_b = publish(scheduler, back)
    orphan = pool.get_new_blocks(1)
    pool.cache_full_blocks(request("orphan", 5), orphan, 0, 1, PAGE, 0)
    consume_unused(scheduler)
    pool.free_blocks(orphan + history_a + tail_a + history_b + tail_b)
    assert pool.get_new_blocks(1) == orphan
    waiting.pop(0)
    policy.begin_step()
    pool.get_new_blocks(1)
    assert manager.get_num_cached_tokens(head) == 0
    assert manager.get_num_cached_tokens(back) == 2 * PAGE


@pytest.mark.parametrize("retention", [0, 2 * PAGE])
@pytest.mark.parametrize("groups", [("history", "window"), ("history", "window", "ring")])
def test_sparse_manager_publication_keeps_only_reachable_units(make_scheduler, retention, groups):
    scheduler = make_scheduler(retention=retention, groups=groups)
    manager = scheduler.kv_cache_manager
    req = request("sparse-manager", 1, 2, 3, 4)
    assert manager.allocate_slots(req, req.num_tokens) is not None
    manager.cache_blocks(req, req.num_tokens - 1)
    assert manager.get_num_cached_tokens(req) == 4 * PAGE
    expected = {4 * PAGE} if retention == 0 else {2 * PAGE, 4 * PAGE}
    assert {unit.page.end for unit in scheduler.swa_gds.units.values() if unit.live} == expected
    manager.free(req)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"policy": "priority"}, "FCFS"),
        ({"admission": 4}, "FCFS"),
        ({"groups": ("history",)}, "both full-attention"),
        ({"groups": ("history", "replay")}, "cached sliding-window"),
        ({"window_size": 3 * PAGE}, "nonoverlapping"),
    ],
)
def test_reject_incompatible_scheduler_and_layout(make_scheduler, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_scheduler(**kwargs)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({}, "requires prefill_cost_coefficients"),
        ({"enable_prefix_caching": False, "prefill_cost_coefficients": (1.0, 0.0)}, "requires prefix caching"),
        ({"mamba_frontier_checkpoint": True, "prefill_cost_coefficients": (1.0, 0.0)}, "frontier checkpoints"),
        ({"prefill_cost_coefficients": (0.0, 0.0)}, "d > 0"),
        ({"kv_offloading_size": 1, "prefill_cost_coefficients": (1.0, 0.0)}, "without offloading"),
    ],
)
def test_configuration_requires_explicit_valid_cost(kwargs, match):
    with pytest.raises(ValueError, match=match):
        CacheConfig(prefix_cache_eviction="swa_gds", **kwargs)
