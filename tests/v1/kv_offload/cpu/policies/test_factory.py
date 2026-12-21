# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import pytest

from sonar.v1.kv_offload.base import OffloadKey, ReqContext
from sonar.v1.kv_offload.cpu.manager import CPUOffloadingManager
from sonar.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from sonar.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
from sonar.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from sonar.v1.kv_offload.cpu.policies.lru import LRUCachePolicy


class _DummyCachePolicy(CachePolicy):
    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(
        self,
        key: OffloadKey,
        chunk: ChunkStatus,
        position: int | None,
        req_context: ReqContext,
    ) -> None:
        self.chunks[key] = chunk

    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]

    def on_request_finished(
        self,
        keys: Sequence[OffloadKey],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        pass

    def evict(self, n: int, protected: set[OffloadKey]) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        candidates = [
            (key, chunk) for key, chunk in self.chunks.items() if chunk.ref_cnt == 0 and key not in protected
        ][:n]
        if len(candidates) < n:
            return None
        for key, _ in candidates:
            self.remove(key)
        return candidates

    def clear(self) -> None:
        self.chunks.clear()


def test_external_policy_can_ignore_retention():
    policy = _DummyCachePolicy(2)
    ctx = ReqContext(req_id="store")
    oldest, newest = OffloadKey(b"old"), OffloadKey(b"new")
    first, second = ChunkStatus(0), ChunkStatus(1)
    for key, chunk in ((oldest, first), (newest, second)):
        chunk.ref_cnt = 0
        policy.insert(key, chunk, None, ctx)

    first.lease_cnt = 1
    policy.on_retention_changed(oldest, first.retained)

    evicted = policy.evict(1, set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [oldest]
    assert policy.get(oldest) is None
    assert policy.get(newest) is not None


@pytest.fixture(autouse=True)
def restore_cache_policy_registry():
    original = dict(CachePolicyFactory._registry)
    yield
    CachePolicyFactory._registry = original


class TestCachePolicyFactory:
    def test_pre_registered_policies_can_be_imported(self):
        for name in CachePolicyFactory._registry:
            policy_cls = CachePolicyFactory._registry[name]()
            assert issubclass(policy_cls, CachePolicy)

    def test_lru_and_arc_registered(self):
        assert CachePolicyFactory.get_cache_policy_cls("lru") is LRUCachePolicy
        assert CachePolicyFactory.get_cache_policy_cls("arc") is ARCCachePolicy

    def test_register_and_resolve_custom_policy(self):
        CachePolicyFactory.register_cache_policy(
            "dummy",
            "tests.v1.kv_offload.cpu.policies.test_factory",
            "_DummyCachePolicy",
        )
        policy_cls = CachePolicyFactory.get_cache_policy_cls("dummy")
        assert policy_cls is _DummyCachePolicy

        manager = CPUOffloadingManager(num_chunks=4, cache_policy="dummy")
        assert isinstance(manager._policy, _DummyCachePolicy)

    def test_unregistered_policy_raises(self):
        with pytest.raises(ValueError, match="Unknown cache policy"):
            CachePolicyFactory.get_cache_policy_cls("nonexistent")

    def test_duplicate_registration_raises(self):
        with pytest.raises(ValueError, match="is already registered"):
            CachePolicyFactory.register_cache_policy("lru", "some.module", "SomeClass")

    def test_dynamic_load_via_cache_policy_module_path(self):
        policy_cls = CachePolicyFactory.get_cache_policy_cls(
            "_DummyCachePolicy",
            "tests.v1.kv_offload.cpu.policies.test_factory",
        )
        assert policy_cls is _DummyCachePolicy

    def test_manager_resolves_policy_via_module_path(self):
        manager = CPUOffloadingManager(
            num_chunks=4,
            cache_policy="_DummyCachePolicy",
            cache_policy_module_path="tests.v1.kv_offload.cpu.policies.test_factory",
        )
        assert isinstance(manager._policy, _DummyCachePolicy)

    def test_unregistered_policy_without_module_path_raises(self):
        with pytest.raises(ValueError, match="Unknown cache policy"):
            CachePolicyFactory.get_cache_policy_cls("nonexistent", None)
