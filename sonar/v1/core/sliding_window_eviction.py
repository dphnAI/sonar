# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queue-aware GDS for full history guarded by cached sliding windows.

A live unit is a complete full-attention prefix and the window at its end.
The prefix tree stores shared history once. Subtree counts describe ownership,
not allocator references. Units are retired whole, retaining pages needed by
other units and never freeing a running request's references.
"""

import heapq
import itertools
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sonar.v1.core.hybrid_checkpoint.cost import PrefillCostModel
from sonar.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from sonar.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

if TYPE_CHECKING:
    from sonar.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from sonar.v1.request import Request


@dataclass(eq=False, slots=True)
class _Page:
    key: BlockHash
    end: int
    parent: "_Page | None"
    children: set["_Page"] = field(default_factory=set)
    present: bool = False
    complete: bool = False
    users: int = 0
    unit: "_Unit | None" = None
    sole: "_Unit | None" = None


@dataclass(eq=False, slots=True)
class _Unit:
    page: _Page
    tail: tuple[BlockHash, ...]
    stamp: float
    live: bool = False
    version: int = -1


class SlidingWindowUnitEviction:
    def __init__(
        self,
        coordinator: "KVCacheCoordinator",
        cost: PrefillCostModel,
        waiting: Callable[[], Iterable["Request"]],
    ) -> None:
        self.pool = pool = coordinator.block_pool
        self.cost = cost
        self.waiting = waiting
        pages: list[FullAttentionManager] = []
        tails: list[SlidingWindowManager] = []
        for manager in coordinator.single_type_managers:
            if not manager.kv_cache_spec.prefix_cacheable:
                continue
            if type(manager) not in (FullAttentionManager, SlidingWindowManager) or manager.block_pool is not pool:
                raise ValueError("swa_gds requires full-attention and sliding-window groups in one block pool")
            if manager.kv_cache_group_id in coordinator.drop_eagle_group_ids:
                raise ValueError("swa_gds does not support cached groups with EAGLE block dropping")
            if type(manager) is FullAttentionManager:
                pages.append(manager)
            elif type(manager) is SlidingWindowManager:
                tails.append(manager)
        if not pages or not tails:
            raise ValueError("swa_gds requires both full-attention and cached sliding-window groups")
        self.page_size = pages[0].block_size
        self.tail_size = tails[0].block_size
        self.alignment = coordinator.scheduler_block_size
        self.tail_blocks = tails[0]._contiguous_blocks_for_hit(tails[0].sliding_window, self.tail_size, False)
        if (
            any(m.block_size != self.page_size for m in pages)
            or any(m.block_size != self.tail_size or m.sliding_window != tails[0].sliding_window for m in tails)
            or self.alignment % self.page_size
            or self.alignment % self.tail_size
            or self.tail_blocks < 1
            or self.tail_blocks * self.tail_size > self.alignment
        ):
            raise ValueError("swa_gds requires uniform history pages and nonoverlapping aligned window tails")
        self.page_groups = frozenset(m.kv_cache_group_id for m in pages)
        self.tail_groups = frozenset(m.kv_cache_group_id for m in tails)
        self.pages: dict[BlockHash, _Page] = {}
        # Includes dormant units whose tails remain but whose history is missing.
        self.units: dict[BlockHash, _Unit] = {}
        self.tail_of: dict[BlockHash, _Unit] = {}
        self.orphans: OrderedDict[int, None] = OrderedDict()
        self.heap: list[tuple[tuple[int, float], int, BlockHash]] = []
        self.clock = 0.0
        self.num_evicted_units = 0
        self.num_active_evictions = 0
        self._seq = itertools.count()
        self._places: dict[str, int] = {}
        self._indexed: dict[str, tuple[int, int, list[BlockHash]]] = {}
        self._waiting_hashes: dict[BlockHash, set[str]] = {}
        self._pinned: dict[str, BlockHash] = {}
        self._owners: dict[BlockHash, set[str]] = {}
        self._dirty = True
        if pool.eviction_policy is not None or pool.key_removal_listener is not None or pool.blocks_cached_listener:
            raise ValueError("swa_gds cannot share cache eviction listeners")
        pool.eviction_policy = self
        pool.key_removal_listener = self.keys_removed
        pool.blocks_cached_listener = self.blocks_cached

    def _blocks(self, key: BlockHash, groups: Iterable[int]) -> Iterable[KVCacheBlock]:
        cached = self.pool.cached_block_hash_to_block
        for group in groups:
            yield from cached.get_all_blocks(make_block_hash_with_group_id(key, group))

    def _present(self, key: BlockHash, groups: Iterable[int]) -> bool:
        cached = self.pool.cached_block_hash_to_block
        return all(cached.get_one_block(make_block_hash_with_group_id(key, group)) is not None for group in groups)

    def _path(self, request: "Request", end: int) -> _Page:
        """Intern only missing nodes, never copy a unit's full prefix."""
        stride = self.page_size // self.pool.hash_block_size
        missing: list[tuple[BlockHash, int]] = []
        parent = None
        for index in range(end // self.page_size - 1, -1, -1):
            key = request.block_hashes[(index + 1) * stride - 1]
            parent = self.pages.get(key)
            if parent is not None:
                break
            missing.append((key, (index + 1) * self.page_size))
        for key, position in reversed(missing):
            node = _Page(key, position, parent)
            node.present = self._present(key, self.page_groups)
            node.complete = node.present and (parent is None or parent.complete)
            self.pages[key] = node
            if parent is not None:
                parent.children.add(node)
            parent = node
        assert parent is not None
        return parent

    def blocks_cached(
        self,
        request: "Request",
        blocks: list[KVCacheBlock],
        start: int,
        end: int,
        block_size: int,
        group: int,
        mask: list[bool] | None,
    ) -> None:
        # All groups notify. A unit becomes live only after the last of its
        # history/window groups publishes, regardless of manager iteration order.
        if group in self.page_groups:
            for i in range(start, end):
                block = blocks[i]
                if block.is_null or block.block_hash is None or (mask is not None and not mask[i - start]):
                    continue
                page = self._path(request, (i + 1) * block_size)
                page.present = self._present(page.key, self.page_groups)
                self._complete(page)
                self._orphan(block)
        elif group in self.tail_groups:
            step = self.alignment // block_size
            # A publication may fill the beginning, rather than the last block,
            # of a previously incomplete tail (sparse finished-decode publication).
            first = (start // step + 1) * step
            last = ((end + step - 1) // step) * step
            for boundary in range(first, last + 1, step):
                position = boundary * block_size
                if position // self.pool.hash_block_size > len(request.block_hashes):
                    continue
                key = request.block_hashes[position // self.pool.hash_block_size - 1]
                if key in self.units:
                    continue
                stride = block_size // self.pool.hash_block_size
                tail = tuple(
                    request.block_hashes[(i + 1) * stride - 1] for i in range(boundary - self.tail_blocks, boundary)
                )
                if not all(self._present(t, self.tail_groups) for t in tail):
                    continue
                page = self._path(request, position)
                unit = _Unit(page, tail, self.clock)
                self.units[key] = unit
                page.unit = unit
                for t in tail:
                    self.tail_of[t] = unit
                if page.complete:
                    self._activate(unit)
            for i in range(start, end):
                self._orphan(blocks[i])

    def _complete(self, page: _Page) -> None:
        pending = [page]
        while pending:
            node = pending.pop()
            complete = node.present and (node.parent is None or node.parent.complete)
            if node.complete == complete:
                continue
            node.complete = complete
            if node.unit is not None:
                if complete:
                    self._activate(node.unit)
                else:
                    self._deactivate(node.unit)
            pending.extend(node.children)

    def _first_live(self, page: _Page) -> _Unit:
        while page.unit is None or not page.unit.live:
            if page.sole is not None and page.sole.live:
                return page.sole
            page = next(child for child in page.children if child.users)
        return page.unit

    def _push_descendants(self, page: _Page) -> None:
        # Only the nearest live descendants change their recomputation base.
        pending = list(page.children)
        while pending:
            node = pending.pop()
            if not node.users:
                continue
            if node.unit is not None and node.unit.live:
                self._push(node.unit)
            else:
                pending.extend(node.children)

    def _activate(self, unit: _Unit) -> None:
        if unit.live:
            return
        affected = None
        node: _Page | None = unit.page
        while node is not None:
            if affected is None and node.users == 1:
                affected = node.sole
            node.users += 1
            node.sole = unit if node.users == 1 else None
            node = node.parent
        unit.live = True
        unit.stamp = self.clock
        if affected is not None:
            self._push(affected)
        self._push_descendants(unit.page)
        for request_id in self._waiting_hashes.get(unit.page.key, ()):
            old = self._pinned.get(request_id)
            if old is None or self.units[old].page.end < unit.page.end:
                self._pin(request_id, unit.page.key)
        self._push(unit)

    def _deactivate(self, unit: _Unit) -> list[KVCacheBlock]:
        if not unit.live:
            return []
        unit.live = False
        unit.version = -1
        released = list(self._blocks_for_tail(unit))
        affected = None
        node: _Page | None = unit.page
        while node is not None:
            node.users -= 1
            if not node.users:
                node.sole = None
                released.extend(self._blocks(node.key, self.page_groups))
            elif node.users == 1:
                if affected is None:
                    affected = self._first_live(node)
                node.sole = affected
            node = node.parent
        for request_id in list(self._owners.get(unit.page.key, ())):
            self._unpin(request_id)
            for key in reversed(self._indexed[request_id][2]):
                candidate = self.units.get(key)
                if candidate is not None and candidate.live:
                    self._pin(request_id, key)
                    break
        if affected is not None:
            self._push(affected)
        self._push_descendants(unit.page)
        for block in released:
            self._orphan(block)
        return released

    def _blocks_for_tail(self, unit: _Unit) -> Iterable[KVCacheBlock]:
        for key in unit.tail:
            yield from self._blocks(key, self.tail_groups)

    def _kill(self, unit: _Unit) -> list[KVCacheBlock]:
        released = self._deactivate(unit)
        if not released:
            released = list(self._blocks_for_tail(unit))
        del self.units[unit.page.key]
        unit.page.unit = None
        for key in unit.tail:
            del self.tail_of[key]
        self._prune(unit.page)
        return [block for block in released if self._free(block) and not self._covered(block)]

    def _prune(self, page: _Page) -> None:
        while not page.children and page.unit is None and not any(self._blocks(page.key, self.page_groups)):
            del self.pages[page.key]
            parent = page.parent
            if parent is None:
                break
            parent.children.remove(page)
            page = parent

    def keys_removed(self, keys: list[BlockHashWithGroupId]) -> None:
        for grouped in keys:
            if self.pool.cached_block_hash_to_block.get_one_block(grouped) is not None:
                continue  # Another physical copy still provides this dependency.
            key, group = get_block_hash(grouped), get_group_id(grouped)
            if group in self.tail_groups:
                unit = self.tail_of.get(key)
                if unit is not None:
                    for block in self._kill(unit):
                        self._orphan(block)
            elif group in self.page_groups:
                page = self.pages.get(key)
                if page is not None:
                    page.present = False
                    self._complete(page)
                    self._prune(page)

    def _covered(self, block: KVCacheBlock) -> bool:
        if block.block_hash is None:
            return False
        key, group = get_block_hash(block.block_hash), get_group_id(block.block_hash)
        if group in self.page_groups:
            page = self.pages.get(key)
            return page is not None and bool(page.users)
        unit = self.tail_of.get(key) if group in self.tail_groups else None
        return unit is not None and unit.live

    @staticmethod
    def _free(block: KVCacheBlock) -> bool:
        return not block.is_null and block.ref_cnt == 0 and block.prev_free_block is not None

    def _orphan(self, block: KVCacheBlock) -> None:
        if block.block_hash is not None and self._free(block) and not self._covered(block):
            self.orphans[block.block_id] = None

    def on_blocks_freed(self, blocks: list[KVCacheBlock]) -> None:
        used: set[_Unit] = set()
        for block in blocks:
            if block.block_hash is None:
                continue
            key, group = get_block_hash(block.block_hash), get_group_id(block.block_hash)
            if group in self.page_groups:
                page = self.pages.get(key)
                if page is not None and page.sole is not None:
                    used.add(page.sole)
                unit = self.units.get(key)
            else:
                unit = self.tail_of.get(key)
            if unit is not None and unit.live:
                used.add(unit)
            self._orphan(block)
        for unit in used:
            unit.stamp = self.clock
            self._push(unit)

    def _held(self, unit: _Unit) -> bool:
        return any(b.ref_cnt for b in self._blocks_for_tail(unit)) or any(
            b.ref_cnt for b in self._blocks(unit.page.key, self.page_groups)
        )

    def _has_free_dependency(self, unit: _Unit) -> bool:
        if any(self._free(b) for b in self._blocks_for_tail(unit)):
            return True
        node: _Page | None = unit.page
        while node is not None:
            if any(self._free(b) for b in self._blocks(node.key, self.page_groups)):
                return True
            node = node.parent
        return False

    def _score(self, unit: _Unit) -> tuple[int, float]:
        owners = self._owners.get(unit.page.key)
        if owners:
            return (1, -float(min(self._places[r] for r in owners)))
        size = sum(self._free(b) for b in self._blocks_for_tail(unit))
        node: _Page | None = unit.page
        while node is not None and node.users == 1:
            size += sum(self._free(b) for b in self._blocks(node.key, self.page_groups))
            node = node.parent
        base = unit.page.parent
        while base is not None and (base.unit is None or not base.unit.live):
            base = base.parent
        gain = self.cost.seconds(base.end if base is not None else 0, unit.page.end)
        return (0, unit.stamp + gain / size if size else float("inf"))

    def _push(self, unit: _Unit) -> None:
        if unit.live:
            unit.version = next(self._seq)
            heapq.heappush(self.heap, (self._score(unit), unit.version, unit.page.key))

    def prepare_eviction(self, num_blocks: int) -> None:
        queue = self.pool.free_block_queue
        node = queue.fake_free_list_head.next_free_block
        while num_blocks and node is not None and node is not queue.fake_free_list_tail and node.block_hash is None:
            num_blocks -= 1
            node = node.next_free_block
        if not num_blocks:
            return
        self._refresh()
        victims: dict[int, KVCacheBlock] = {}
        while len(victims) < num_blocks and self.orphans:
            block_id, _ = self.orphans.popitem(last=False)
            block = self.pool.blocks[block_id]
            if self._free(block) and block.block_hash is not None and not self._covered(block):
                victims[block_id] = block
        held: dict[BlockHash, _Unit] = {}
        while len(victims) < num_blocks and self.heap:
            score, version, key = heapq.heappop(self.heap)
            unit = self.units.get(key)
            if unit is None or not unit.live or unit.version != version:
                continue
            current = self._score(unit)
            if current > score:
                self._push(unit)
                continue
            if self._held(unit):
                held[key] = unit
                unit.version = -1
                continue
            if current[0] == 0:
                self.clock = max(self.clock, current[1])
            self.num_evicted_units += 1
            for block in self._kill(unit):
                victims[block.block_id] = block
        # Active units are last resort, never an arbitrary block-level fallback.
        # Their referenced pages remain allocated and readable. Only their free
        # cache dependencies are retired. Their releases later become orphans.
        for unit in sorted(held.values(), key=self._score):
            if len(victims) < num_blocks and self._has_free_dependency(unit):
                self.num_evicted_units += 1
                self.num_active_evictions += 1
                for block in self._kill(unit):
                    victims[block.block_id] = block
            else:
                self._push(unit)
        for block in victims.values():
            self.pool._maybe_evict_cached_block(block)
            queue.remove(block)
        queue.prepend_n(list(victims.values()))

    def begin_step(self) -> None:
        self._dirty = True
        if len(self.heap) > 4 * len(self.units) + 1024:
            self.heap = [
                entry
                for entry in self.heap
                if (unit := self.units.get(entry[2])) is not None and unit.live and unit.version == entry[1]
            ]
            heapq.heapify(self.heap)

    def _pin(self, request_id: str, key: BlockHash) -> None:
        self._unpin(request_id)
        self._pinned[request_id] = key
        self._owners.setdefault(key, set()).add(request_id)

    def _unpin(self, request_id: str) -> None:
        key = self._pinned.pop(request_id, None)
        if key is not None:
            owners = self._owners[key]
            owners.remove(request_id)
            if not owners:
                del self._owners[key]
            unit = self.units.get(key)
            if unit is not None:
                self._push(unit)

    def _refresh(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        places: dict[str, int] = {}
        entered: list[Request] = []
        for place, request in enumerate(itertools.islice(self.waiting(), 256)):
            places[request.request_id] = place
            entry = self._indexed.get(request.request_id)
            maximum = request.get_max_cache_hit_length()
            if len(entered) < 8 and (entry is None or entry[:2] != (request.num_tokens, maximum)):
                entered.append(request)
        changed = {r.request_id for r in entered}
        for request_id in list(self._indexed):
            if request_id not in places or request_id in changed:
                self._unpin(request_id)
                for key in self._indexed.pop(request_id)[2]:
                    owners = self._waiting_hashes[key]
                    owners.remove(request_id)
                    if not owners:
                        del self._waiting_hashes[key]
        self._places = places
        stride = self.alignment // self.pool.hash_block_size
        for request in entered:
            request_id = request.request_id
            maximum = request.get_max_cache_hit_length()
            hashes = request.block_hashes[stride - 1 : max(0, maximum // self.alignment) * stride : stride]
            self._indexed[request_id] = (request.num_tokens, maximum, hashes)
            for key in hashes:
                self._waiting_hashes.setdefault(key, set()).add(request_id)
            for key in reversed(hashes):
                unit = self.units.get(key)
                if unit is not None and unit.live:
                    self._pin(request_id, key)
                    break
        # Queue reordering can lower scores as well as raise them.
        for key in self._owners:
            self._push(self.units[key])

    def reset(self) -> None:
        self.pages.clear()
        self.units.clear()
        self.tail_of.clear()
        self.orphans.clear()
        self.heap.clear()
        self._places.clear()
        self._indexed.clear()
        self._waiting_hashes.clear()
        self._pinned.clear()
        self._owners.clear()
        self.clock = 0.0
        self.num_evicted_units = 0
        self.num_active_evictions = 0
        self._dirty = True
