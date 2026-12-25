# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintained LMCache MP ranges under lookahead block hashes."""

import importlib.util
import struct
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if importlib.util.find_spec("lmcache") is None:
    pytest.skip("LMCache is not installed", allow_module_level=True)

from sonar import SamplingParams  # noqa: E402
from sonar.distributed.kv_transfer.kv_connector.v1.provider_imports import import_provider  # noqa: E402
from sonar.utils.hashing import sha256  # noqa: E402
from sonar.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from sonar.v1.request import Request  # noqa: E402
from sonar.v1.token_buffer import TokenBuffer  # noqa: E402

BLOCK_SIZE = 16
TOKENS_PER_CHUNK = 2 * BLOCK_SIZE
NUM_TOKENS = 4 * BLOCK_SIZE

_adapter = import_provider("lmcache.integration.vllm.lmcache_mp_connector")
_codec = import_provider("lmcache.v1.common.token_codec")
LMCacheMPRequestMetadata = _adapter.LMCacheMPRequestMetadata
LMCacheMPRequestState = _adapter.LMCacheMPRequestState
if TYPE_CHECKING:
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPRequestTracker
else:
    LMCacheMPRequestTracker = _adapter.LMCacheMPRequestTracker


def _tracker(lookahead: int) -> LMCacheMPRequestTracker:
    """A chunk-aligned prompt whose last block waits for a lookahead token."""
    init_none_hash(sha256)
    request = Request(
        "r",
        list(range(NUM_TOKENS)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, lookahead),
    )
    assert len(request.block_hashes) == 4 - lookahead
    tracker = LMCacheMPRequestTracker(request)
    tracker.append_block_ids((list(range(4)),))
    return tracker


@pytest.mark.parametrize("lookahead", [0, 1])
def test_retrieve_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.num_lmcache_hit_tokens = NUM_TOKENS
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE])

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)
    assert meta.op.token_bytes == _codec.pack_token_ids(list(range(NUM_TOKENS)))


@pytest.mark.parametrize("lookahead", [0, 1])
def test_store_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.increase_num_scheduled_tokens(NUM_TOKENS)
    tracker.update_num_engine_computed_tokens(0, NUM_TOKENS)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE])

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)
    assert meta.op.token_bytes == _codec.pack_token_ids(list(range(NUM_TOKENS)))


def test_packed_token_ids_match_lmcache_codec():
    token_ids = [0, 1, 255, 256, 151_643, 2**31 - 1]
    expected = struct.pack(">6I", *token_ids)
    request = Request("packed", token_ids, SamplingParams(max_tokens=1), None)
    tracker = LMCacheMPRequestTracker(request)

    assert _codec.pack_token_ids(token_ids) == expected
    assert _codec.pack_token_ids(TokenBuffer(token_ids)) == expected
    assert tracker.packed_token_ids() == expected


@pytest.mark.skipif(
    not hasattr(_adapter, "get_dcp_decorated_model_name"), reason="LMCache predates DCP cache namespaces"
)
def test_dcp_model_name_uses_the_interleave_sonar_resolves():
    """The name carries the interleave Sonar resolves; its config is restored."""
    groups = [object()]
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=2, cp_kv_cache_interleave_size=1
    )

    def adjust(kv_cache_groups):
        assert kv_cache_groups is groups
        parallel_config.cp_kv_cache_interleave_size = BLOCK_SIZE

    sonar_config = SimpleNamespace(
        model_config=SimpleNamespace(model="m"),
        parallel_config=parallel_config,
        adjust_dcp_kv_cache_interleave_size=adjust,
    )

    name = _adapter.get_dcp_decorated_model_name(
        sonar_config, SimpleNamespace(kv_cache_groups=groups)
    )

    assert name.endswith(f"d2-interleave{BLOCK_SIZE}")
    assert parallel_config.cp_kv_cache_interleave_size == 1
