# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for FileMapper."""

from unittest.mock import MagicMock

import pytest

from sonar.v1.kv_cache_layout import KVCacheLayout
from sonar.v1.kv_offload.base import OffloadingSpec, make_offload_key
from sonar.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from sonar.v1.kv_offload.file_mapper import FileMapper


def make_mapper_from_offloading_spec(**kwargs) -> FileMapper:
    """Build a FileMapper from a mocked spec carrying a hand-built config."""
    mock_offloading_spec = MagicMock(spec=OffloadingSpec)
    mock_offloading_spec.config = OffloadingConfig(
        groups=tuple(
            OffloadingGroupConfig(
                tokens_per_block=tokens_per_block,
                layer_names=(layer_name,),
                group_id=group_id,
            )
            for group_id, (tokens_per_block, layer_name) in enumerate(kwargs.get("groups", ()))
        ),
        worker_kv_bytes_per_block=0,
        enable_kv_cache_events=False,
        extra_config={},
        engine_id="test-engine",
        model=OffloadingModelConfig(
            name=kwargs.get("model_name", "test-model"),
            dtype=kwargs.get("dtype", "float16"),
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=kwargs.get("tokens_per_hash", 16),
            blocks_per_chunk=kwargs.get("blocks_per_chunk", 1),
        ),
        parallel=OffloadingParallelConfig(
            world_size=kwargs.get("world_size", 1),
            local_world_size=kwargs.get("world_size", 1),
            tp_size=kwargs.get("tp_size", 1),
            pp_size=kwargs.get("pp_size", 1),
            pcp_size=kwargs.get("pcp_size", 1),
            dcp_size=kwargs.get("dcp_size", 1),
            rank=kwargs.get("rank", 0),
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=kwargs.get("is_parallelism_agnostic", False),
        ),
        replicated_layout=kwargs.get("replicated_layout", False),
        canonical_layout=kwargs.get("canonical_layout", False),
        kv_cache_layout=kwargs.get("kv_cache_layout", "LBNHC"),
    )

    return FileMapper.from_offloading_spec(
        root_dir=kwargs.get("root_dir", "/tmp/cache"),
        offloading_spec=mock_offloading_spec,
        blocks_per_file=mock_offloading_spec.config.cache.blocks_per_chunk,
        parallel_agnostic=kwargs.get("parallel_agnostic", False),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_get_file_name_full_structure():
    """Keep rank, hash-prefix directories, group and block hash in the path."""
    rank = 3
    group_idx = 2
    block_hash = bytes(range(8))  # deterministic, non-zero bytes
    fm = make_mapper_from_offloading_spec(rank=rank)
    key = make_offload_key(block_hash, group_idx)
    path = fm.get_file_name(key)

    assert path == f"{fm.base_path}_r{rank}/000/10_g2/0001020304050607.bin"


def test_get_run_config_fields():
    fm = make_mapper_from_offloading_spec(
        model_name="my-model",
        dtype="bfloat16",
        tp_size=4,
        pp_size=3,
        pcp_size=2,
        dcp_size=2,
        groups=((64, "layer0"),),
        tokens_per_hash=64,
        blocks_per_chunk=3,
    )
    cfg = fm.get_run_config()
    assert cfg == {
        "model_name": "my-model",
        "tokens_per_hash": 64,
        "blocks_per_file": 3,
        "tp_size": 4,
        "pp_size": 3,
        "pcp_size": 2,
        "dcp_size": 2,
        "dtype": "bfloat16",
        "kv_cache_layout": "LBNHC",
        "kv_cache_groups": [
            {
                "tokens_per_block": 64,
                "layer_names": ["layer0"],
            }
        ],
        "inference_engine": "sonar",
        "parallel_agnostic": False,
    }


def test_get_config_file_path():
    fm = make_mapper_from_offloading_spec()
    config_path = fm.get_config_file_path()
    assert config_path == f"{fm.base_path}/config.json"


def test_parallel_agnostic_enabled_by_resolved_config():
    fm = make_mapper_from_offloading_spec(
        tp_size=4,
        pp_size=3,
        pcp_size=2,
        dcp_size=2,
        rank=1,
        is_parallelism_agnostic=True,
        parallel_agnostic=True,
    )
    assert fm.fields["tp_size"] == 1
    assert fm.fields["pp_size"] == 1
    assert fm.fields["pcp_size"] == 1
    assert fm.fields["dcp_size"] == 1
    assert fm.rank == 0
    assert "parallel_agnostic" not in fm.fields


def test_parallel_agnostic_disabled_by_resolved_config():
    fm = make_mapper_from_offloading_spec(
        tp_size=2,
        rank=1,
        is_parallelism_agnostic=False,
        parallel_agnostic=True,
    )
    assert fm.fields["tp_size"] == 2
    assert fm.rank == 1
    assert fm.fields["parallel_agnostic"] is False


def test_parallel_agnostic_separates_persistent_layouts():
    agnostic = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=True,
        parallel_agnostic=True,
    )
    specific = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=False,
        parallel_agnostic=True,
    )

    assert agnostic.base_path != specific.base_path
    assert "parallel_agnostic" not in agnostic.fields
    assert specific.fields["parallel_agnostic"] is False


def test_canonical_layout_changes_storage_namespace():
    # Canonical bytes are not interchangeable with the direct layout, so the
    # format id must fork the storage namespace.
    direct = make_mapper_from_offloading_spec()
    canonical = make_mapper_from_offloading_spec(canonical_layout=True)
    assert "canonical_format" not in direct.fields
    assert canonical.fields["canonical_format"] == "v2-nhd"
    hnd = make_mapper_from_offloading_spec(canonical_layout=True, kv_cache_layout="LBHNC")
    assert hnd.fields["canonical_format"] == "v2-hnd"
    assert len({direct.base_path, canonical.base_path, hnd.base_path}) == 3


def test_direct_layout_separates_persistent_namespaces():
    mappers = {layout: make_mapper_from_offloading_spec(kv_cache_layout=layout.name) for layout in KVCacheLayout}
    assert len({fm.base_path for fm in mappers.values()}) == len(KVCacheLayout)
    for layout, fm in mappers.items():
        assert fm.fields["kv_cache_layout"] == layout.name


def test_direct_layout_requires_resolved_layout():
    with pytest.raises(ValueError, match="KV cache layout has not been resolved"):
        make_mapper_from_offloading_spec(kv_cache_layout=None)


def test_canonical_namespace_does_not_repeat_the_layout():
    fm = make_mapper_from_offloading_spec(canonical_layout=True, kv_cache_layout="LBNHC")
    assert fm.fields["canonical_format"] == "v2-nhd"
    assert "kv_cache_layout" not in fm.fields


# ---------------------------------------------------------------------------
# replicated_layout: OR'd into parallel-agnostic identity for compact rows
# ---------------------------------------------------------------------------


def test_replicated_layout_collapses_parallel_identity():
    shared = dict(
        replicated_layout=True,
        parallel_agnostic=True,
    )
    tp2 = make_mapper_from_offloading_spec(tp_size=2, rank=1, **shared)
    tp4 = make_mapper_from_offloading_spec(tp_size=4, rank=3, **shared)

    assert tp2.base_path == tp4.base_path
    for mapper in (tp2, tp4):
        assert mapper.fields["tp_size"] == 1
        assert mapper.fields["pp_size"] == 1
        assert mapper.fields["pcp_size"] == 1
        assert mapper.fields["dcp_size"] == 1
        assert mapper.rank == 0
        assert "parallel_agnostic" not in mapper.fields
        assert mapper.fields["replicated_layout"] is True


def test_replicated_layout_requires_caller_opt_in():
    replicated = make_mapper_from_offloading_spec(
        tp_size=2,
        rank=1,
        replicated_layout=True,
        parallel_agnostic=False,
    )
    baseline = make_mapper_from_offloading_spec(
        tp_size=2,
        rank=1,
        replicated_layout=False,
        parallel_agnostic=False,
    )

    assert replicated.base_path == baseline.base_path
    assert replicated.rank == 1
    assert "replicated_layout" not in replicated.fields


def test_replicated_and_parallelism_agnostic_separate_layouts():
    via_agnostic = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=True,
        replicated_layout=False,
        parallel_agnostic=True,
    )
    via_replicated = make_mapper_from_offloading_spec(
        is_parallelism_agnostic=False,
        replicated_layout=True,
        parallel_agnostic=True,
    )

    assert via_agnostic.base_path != via_replicated.base_path
    assert "replicated_layout" not in via_agnostic.fields
    assert via_replicated.fields["replicated_layout"] is True


def test_replicated_layout_run_config_tp_invariant():
    shared = dict(
        replicated_layout=True,
        parallel_agnostic=True,
    )
    tp2 = make_mapper_from_offloading_spec(tp_size=2, rank=0, **shared)
    tp4 = make_mapper_from_offloading_spec(tp_size=4, rank=2, **shared)

    assert tp2.get_run_config() == tp4.get_run_config()


def test_hybrid_file_identity_uses_resolved_tokens_per_hash():
    fm = make_mapper_from_offloading_spec(
        groups=((12, "full_layer"), (16, "mla_layer")),
        tokens_per_hash=4,
    )
    assert fm.fields["tokens_per_hash"] == 4
    assert fm.fields["kv_cache_groups"] == [
        {"tokens_per_block": 12, "layer_names": ["full_layer"]},
        {"tokens_per_block": 16, "layer_names": ["mla_layer"]},
    ]


def test_namespace_kept_without_parallel_agnostic_opt_in():
    fm = make_mapper_from_offloading_spec(
        tp_size=2,
        rank=1,
        is_parallelism_agnostic=True,
        parallel_agnostic=False,
    )
    assert fm.fields["tp_size"] == 2
    assert fm.rank == 1
    assert fm.fields["parallel_agnostic"] is False


def test_non_replicated_keeps_parallel_identity():
    fm = make_mapper_from_offloading_spec(
        tp_size=4,
        world_size=4,
        rank=2,
        replicated_layout=False,
        is_parallelism_agnostic=False,
        parallel_agnostic=True,
    )
    assert fm.fields["tp_size"] == 4
    assert fm.rank == 2
    assert fm.fields["parallel_agnostic"] is False
    assert fm.get_file_name(make_offload_key(b"\x02" * 8, 0)).startswith(f"{fm.base_path}_r2/")
