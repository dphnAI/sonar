# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration policy of the native SM120 DeepSeek-V4.1 path."""

from types import SimpleNamespace

import pytest

from sonar.models.deepseek_v41.sm120.config import verify_and_update_config


def _config(*, extensible_kv_cache: bool | None) -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=None),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
        cache_config=SimpleNamespace(
            user_specified_block_size=False,
            block_size=None,
            enable_extensible_kv_cache=extensible_kv_cache,
        ),
        compilation_config=SimpleNamespace(mode=None, cudagraph_mode=None),
        model_config=SimpleNamespace(enforce_eager=False),
    )


def test_extensible_kv_cache_is_off_when_unset():
    config = _config(extensible_kv_cache=None)
    verify_and_update_config(config)
    assert config.cache_config.enable_extensible_kv_cache is False


def test_requested_extensible_kv_cache_is_refused():
    with pytest.raises(ValueError, match="extensible KV cache"):
        verify_and_update_config(_config(extensible_kv_cache=True))
