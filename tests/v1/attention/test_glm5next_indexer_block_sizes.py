# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash indexer kernel block sizes are DeepGEMM pool pages."""

from types import SimpleNamespace

import pytest

from sonar.v1.attention.backends.mla import indexer
from sonar.v1.attention.backends.mla.indexer import Glm5NextIndexerBackend


@pytest.mark.parametrize("kpool", [2, 4])
def test_glm5next_indexer_kernel_block_sizes(monkeypatch, kpool):
    model_config = SimpleNamespace(hf_text_config=SimpleNamespace(index_kpool=kpool))
    config = SimpleNamespace(model_config=model_config)
    monkeypatch.setattr(indexer, "get_current_sonar_config", lambda: config)

    expected = [kpool * 32, kpool * 64]
    spec = SimpleNamespace(tokens_per_state=kpool)
    assert Glm5NextIndexerBackend.get_supported_kernel_block_sizes(spec) == expected
    # Platform block-size selection queries without a spec.
    assert Glm5NextIndexerBackend.get_supported_kernel_block_sizes() == expected
