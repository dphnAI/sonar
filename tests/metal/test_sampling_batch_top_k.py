# SPDX-License-Identifier: Apache-2.0
"""Per-request top-k on the native MLX random-sampling path.

A batch can mix requests that set top_k with requests that leave it disabled.
Each row must still be limited to its own k most likely tokens.
"""

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from sonar.metal.v1.sampling_batch import SamplingBatch, _mlx_random_sample  # noqa: E402
from sonar.sampling_params import SamplingParams  # noqa: E402

VOCAB = 64
NUM_DRAWS = 200


def _logits(rows: int) -> np.ndarray:
    # Nearly flat logits so that, without top-k, sampling reaches far beyond
    # the top few tokens. Shuffle so the ranking does not follow token ids.
    values = np.linspace(1.0, 0.0, VOCAB, dtype=np.float32)
    values = values[np.random.default_rng(0).permutation(VOCAB)]
    return np.stack([values] * rows)


def _sample(params: list[SamplingParams], logits: np.ndarray) -> list[set[int]]:
    batch = SamplingBatch(
        params,
        [[1]] * len(params),
        [[]] * len(params),
        vocab_size=VOCAB,
        device=torch.device("cpu"),
    )
    assert batch.can_use_native_random_for_batch()
    mx.random.seed(0)
    logits_mx = mx.array(logits)
    seen: list[set[int]] = [set() for _ in params]
    for _ in range(NUM_DRAWS):
        tokens = _mlx_random_sample(logits_mx, batch)
        mx.eval(tokens)
        for row, token in enumerate(tokens.tolist()):
            seen[row].add(int(token))
    return seen


def _top(logits_row: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(-logits_row)[:k].tolist())


@pytest.mark.parametrize("disabled_top_k", [0, -1, VOCAB, VOCAB + 10])
@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_top_k_is_kept_when_another_row_disables_it(disabled_top_k: int, top_p: float):
    logits = _logits(3)
    params = [
        SamplingParams(temperature=1.0, top_k=2, top_p=top_p),
        SamplingParams(temperature=1.0, top_k=disabled_top_k, top_p=top_p),
        SamplingParams(temperature=1.0, top_k=5, top_p=top_p),
    ]

    seen = _sample(params, logits)

    assert seen[0] <= _top(logits[0], 2)
    assert seen[2] <= _top(logits[2], 5)
    # The row without top-k still samples outside the other rows' top-k.
    assert len(seen[1] - _top(logits[1], 5)) > 0


def test_mixed_top_k_without_disabled_rows():
    logits = _logits(2)
    params = [
        SamplingParams(temperature=1.0, top_k=3),
        SamplingParams(temperature=1.0, top_k=20),
    ]

    seen = _sample(params, logits)

    assert seen[0] <= _top(logits[0], 3)
    assert seen[1] <= _top(logits[1], 20)
    assert len(seen[1]) > 3
