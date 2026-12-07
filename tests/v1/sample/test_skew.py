# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from sonar.v1.sample.ops.skew import skew


def _skew(values: torch.Tensor, skews: list[float]) -> torch.Tensor:
    return skew(values.clone(), SimpleNamespace(skew=torch.tensor(skews)))


def _reference(probs: torch.Tensor, value: float) -> torch.Tensor:
    """exllamav2: sample u ** exp(-skew) over candidates sorted by probability."""
    sorted_probs, indices = probs.sort(descending=True)
    cdf = sorted_probs.cumsum(-1).clamp(max=1.0) ** torch.exp(torch.tensor(value))
    sorted_out = torch.diff(cdf, prepend=cdf.new_zeros(1))
    return torch.empty_like(probs).scatter_(-1, indices, sorted_out)


@pytest.mark.parametrize("value", [-1.0, 0.5, 2.0])
def test_skew_matches_sorted_reference(value: float):
    probs = torch.tensor([0.05, 0.6, 0.1, 0.2, 0.05])
    out = _skew(probs.unsqueeze(0), [value])[0]
    torch.testing.assert_close(out, _reference(probs, value))
    torch.testing.assert_close(out.sum(), torch.tensor(1.0))


def test_skew_does_not_depend_on_token_ids():
    probs = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    out = _skew(probs, [2.0, 2.0])
    # Same distribution, only the token ids differ: the top token must be
    # treated the same way in both rows.
    torch.testing.assert_close(out[0, 0], out[1, 2])
    torch.testing.assert_close(out[0, 1:].sort().values, out[1, :2].sort().values)


@pytest.mark.parametrize("top_index", [0, 2, 4])
def test_skew_direction(top_index: int):
    probs = torch.full((5,), 0.05)
    probs[top_index] = 0.8
    logits = probs.log().unsqueeze(0)
    positive = _skew(logits, [2.0])[0]
    negative = _skew(logits, [-2.0])[0]
    # Positive skew moves mass away from the most likely token, negative
    # skew moves mass towards it, wherever that token sits in the vocab.
    assert positive[top_index] < 0.8
    assert negative[top_index] > 0.8


def test_skew_keeps_masked_tokens_at_zero():
    logits = torch.tensor([[1.0, float("-inf"), 3.0, float("-inf"), 2.0]])
    out = _skew(logits, [1.0])[0]
    assert out[1] == 0 and out[3] == 0
    assert torch.all(out[[0, 2, 4]] > 0)
    torch.testing.assert_close(out.sum(), torch.tensor(1.0))


def test_zero_skew_is_identity():
    probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    torch.testing.assert_close(_skew(probs, [0.0]), probs)
