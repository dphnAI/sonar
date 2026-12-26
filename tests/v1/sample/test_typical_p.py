# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from sonar.v1.sample.ops.typical_p import typical_p


def _typical_p(logits: torch.Tensor, values: list[float]) -> torch.Tensor:
    return typical_p(logits.clone(), SimpleNamespace(typical_p=torch.tensor(values)))


def _reference_kept(probs: torch.Tensor, mass: float) -> torch.Tensor:
    """Locally typical sampling (Meister et al.), as in transformers'
    TypicalLogitsWarper: keep the most typical tokens until their mass
    reaches ``mass``, including the token that crosses it."""
    log_probs = probs.log()
    entropy = -(probs * log_probs).nansum()
    _, order = (-log_probs - entropy).abs().sort()
    cumulative = probs[order].cumsum(-1)
    last = min(int((cumulative < mass).sum()), len(probs) - 1)
    kept = torch.zeros_like(probs, dtype=torch.bool)
    kept[order[: last + 1]] = True
    return kept


def test_typical_p_keeps_token_that_reaches_mass():
    # Typicality order is token 1 (0.3), token 0 (0.5), token 2 (0.2).
    probs = torch.tensor([0.5, 0.3, 0.2])
    out = _typical_p(probs.log().unsqueeze(0), [0.6])[0]
    kept = torch.isfinite(out)
    assert kept.tolist() == [True, True, False]
    assert probs[kept].sum() >= 0.6


@pytest.mark.parametrize("mass", [0.2, 0.5, 0.9, 0.95])
def test_typical_p_matches_reference(mass: float):
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(8, 64, generator=generator) * 3
    out = _typical_p(logits, [mass] * 8)
    probs = logits.softmax(-1)
    for row in range(8):
        expected = _reference_kept(probs[row], mass)
        assert torch.equal(torch.isfinite(out[row]), expected)
        assert probs[row][expected].sum() >= mass - 1e-6


def test_typical_p_one_keeps_full_vocab():
    # Rows that do not use typical sampling carry typical_p=1.0 in a mixed
    # batch; float32 rounding of the running sum must not drop their tail.
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(16, 32000, generator=generator) * 4
    out = _typical_p(logits, [1.0] * 16)
    assert torch.isfinite(out).all()


def test_typical_p_keeps_at_least_one_token():
    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0]])
    out = _typical_p(logits, [0.0])[0]
    assert torch.isfinite(out).sum() == 1
