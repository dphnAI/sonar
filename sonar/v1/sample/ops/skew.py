# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from sonar.v1.sample.metadata import SamplingMetadata


def skew(
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    """
    Apply skew sampling to the probability mass function.

    The reference implementation sorts the candidates by descending
    probability and draws with ``u ** exp(-skew)`` instead of ``u``. That is
    the same as raising the cumulative distribution over the sorted
    candidates to ``exp(skew)``, so the transform has to be applied in
    probability order and not in token-id order. Positive skew moves mass
    towards less likely tokens, negative skew towards the most likely ones.

    Reference: https://github.com/turboderp/exllamav2/commit/1de4cdd70b09208e7b4f17ee322c190e16f60efd
    """
    skews = sampling_metadata.skew
    if skews is None:
        return logits

    probs = logits
    row_sums = probs.sum(dim=-1)
    looks_like_probs = torch.all(probs >= 0) and torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-4,
        rtol=1e-4,
    )
    if not looks_like_probs:
        probs = torch.softmax(logits, dim=-1)

    # Build the CDF over candidates sorted from most to least likely.
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    # Rounding can push the running sum slightly above 1.
    cum_probs = cum_probs.clamp_(max=1.0)
    cum_probs = torch.pow(cum_probs, torch.exp(skews).unsqueeze(dim=1))
    sorted_probs = torch.diff(cum_probs, dim=-1, prepend=torch.zeros_like(cum_probs[..., :1]))
    # Tokens with zero probability (e.g. masked earlier) stay at zero.
    sorted_probs = sorted_probs.clamp_(min=0.0)

    return torch.empty_like(sorted_probs).scatter_(-1, sorted_indices, sorted_probs)
