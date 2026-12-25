# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from sonar.v1.sample.metadata import SamplingMetadata


def typical_p(
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    typical_p = sampling_metadata.typical_p
    if typical_p is None:
        return logits

    shifted_logits = torch.log_softmax(logits, dim=-1)
    probs = shifted_logits.exp()

    neg_entropy = (probs * shifted_logits).nansum(dim=-1, keepdim=True)

    surprisal_deviations = (neg_entropy - shifted_logits).abs()
    _, indices = torch.sort(surprisal_deviations)
    reordered_probs = probs.gather(-1, indices)
    # Keep the smallest set of most typical tokens whose mass reaches
    # typical_p. A token is dropped only when the tokens ranked before it
    # already reach typical_p, so the token that crosses the threshold stays.
    cumulative_probs = reordered_probs.cumsum(dim=-1)
    mass_before = torch.cat((torch.zeros_like(cumulative_probs[..., :1]), cumulative_probs[..., :-1]), dim=-1)
    typ_mask_sorted = mass_before >= typical_p.unsqueeze(dim=1)
    # typical_p == 1 keeps everything; rounding in the running sum must not
    # truncate the tail of rows that do not use typical sampling.
    typ_mask_sorted &= (typical_p < 1.0).unsqueeze(dim=1)

    min_tokens_to_keep = 1
    # Keep at least min_tokens_to_keep
    typ_mask_sorted[..., :min_tokens_to_keep] = 0

    typ_mask = typ_mask_sorted.scatter(1, indices, typ_mask_sorted)
    logits[typ_mask] = -float("inf")
    return logits
