# SPDX-License-Identifier: Apache-2.0
"""Mirostat's mu must carry across Metal decode steps.

Each Metal decode step builds a fresh SamplingBatch, so per-request sampler
state has to live on the RequestState rather than on the batch.
"""

import pytest
import torch

mx = pytest.importorskip("mlx.core")

from sonar.metal.v1.model_runner import RequestState  # noqa: E402
from sonar.metal.v1.sampling_batch import SamplingBatch, sample_decode_tokens  # noqa: E402
from sonar.sampling_params import SamplingParams  # noqa: E402
from sonar.v1.sample.sampler import Sampler  # noqa: E402

VOCAB = 64
CPU = torch.device("cpu")


def _mirostat_params() -> SamplingParams:
    return SamplingParams(temperature=1.0, mirostat_mode=2, mirostat_tau=2.0, mirostat_eta=0.5, max_tokens=16)


def _logits(rows: int) -> "mx.array":
    torch.manual_seed(0)
    return mx.array(torch.randn(1, rows, VOCAB).mul(3).numpy())


def test_mirostat_mu_persists_across_decode_steps():
    params = _mirostat_params()
    state = RequestState(token_ids=[1, 2, 3], prompt_len=3, cache=[], sampling_params=params)
    sampler = Sampler()
    logits = _logits(1)

    mus = []
    for _ in range(4):
        result = sample_decode_tokens(logits, [("req", state)], 1, sampler, CPU, vocab_size=VOCAB)
        state.token_ids.append(result.token_ids[0])
        mus.append(state.sampler_state["miro_mu"])

    # mu starts at 2 * tau and is then updated from the previous step's value,
    # so consecutive steps must not all restart from the initial value.
    assert len(set(mus)) > 1
    assert mus[0] != pytest.approx(2 * params.mirostat_tau)


def test_mirostat_state_is_per_request_in_a_batch():
    params = _mirostat_params()
    states = [
        RequestState(token_ids=[1, 2, 3], prompt_len=3, cache=[], sampling_params=params),
        RequestState(token_ids=[4, 5], prompt_len=2, cache=[], sampling_params=params),
    ]
    states[1].sampler_state["miro_mu"] = 7.0
    reqs = [("a", states[0]), ("b", states[1])]

    sample_decode_tokens(_logits(2), reqs, 2, Sampler(), CPU, vocab_size=VOCAB)

    assert "miro_mu" in states[0].sampler_state
    assert states[1].sampler_state["miro_mu"] != 7.0
    assert states[0].sampler_state is not states[1].sampler_state


def test_persistent_data_length_must_match_batch():
    with pytest.raises(ValueError, match="persistent sampler state"):
        SamplingBatch([_mirostat_params()], [[1]], [[]], vocab_size=VOCAB, device=CPU, persistent_data=[{}, {}])
