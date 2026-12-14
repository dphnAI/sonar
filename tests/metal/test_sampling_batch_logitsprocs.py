# SPDX-License-Identifier: Apache-2.0
"""Custom logits processors must not be bypassed by the native MLX samplers.

The native greedy and random paths sample straight from the MLX logits and
never call the configured logits processors, so they may only be used when no
processor other than the built-in ones (whose request fields they check) is
configured.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from sonar.metal.v1.sampling_batch import SamplingBatch, sample_from_logits  # noqa: E402
from sonar.sampling_params import SamplingParams  # noqa: E402
from sonar.v1.sample.logits_processor import (  # noqa: E402
    BUILTIN_LOGITS_PROCESSORS,
    BatchUpdate,
    LogitsProcessor,
    LogitsProcessors,
)
from sonar.v1.sample.sampler import Sampler  # noqa: E402

VOCAB = 64
TARGET = 7
CPU = torch.device("cpu")


class ForceTargetToken(LogitsProcessor):
    """Leaves only `extra_args["target_token"]` for requests that set it."""

    def __init__(self) -> None:
        self.targets: dict[int, int] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if batch_update is None:
            return
        for index, params, _, _ in batch_update.added:
            target = (params.extra_args or {}).get("target_token")
            if target is None:
                self.targets.pop(index, None)
            else:
                self.targets[index] = target
        for index in batch_update.removed:
            self.targets.pop(index, None)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        for row, target in self.targets.items():
            value = logits[row, target].clone()
            logits[row].fill_(float("-inf"))
            logits[row, target] = value
        return logits


def _logits(rows: int) -> "mx.array":
    # Token 0 is the most likely one, TARGET is not.
    return mx.array(np.tile(np.linspace(1.0, 0.0, VOCAB, dtype=np.float32), (rows, 1)))


def _batch(params: list[SamplingParams], logitsprocs: LogitsProcessors) -> SamplingBatch:
    return SamplingBatch(
        params,
        [[1]] * len(params),
        [[]] * len(params),
        vocab_size=VOCAB,
        device=CPU,
        logitsprocs=logitsprocs,
    )


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("top_k", [0, 10])
def test_custom_logits_processor_is_applied(temperature: float, top_k: int):
    logitsprocs = LogitsProcessors([ForceTargetToken()])
    params = [
        SamplingParams(temperature=temperature, top_k=top_k, extra_args={"target_token": TARGET}),
        SamplingParams(temperature=temperature, top_k=top_k),
    ]
    batch = _batch(params, logitsprocs)

    assert not batch.can_use_native_greedy_for_batch()
    assert not batch.can_use_native_random_for_batch()
    for _ in range(5):
        result = sample_from_logits(_logits(2), batch, Sampler(), CPU)
        assert result.token_ids[0] == TARGET


def test_builtin_logits_processors_keep_native_paths():
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4))
    logitsprocs = LogitsProcessors(cls(config, CPU, False) for cls in BUILTIN_LOGITS_PROCESSORS)

    assert _batch([SamplingParams(temperature=0.0)], logitsprocs).can_use_native_greedy_for_batch()
    assert _batch([SamplingParams(temperature=1.0, top_p=0.9)], logitsprocs).can_use_native_random_for_batch()
