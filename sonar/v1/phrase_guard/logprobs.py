# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque

import numpy as np

from sonar.v1.outputs import LogprobsLists


def pack_logprobs(rows: list[LogprobsLists], starts: list[int]) -> LogprobsLists | None:
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0]._replace(cu_num_generated_tokens=starts)

    # A held token may come from a batch with a different maximum top-k.
    width = max(row.logprobs.shape[1] for row in rows)
    count = sum(len(row.logprobs) for row in rows)
    ids = np.empty((count, width), dtype=rows[0].logprob_token_ids.dtype)
    scores = np.empty((count, width), dtype=rows[0].logprobs.dtype)
    start = 0
    for row in rows:
        n, k = row.logprobs.shape
        end = start + n
        ids[start:end, :k] = row.logprob_token_ids
        scores[start:end, :k] = row.logprobs
        if k < width:
            ids[start:end, k:] = 0
            scores[start:end, k:] = -np.inf
        start = end
    return LogprobsLists(ids, scores, np.concatenate([row.sampled_token_ranks for row in rows]), starts)


class PendingLogprobs:
    def __init__(self):
        self.rows: deque[LogprobsLists] = deque()

    def append(self, packet: LogprobsLists, index: int):
        # A held token must not retain another request's whole batch allocation.
        self.rows.append(LogprobsLists(*(array[index : index + 1].copy() for array in packet[:3])))

    def take(self, count: int) -> list[LogprobsLists]:
        return [self.rows.popleft() for _ in range(count)]

    def clear(self):
        self.rows.clear()
