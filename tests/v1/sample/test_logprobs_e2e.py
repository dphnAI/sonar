# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import lm_eval
import pytest

from ...utils import RemoteOpenAIServer

# arc-easy uses prompt_logprobs=1, logprobs=1
TASK = "arc_easy"
FILTER = "acc_norm,none"
RTOL = 0.03
EXPECTED_VALUE = 0.62

# FIXME(rob): enable prefix caching once supported.
MODEL = "meta-llama/Llama-3.2-1B-Instruct"
SERVER_ARGS = [
    "--enforce-eager",
    "--no-enable-prefix-caching",
    "--gpu-memory-utilization=0.8",
]
NUM_CONCURRENT = 100


@pytest.mark.parametrize("tokenized_requests", [True, False])
def test_prompt_logprobs_e2e_server(tokenized_requests):
    with RemoteOpenAIServer(MODEL, SERVER_ARGS) as remote_server:
        results = lm_eval.simple_evaluate(
            model="local-completions",
            model_args={
                "model": MODEL,
                "base_url": remote_server.url_for("v1/completions"),
                "num_concurrent": NUM_CONCURRENT,
                "tokenized_requests": tokenized_requests,
            },
            tasks=TASK,
        )

        measured_value = results["results"][TASK][FILTER]
        assert measured_value - RTOL < EXPECTED_VALUE and measured_value + RTOL > EXPECTED_VALUE, (
            f"Expected: {EXPECTED_VALUE} |  Measured: {measured_value}"
        )
