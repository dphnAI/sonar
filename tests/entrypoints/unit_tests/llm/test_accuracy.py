# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This file test accuracy of the Sonar server via LMEval.
It uses local-completions, which interacts with Sonar
through the OAI API with N concurrent connections.
This simulates real work usage of the API and makes
sure that the zmq frontend mp RPC message passing and
AsyncLLMEngine are working correctly.
"""

import lm_eval
import pytest

from sonar.platforms import current_platform
from tests.utils import RemoteOpenAIServer

MODEL_NAMES = [
    "Qwen/Qwen3-1.7B",
    "google/gemma-3-1b-it",
]
FP8_KV_MODEL_NAMES = [
    "Qwen/Qwen3-1.7B",
]
NUM_CONCURRENT = 500
TASK = "gsm8k"
FILTER = "exact_match,strict-match"
RTOL = 0.03
EXPECTED_VALUES = {
    "Qwen/Qwen3-1.7B": 0.68,
    "google/gemma-3-1b-it": 0.25,
}


def run_test(model_name, *, fp8_kv_cache=False):
    """Run the end to end accuracy test."""
    max_model_len = 2048 if current_platform.is_tpu() else 4096
    server_args = ["--max-model-len", str(max_model_len)]
    if fp8_kv_cache:
        server_args.extend(["--kv-cache-dtype", "fp8"])
    if current_platform.is_tpu():
        # Limit compilation time for TPU V1.
        server_args.extend(["--max-num-seqs", "128" if fp8_kv_cache else "64"])

    with RemoteOpenAIServer(model_name, server_args, seed=1234) as server:
        results = lm_eval.simple_evaluate(
            model="local-completions",
            model_args={
                "model": model_name,
                "base_url": server.url_for("v1/completions"),
                "num_concurrent": NUM_CONCURRENT,
                "max_length": max_model_len,
                "tokenized_requests": False,
            },
            tasks=TASK,
        )

    measured_value = results["results"][TASK][FILTER]
    assert model_name in EXPECTED_VALUES, f"Cannot find the expected value for the model {model_name=}"
    expected_value = EXPECTED_VALUES[model_name]
    assert measured_value - RTOL < expected_value and measured_value + RTOL > expected_value, (
        f"Expected: {expected_value} |  Measured: {measured_value}"
    )


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_lm_eval_accuracy_v1_engine(model):
    """Run with the V1 Engine."""
    run_test(model)


@pytest.mark.parametrize("model", FP8_KV_MODEL_NAMES)
def test_lm_eval_accuracy_v1_engine_fp8_kv_cache(model):
    """Run with the V1 Engine."""
    run_test(model, fp8_kv_cache=True)
