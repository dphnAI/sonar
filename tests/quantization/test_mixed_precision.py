# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test quark-quantized {MXFP4, FP8} mixed precision models.

Run `pytest tests/quantization/test_mixed_precision.py`.

"""

import importlib
import importlib.metadata
import importlib.util

import lm_eval
import pytest
from packaging import version

from tests.utils import RemoteOpenAIServer, multi_gpu_only

QUARK_MXFP4_AVAILABLE = importlib.util.find_spec("quark") is not None and version.parse(
    importlib.metadata.version("amd-quark")
) >= version.parse("0.8.99")


TEST_CONFIGS = {
    # Mixed-precision (AMP) model
    # - Demonstrates end-to-end pipeline functionality
    "amd/Qwen3-8B-WMXFP4FP8-AMXFP4FP8-AMP-KVFP8": {"arc_challenge": 0.52, "mmlu": 0.72},
    # Non-mixed-precision (PTQ) model
    # - Reference for pipeline compatibility verification -> No conflicts or breakings
    "amd/Llama-2-70b-chat-hf_FP8_MLPerf_V2": {
        "arc_challenge": 0.53,
        "mmlu": 0.61,
    },
}


@pytest.mark.parametrize("model_name, accuracy_numbers", TEST_CONFIGS.items())
@pytest.mark.skipif(not QUARK_MXFP4_AVAILABLE, reason="amd-quark>=0.9 is not available")
@multi_gpu_only(num_gpus=4)
def test_mixed_precision_model_accuracies(model_name: str, accuracy_numbers: dict):
    server_args = ["--tensor-parallel-size", "4", "--gpu-memory-utilization", "0.8"]
    with RemoteOpenAIServer(model_name, server_args, seed=1234, max_wait_seconds=1200) as server:
        results = lm_eval.simple_evaluate(
            model="local-completions",
            model_args={
                "model": model_name,
                "base_url": server.url_for("v1/completions"),
                "tokenizer_backend": "huggingface",
                "num_concurrent": 8,
            },
            tasks=list(accuracy_numbers),
        )

    rtol = 0.05

    for task, expect_accuracy in accuracy_numbers.items():
        measured_accuracy = results["results"][task]["acc,none"]
        assert measured_accuracy - rtol < expect_accuracy and measured_accuracy + rtol > expect_accuracy, (
            f"Expected: {expect_accuracy} |  Measured: {measured_accuracy}"
        )
