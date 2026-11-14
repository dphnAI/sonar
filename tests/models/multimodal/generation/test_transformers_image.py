# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import AutoModelForImageTextToText

from ....conftest import HfRunner, ImageTestAssets, SonarRunner

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
IMAGE_PROMPT = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Describe this image in detail.<|im_end|>\n<|im_start|>assistant\n"
)
TEXT_PROMPT = (
    "<|im_start|>user\nDescribe a busy street corner in detail.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
MAX_TOKENS = 16
# Keeps the image prefill within the default CUDA graph capture sizes
MAX_IMAGE_SIDE = 384


@pytest.mark.core_model
def test_transformers_image_deepstack(
    hf_runner: type[HfRunner],
    sonar_runner: type[SonarRunner],
    image_assets: ImageTestAssets,
):
    """DeepStack features must reach the first decoder layers, and must not leak
    into a later text-only step. Without them the output stays fluent and within
    `check_logprobs_close`'s top-k tolerance, so greedy tokens are compared
    exactly in float32 instead."""
    images = []
    for asset in image_assets:
        image = asset.pil_image.copy()
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        images.append(image)
    image_prompts = [IMAGE_PROMPT] * len(images)

    with sonar_runner(
        MODEL_ID,
        model_impl="transformers",
        dtype="float32",
        max_model_len=4096,
        limit_mm_per_prompt={
            "image": {
                "count": 1,
                "width": MAX_IMAGE_SIDE,
                "height": MAX_IMAGE_SIDE,
            },
        },
    ) as sonar_model:
        sonar_outputs = sonar_model.generate_greedy(
            image_prompts, MAX_TOKENS, images=images
        )
        sonar_outputs += sonar_model.generate_greedy([TEXT_PROMPT], MAX_TOKENS)

    with hf_runner(
        MODEL_ID, dtype="float32", auto_cls=AutoModelForImageTextToText
    ) as hf_model:
        hf_outputs = hf_model.generate_greedy(image_prompts, MAX_TOKENS, images=images)
        hf_outputs += hf_model.generate_greedy([TEXT_PROMPT], MAX_TOKENS)

    for (hf_ids, hf_text), (sonar_ids, sonar_text) in zip(hf_outputs, sonar_outputs):
        assert sonar_ids[-MAX_TOKENS:] == hf_ids[-MAX_TOKENS:], (
            f"hf: {hf_text!r}\nsonar: {sonar_text!r}"
        )
