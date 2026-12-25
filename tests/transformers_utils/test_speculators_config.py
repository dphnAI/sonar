# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from sonar.transformers_utils.configs.speculators.base import SpeculatorsConfig


def _dflash_config(**overrides):
    config = {
        "speculators_model_type": "dflash",
        "transformer_layer_config": {
            "model_type": "qwen3",
        },
        "draft_vocab_size": 42,
        "target_hidden_size": 16,
        "mask_token_id": 99,
        "aux_hidden_state_layer_ids": [2, 4],
    }
    config.update(overrides)
    return config


def test_dflash_speculators_config_defaults_to_non_causal_swa():
    config = SpeculatorsConfig.extract_transformers_pre_trained_config(_dflash_config())

    draft = config["dflash_config"]
    assert draft["mask_token_id"] == 99
    assert draft["target_layer_ids"] == [1, 3]
    assert draft["causal"] is False


def test_dflash_speculators_config_enables_causal_swa():
    config = SpeculatorsConfig.extract_transformers_pre_trained_config(
        _dflash_config(
            sliding_window_non_causal=False,
            sliding_window=1024,
            transformer_layer_config={"model_type": "qwen3", "sliding_window": 256},
        )
    )

    assert config["sliding_window"] == 256
    draft = config["dflash_config"]
    assert draft["mask_token_id"] == 99
    assert draft["target_layer_ids"] == [1, 3]
    assert draft["causal"] is True
