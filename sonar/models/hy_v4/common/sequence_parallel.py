# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""iHC sequence-parallel gate shared by the HY4 NVIDIA and ROCm models."""

import sonar.envs as envs
from sonar.config import SonarConfig

# Smallest step that shards the iHC rows; shorter ones keep them replicated.
IHC_SP_MIN_TOKENS = 1024


def ihc_sequence_parallel_enabled(sonar_config: SonarConfig, supported: bool) -> bool:
    """Whether the iHC rows may be sharded across TP ranks."""
    parallel_config = sonar_config.parallel_config
    speculative_config = sonar_config.speculative_config
    return (
        getattr(sonar_config.model_config.hf_text_config, "enable_ihc", False)
        and supported
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.data_parallel_size == 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.all2all_backend != "passthrough"
        and sonar_config.lora_config is None
        and not envs.SONAR_BATCH_INVARIANT
        and (
            speculative_config is None or not speculative_config.uses_aux_hidden_states
        )
    )
