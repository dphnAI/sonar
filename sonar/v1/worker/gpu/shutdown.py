# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from sonar.config import SonarConfig


def free_before_shutdown(sonar_config: SonarConfig) -> None:
    from sonar.model_executor.layers.rotary_embedding import _ROPE_DICT
    from sonar.model_executor.warmup.triton_autotune import reset_triton_autotune
    from sonar.platforms import current_platform
    from sonar.v1.worker.workspace import reset_workspace_manager

    cache_config = sonar_config.cache_config
    cache_config.num_gpu_blocks = None

    compilation_config = sonar_config.compilation_config
    compilation_config.static_forward_context.clear()

    _ROPE_DICT.clear()
    reset_triton_autotune()
    reset_workspace_manager()
    current_platform.reset_global_graph_pool()
