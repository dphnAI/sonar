# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer (`--load-format model_share`)."""

import torch

from sonar.config import ModelConfig, SonarConfig, replace
from sonar.logger import init_logger
from sonar.model_executor.model_loader.base_loader import BaseModelLoader
from sonar.model_executor.model_loader.default_loader import DefaultModelLoader
from sonar.preload.model_share import ModelShareEngine

logger = init_logger(__name__)


class ModelShareLoader(BaseModelLoader):
    """Copy a live peer's post-processed weights via `ModelShareEngine`."""

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("model_share does not support weight reload")

    def load_model(
        self,
        sonar_config: SonarConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        engine = ModelShareEngine.from_config(sonar_config, model_config)
        assert sonar_config.model_share_config is not None
        try:
            return engine.load_model(prefix=prefix)
        except (OSError, RuntimeError, ValueError) as e:
            if not sonar_config.model_share_config.fallback:
                raise
            logger.warning("Peer model load failed (%s); loading from disk", e)
        fallback_load_config = replace(self.load_config, load_format="auto")
        return DefaultModelLoader(fallback_load_config).load_model(sonar_config, model_config, prefix)
