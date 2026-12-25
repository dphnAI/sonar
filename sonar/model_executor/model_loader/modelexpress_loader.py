# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib
from typing import Protocol, runtime_checkable

from torch import nn

from sonar.config import ModelConfig, SonarConfig
from sonar.config.load import LoadConfig
from sonar.model_executor.model_loader.base_loader import (
    BaseModelLoader,
    bind_model_loader,
)
from sonar.tracing import instrument

_MODELEXPRESS_LOADER_MODULE = "modelexpress.engines.vllm.loader"
_MISSING_MODELEXPRESS_MODULES = frozenset(
    {
        "modelexpress",
        "modelexpress.engines",
        "modelexpress.engines.vllm",
        _MODELEXPRESS_LOADER_MODULE,
    }
)


def _missing_modelexpress_error() -> ImportError:
    return ImportError(
        "The 'modelexpress' load format requires the ModelExpress Python package. "
        "Install it with `pip install modelexpress`."
    )


class _ModelExpressLoader(Protocol):
    """ModelExpress uses the vLLM plugin API, including its keyword names."""

    def download_model(self, model_config: ModelConfig) -> None: ...

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None: ...

    def load_model(self, *, vllm_config: SonarConfig, model_config: ModelConfig, prefix: str) -> nn.Module: ...


@runtime_checkable
class _SupportsReload(Protocol):
    def reload_model(self, *, vllm_config: SonarConfig, model_config: ModelConfig, model: nn.Module) -> None: ...


class ModelExpressModelLoader(BaseModelLoader):
    """Thin Sonar loader wrapper for ModelExpress."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        self._loader = self._load_modelexpress_loader(load_config)

    @staticmethod
    def _load_modelexpress_loader(load_config: LoadConfig) -> _ModelExpressLoader:
        try:
            module = importlib.import_module(_MODELEXPRESS_LOADER_MODULE)
        except ModuleNotFoundError as exc:
            if exc.name not in _MISSING_MODELEXPRESS_MODULES:
                raise
            raise _missing_modelexpress_error() from exc

        ModelExpressSonarLoader = module.MxModelLoader
        return ModelExpressSonarLoader(load_config)

    def download_model(self, model_config: ModelConfig) -> None:
        self._loader.download_model(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        self._loader.load_weights(model, model_config)

    def on_sleep(self, level: int) -> None:
        if hasattr(self._loader, "on_sleep"):
            self._loader.on_sleep(level)

    def on_wake_up(self, tags: list[str] | None) -> None:
        if hasattr(self._loader, "on_wake_up"):
            self._loader.on_wake_up(tags)

    def reload_model(
        self,
        sonar_config: SonarConfig,
        model_config: ModelConfig,
        model: nn.Module,
        *,
        is_checkpoint_format: bool = True,
    ) -> None:
        if not isinstance(self._loader, _SupportsReload):
            super().reload_model(
                sonar_config,
                model_config,
                model,
                is_checkpoint_format=is_checkpoint_format,
            )
            return
        self._loader.reload_model(
            vllm_config=sonar_config,
            model_config=model_config,
            model=model,
        )

    @instrument(span_name="Load model")
    def load_model(
        self,
        sonar_config: SonarConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> nn.Module:
        model = self._loader.load_model(
            vllm_config=sonar_config,
            model_config=model_config,
            prefix=prefix,
        )
        model = model.eval()
        bind_model_loader(model, self)
        return model
