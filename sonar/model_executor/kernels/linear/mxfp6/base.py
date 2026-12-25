# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import torch

from sonar.model_executor.layers.quantization.utils.quant_utils import QuantKey

from ..base import LinearKernel


@dataclass(frozen=True)
class Mxfp6LinearLayerConfig:
    weight_format: Literal["e2m3", "e3m2"] = "e2m3"
    activation_format: Literal["mxfp8", "mxfp6_e2m3", "mxfp6_e3m2"] = "mxfp8"


class Mxfp6LinearKernel(ABC):
    def __init__(self, config: Mxfp6LinearLayerConfig) -> None:
        supported, reason = self.is_supported()
        if not supported:
            raise ValueError(reason)
        self.config = config

    @classmethod
    @abstractmethod
    def is_supported(cls) -> tuple[bool, str | None]: ...

    @classmethod
    @abstractmethod
    def can_implement_shape(cls, n: int, k: int) -> tuple[bool, str | None]: ...

    @abstractmethod
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None: ...

    @abstractmethod
    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


@dataclass(slots=True)
class MxFp6LinearLayerConfig:
    """Configuration for an MXFP6 linear layer.

    All MXFP6 layers share the same structure: packed uint8 weights (4 FP6 values
    per 3 bytes) and per-block weight scales (group size 32).

    Attributes:
        weight_quant_key: Identifies the weight quantization format. Can be
            kMxfp6E2M3Static or kMxfp6E3M2Static.
        activation_quant_key: Identifies the activation quantization format,
            or `None` when activations must not be quantized.

    """

    weight_quant_key: QuantKey
    activation_quant_key: QuantKey | None = None


class MxFp6LinearKernel(LinearKernel[MxFp6LinearLayerConfig]):
    """Base class for MXFP6 quantized linear kernels.

    Each subclass implements a specific GEMM backend (CUTLASS, Marlin, etc).
    The kernel selection mechanism iterates over registered subclasses in
    priority order,calling `is_supported` and `can_implement` to find the best
    match for the current hardware.
    """
