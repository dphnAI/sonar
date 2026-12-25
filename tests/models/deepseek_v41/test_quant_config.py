# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's quantization config asks `nvidia/quantization.py` for
the MXFP8 linear and MXFP4 expert methods on CUDA only; a ROCm GPU, which
can also report capability 9.x, keeps the stock methods."""

import sys
from types import SimpleNamespace

import pytest

from sonar.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from sonar.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sonar.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from sonar.models.deepseek_v41 import quant_config
from sonar.models.deepseek_v41.nvidia import quantization
from sonar.models.deepseek_v41.sm120 import quant_config as sm120


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(
        quant_config, "current_platform", SimpleNamespace(is_cuda=lambda: False)
    )

    def fail(*args, **kwargs):
        raise AssertionError("the NVIDIA quantization choices ran on ROCm")

    for name in ("mxfp8_linear_method_cls", "mxfp4_moe_method"):
        monkeypatch.setattr(quantization, name, fail)


def test_rocm_keeps_the_stock_linear_method(rocm):
    assert quant_config._mxfp8_linear_method_cls() is ModelOptLinearMethod


def test_rocm_keeps_the_stock_expert_method(rocm, monkeypatch):
    created = {}

    def init(self, moe, activation_key=None):
        created["activation_key"] = activation_key

    monkeypatch.setattr(Mxfp4MoEMethod, "__init__", init)
    method = quant_config._mxfp4_moe_method(SimpleNamespace())
    assert type(method) is Mxfp4MoEMethod
    assert created["activation_key"] == kMxfp8Dynamic


def test_cuda_asks_the_nvidia_module(monkeypatch):
    monkeypatch.setattr(
        quant_config, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(quantization, "mxfp8_linear_method_cls", lambda: "linear")
    monkeypatch.setattr(quantization, "mxfp4_moe_method", lambda moe: ("experts", moe))
    assert quant_config._mxfp8_linear_method_cls() == "linear"
    assert quant_config._mxfp4_moe_method("moe") == ("experts", "moe")


@pytest.fixture
def native_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(sm120.DeepseekV41FP8Config, "_native_enabled", staticmethod(lambda: True))
    flashinfer = tmp_path / "flashinfer"
    provider = flashinfer / "experimental" / "b12x" / "__init__.py"
    monkeypatch.setitem(sys.modules, "b12x", SimpleNamespace(__file__=str(provider)))
    monkeypatch.setattr(sm120, "find_spec", lambda name: SimpleNamespace(origin=str(flashinfer / "__init__.py")))
    return {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }


def test_native_fp4_experts_do_not_override_linear_storage(native_checkpoint):
    config = sm120.DeepseekV41FP8Config.from_config(native_checkpoint)
    assert config.store_dtype is None
    assert config.is_checkpoint_fp8_serialized
    assert config.weight_block_size == [32, 32]
    assert config.scale_fmt == "ue8m0"
    assert native_checkpoint["expert_dtype"] == "fp4"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"store_dtype": "fp4"}, "serialized FP8 weights"),
        ({"expert_dtype": "fp8", "store_dtype": None}, "MXFP4 experts"),
    ],
)
def test_native_rejects_incompatible_checkpoint_storage(native_checkpoint, overrides, message):
    with pytest.raises(ValueError, match=message):
        sm120.DeepseekV41FP8Config.from_config(native_checkpoint | overrides)
