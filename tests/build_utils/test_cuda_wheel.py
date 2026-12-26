# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import setuptools
import torch
from torch.utils import cpp_extension

from sonar.logger import init_logger
from sonar.utils.torch_version import warn_if_cuda_version_mismatch


@pytest.mark.parametrize(
    ("cuda", "override", "expected"),
    [
        ("13.2", "1.0", "1.0"),
        ("13.0", "1.0", "1.0+cu130"),
        ("13.0", "1.0+cu130", "1.0+cu130"),
        ("13.0", "", "1.0.dev1+gabcdef.cu130"),
        ("13.0", "1.0.dev1+cu130.gabcdef", "1.0.dev1+cu130.gabcdef"),
        ("13.0", "1.0.dev1+cu132.gabcdef", None),
    ],
)
def test_cuda_wheel_version(tmp_path: Path, monkeypatch, cuda: str, override: str, expected: str | None):
    # Exercise setup's version generation without compiling extensions or
    # replacing the checkout's own generated version module.
    setup = Path(__file__).parents[2] / "setup.py"
    monkeypatch.chdir(tmp_path)
    # setup.py loads its own "envs" module by path.
    monkeypatch.setitem(sys.modules, "envs", None)
    monkeypatch.setattr(sys, "platform", "linux")
    (tmp_path / "sonar").mkdir()
    nvcc = tmp_path / "bin" / "nvcc"
    nvcc.parent.mkdir()
    nvcc.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {cuda}, V{cuda}.1'\n")
    nvcc.chmod(0o755)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("SONAR_TARGET_DEVICE", "cuda")
    monkeypatch.setenv("SONAR_USE_PRECOMPILED", "0")
    monkeypatch.setenv("SONAR_USE_PRECOMPILED_RUST", "1")
    monkeypatch.setenv("SONAR_SKIP_VERSION_SUFFIX", "0")
    monkeypatch.setenv("SONAR_MAIN_CUDA_VERSION", "13.2")
    monkeypatch.setenv("SONAR_VERSION_OVERRIDE", override)
    monkeypatch.setenv("SETUPTOOLS_SCM_PRETEND_VERSION", "1.0.dev1+gabcdef")
    metadata: dict[str, object] = {}
    monkeypatch.setattr(setuptools, "setup", metadata.update)
    if expected is None:
        with pytest.raises(ValueError, match="conflicts with CUDA"):
            runpy.run_path(str(setup))
        return
    runpy.run_path(str(setup))
    assert metadata["version"] == expected
    assert runpy.run_path("sonar/_version.py")["__version__"] == expected
    requirements = metadata["install_requires"]
    assert isinstance(requirements, list)
    torch_deps = [req.partition("#")[0].strip() for req in requirements if req.startswith("torch")]
    if cuda == "13.0":
        assert sorted(torch_deps) == [
            "torch==2.14.0+cu130",
            "torchaudio==2.11.0+cu130",
            "torchcodec==0.17.0+cu130",
            "torchvision==0.29.1+cu130",
        ]
    else:
        assert all("+cu130" not in dep for dep in torch_deps)


@pytest.mark.parametrize(
    ("torch_cuda", "build", "warn"),
    [
        ("13.2", 13000, True),
        ("12.0", 13000, True),
        ("13.0.3", 13000, False),
        ("13.2", None, False),
        (None, 13000, False),
        ("unknown", 13000, False),
    ],
)
def test_cuda_build_warning(monkeypatch, caplog, torch_cuda, build, warn):
    # A mutable default or release version string cannot describe the loaded binary.
    monkeypatch.setenv("SONAR_MAIN_CUDA_VERSION", "13.2")
    ops = SimpleNamespace()
    if build is not None:
        ops.get_cuda_build_version = lambda: build
    monkeypatch.setattr(torch.ops, "_C_cuda_utils", ops)
    monkeypatch.setattr(torch.version, "cuda", torch_cuda)
    logger = init_logger(f"{__name__}.{torch_cuda}.{build}")
    for _ in range(2):
        warn_if_cuda_version_mismatch(logger)
    messages = [record.getMessage() for record in caplog.records if record.name == logger.name]
    if warn:
        assert len(messages) == 1
        assert f"PyTorch was built for CUDA {torch_cuda} and Sonar for CUDA 13.0" in messages[0]
        assert "cu130" in messages[0]
    else:
        assert not messages
