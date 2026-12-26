# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch version checks.

Kept free of other Sonar imports so that early importers such as
`sonar.env_override` don't pull in `sonar.utils.torch_utils`, which resolves
`current_platform` at import time.
"""

import importlib.metadata
from typing import TYPE_CHECKING

import torch
from packaging import version
from packaging.version import Version

if TYPE_CHECKING:
    from sonar.logger import _SonarLogger


def warn_if_cuda_version_mismatch(logger: "_SonarLogger") -> None:
    """Compare PyTorch with the loaded Sonar extension, without touching a device."""
    # Older precompiled extensions may not report their build toolkit.
    get_build_version = getattr(torch.ops._C_cuda_utils, "get_cuda_build_version", None)
    parts = (torch.version.cuda or "").split(".")[:2]
    if get_build_version is None or len(parts) != 2 or not all(part.isdecimal() for part in parts):
        return

    build = get_build_version()
    major, minor = build // 1000, build % 1000 // 10
    if (int(parts[0]), int(parts[1])) != (major, minor):
        logger.warning_once(
            "PyTorch was built for CUDA %s and Sonar for CUDA %d.%d. "
            "Kernels may fail to load or run. Install PyTorch from the cu%d%d index or rebuild Sonar.",
            ".".join(parts),
            major,
            minor,
            major,
            minor,
            scope="process",
        )


# Helper function used in testing.
def _is_torch_equal_or_newer(torch_version: str, target: str) -> bool:
    return version.parse(torch_version) >= version.parse(target)


def is_torch_equal_or_newer(target: str) -> bool:
    """Check if the installed torch version is >= the target version
    (a string like "2.6.0").
    """
    try:
        return _is_torch_equal_or_newer(str(torch.__version__), target)
    except Exception:
        # Fallback to PKG-INFO to load the package info, needed by the doc gen.
        return Version(importlib.metadata.version("torch")) >= Version(target)


def _is_torch_equal(target: str) -> bool:
    assert target.count(".") == 2
    torch_version = str(torch.__version__)
    torch_version = version.parse(torch_version)
    # torch version is like "2.6.0.dev20240101" or "2.6.0.dev20240101+cpu"
    # or "2.6.0+cu128" but never "2.6.0.1"
    return torch_version >= version.parse(target) and version.parse(target + ".1") > torch_version


def is_torch_equal(target: str) -> bool:
    """Check if the installed torch version is == the target version
    (a string like "2.6.0").
    """
    try:
        return _is_torch_equal(target)
    except Exception:
        return Version(importlib.metadata.version("torch")) == Version(target)
