# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("architecture", ["x86_64", "aarch64"])
@pytest.mark.parametrize(("backend", "local"), [("cuda", "cu132"), ("cu130", "cu130")])
def test_cuda_pr_wheel(tmp_path: Path, backend: str, local: str, architecture: str) -> None:
    root = Path(__file__).resolve().parents[2]
    (tmp_path / ".github").symlink_to(root / ".github", target_is_directory=True)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("-c", "core.hooksPath=/dev/null", "commit", "--allow-empty", "-qm", "release")
    git("tag", "v1.2.3")
    target = git("rev-parse", "HEAD")
    build = tmp_path / "docker/export_wheels.sh"
    build.parent.mkdir()
    build.write_text(
        f"#!{sys.executable}\n"
        "import os, zipfile\n"
        "version = os.environ['SONAR_VERSION_OVERRIDE']\n"
        "arch = os.environ['PLATFORM_ARCHITECTURE']\n"
        "with zipfile.ZipFile(f'wheels/main/sonar-{version}-cp311-abi3-linux_{arch}.whl', 'w') as wheel:\n"
        "    wheel.writestr(f'sonar-{version}.dist-info/METADATA', f'Version: {version}\\n')\n"
    )
    build.chmod(0o755)
    rclone = tmp_path / "rclone-bin/rclone"
    rclone.parent.mkdir()
    rclone.write_text(
        """#!/bin/bash
set -eu
case "$1" in
  purge) printf '%s' "$2" >purged ;;
  copyto) mkdir -p "$(dirname "$3")"; cp "$2" "$3" ;;
  *) exit 1 ;;
esac
"""
    )
    rclone.chmod(0o755)
    subprocess.run(
        ["bash", ".github/scripts/build_pr_wheel.sh", "wheels/main", "pages"],
        cwd=tmp_path,
        env={
            **os.environ,
            "B2_S3_BUCKET": "test",
            "B2_PUBLIC_BASE_URL": "https://storage.test",
            "RUNNER_TEMP": str(tmp_path),
            "TARGET_COMMIT": target,
            "PR_WHEEL_NUMBER": "42",
            "PLATFORM_BACKEND": backend,
            "PLATFORM_VERSION_LOCAL": local,
            "PLATFORM_ARCHITECTURE": architecture,
            "PLATFORM_BUILD_SCRIPT": str(build) if backend == "cu130" or architecture == "aarch64" else "",
        },
        check=True,
    )
    platform = f"42/{backend}/{architecture}"
    remote = f"b2:test/pull-requests/{platform}"
    assert (tmp_path / "purged").read_text() == remote
    (uploaded,) = (tmp_path / remote / "wheels").glob("*.whl")
    assert uploaded.name.startswith("sonar-1.2.4.dev")
    assert f"+{local}.pr42.g{target[:9]}-" in uploaded.name
    index = (tmp_path / remote / "simple/sonar/index.html").read_text()
    assert index == (tmp_path / "pages/whl/pr" / platform / "simple/sonar/index.html").read_text()
    public = f"https://storage.test/pull-requests/{platform}"
    assert f"--extra-index-url {public}/simple" in index
    assert f"--torch-backend {local}" in index
    digest = hashlib.sha256(uploaded.read_bytes()).hexdigest()
    assert f"{public}/wheels/{uploaded.name.replace('+', '%2B')}#sha256={digest}" in index
