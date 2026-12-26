# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("channel", ["release", "nightly"])
@pytest.mark.parametrize(
    ("backend", "architecture"),
    [(backend, arch) for backend in ("cuda", "cu130", "cpu", "metal") for arch in ("x86_64", "aarch64")],
)
def test_publish_platform_wheels_filters_distribution(
    tmp_path: Path, channel: str, backend: str, architecture: str
) -> None:
    root = Path(__file__).resolve().parents[2]
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    local_version = "" if backend == "cuda" else f"+{backend}"
    current = f"sonar-1.0{local_version}-cp311-abi3-linux_{architecture}.whl"
    stale = f"sonar-1.0{local_version}-cp310-abi3-linux_{architecture}.whl"
    previous = f"sonar-0.9{local_version}-cp311-abi3-linux_{architecture}.whl"
    legacy = f"sonar_engine-1.0{local_version}-cp311-abi3-linux_{architecture}.whl"
    unrelated = f"other_engine-1.0-cp311-abi3-linux_{architecture}.whl"
    for name in (current, legacy, unrelated):
        (wheel_dir / name).write_bytes(name.encode())

    calls = tmp_path / "calls.jsonl"
    remote_wheels = tmp_path / "remote.json"
    remote_wheels.write_text(json.dumps([current, stale, previous, legacy, unrelated]))
    rclone = tmp_path / "rclone"
    rclone.write_text(
        f"#!{sys.executable}\n"
        "import fnmatch, json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['RCLONE_CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "state = Path(os.environ['REMOTE_WHEELS'])\n"
        "names = json.loads(state.read_text())\n"
        "if args[0] == 'lsf':\n"
        "    pattern = args[args.index('--include') + 1]\n"
        "    print('\\n'.join(name for name in names if fnmatch.fnmatchcase(name, pattern)))\n"
        "elif args[0] == 'deletefile':\n"
        "    names.remove(args[1].rsplit('/', 1)[-1])\n"
        "    state.write_text(json.dumps(names))\n"
        "elif args[0] != 'copyto':\n"
        "    raise SystemExit(f'Unexpected command: {args}')\n"
    )
    rclone.chmod(0o755)
    output = tmp_path / "indexes"
    subprocess.run(
        [
            "bash",
            str(root / ".github/scripts/publish_platform_wheels.sh"),
            str(wheel_dir),
            channel,
            backend,
            architecture,
            str(output),
        ],
        cwd=root,
        env={
            **os.environ,
            "B2_S3_BUCKET": "test-bucket",
            "B2_PUBLIC_BASE_URL": "https://wheels.example.test",
            "RCLONE_BIN": str(rclone),
            "RCLONE_CALLS": str(calls),
            "REMOTE_WHEELS": str(remote_wheels),
            "RUNNER_TEMP": str(tmp_path),
            "PRUNE_RELEASE_VERSION": "1.0",
        },
        check=True,
    )

    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    uploaded = [Path(command[1]).name for command in commands if command[0] == "copyto"]
    assert uploaded == [current, "index.html"]
    deleted = [command[1].rsplit("/", 1)[-1] for command in commands if command[0] == "deletefile"]
    assert deleted == [stale]
    index_dir = output / "whl" / channel / backend / architecture
    document = (index_dir / "simple/sonar/index.html").read_text()
    assert document == (index_dir / "index.html").read_text()
    assert current in document
    assert previous in document
    assert stale not in document
    assert legacy not in document
    assert unrelated not in document
    assert f"#sha256={hashlib.sha256(current.encode()).hexdigest()}" in document
    if backend in ("cuda", "cu130"):
        torch_backend = "cu132" if backend == "cuda" else "cu130"
        assert f"--torch-backend {torch_backend}" in document
        assert f"/whl/{channel}/{backend}/{architecture}/simple" in document
    remote = f"b2:test-bucket/platform-wheels/{channel}/{backend}/{architecture}"
    assert [command[2] for command in commands if command[0] == "copyto"] == [
        f"{remote}/wheels/{current}",
        f"{remote}/index.html",
    ]
    assert ["deletefile", f"{remote}/wheels/{stale}"] in commands
    encoded = current.replace("+", "%2B")
    assert f"/platform-wheels/{channel}/{backend}/{architecture}/wheels/{encoded}#sha256=" in document


def test_preserve_cuda_indexes(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/bash\nset -eu\nprintf %s "$5" >"$7"\n')
    curl.chmod(0o755)
    public = tmp_path / "public"
    subprocess.run(
        ["bash", ".github/scripts/preserve_wheel_indexes.sh", str(public)],
        cwd=root,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "SONAR_WHEEL_STORAGE_URL": "https://storage.test",
            "SONAR_SITE_URL": "https://site.test",
        },
        check=True,
    )
    for platform in ("cuda/x86_64", "cu130/x86_64", "cuda/aarch64", "cu130/aarch64"):
        for channel in ("release", "nightly"):
            index = public / "whl" / channel / platform
            url = f"https://storage.test/{channel}/{platform}/index.html"
            assert (index / "index.html").read_text() == url
            assert (index / "simple/sonar/index.html").read_text() == url
        assert (public / "nightly" / platform / "index.html").read_text() == f"https://site.test/nightly/{platform}/"


@pytest.mark.parametrize("backend", ["cuda", "cu130", "cpu", "rocm"])
def test_reconciled_commit_index_uses_pinned_generator(tmp_path: Path, backend: str) -> None:
    root = Path(__file__).resolve().parents[2]
    source = (root / ".github/scripts/reconcile_platform_wheels.sh").read_text()
    functions = "\n".join(
        name + "() {" + source.split(name + "() {", 1)[1].split("\n}", 1)[0] + "\n}"
        for name in ("encode_path", "write_commit_index")
    )
    rclone = tmp_path / "rclone"
    rclone.write_text('#!/bin/bash\nset -eu\ncp "$2" "$INDEX_CAPTURE"\n')
    rclone.chmod(0o755)
    document_path = tmp_path / "index.html"
    wheel = f"sonar-0.25.1.dev1+{backend}-cp311-abi3-linux_aarch64.whl"
    # Historical checkouts need not contain the current index generator.
    subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            functions + '\npublication_tools="$1"\nrclone="$2"\n'
            'public_root="https://wheels.example.test/$PLATFORM_BACKEND/aarch64"\n'
            'remote_root="b2:test/$PLATFORM_BACKEND/aarch64"\n'
            'write_commit_index abc123 "$3" deadbeef\n',
            "test",
            str(root / ".github/scripts"),
            str(rclone),
            wheel,
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "RUNNER_TEMP": str(tmp_path),
            "PLATFORM_BACKEND": backend,
            "PLATFORM_VERSION_LOCAL": "cu132" if backend == "cuda" else backend,
            "PLATFORM_ARCHITECTURE": "aarch64",
            "INDEX_CAPTURE": str(document_path),
        },
        check=True,
    )
    document = document_path.read_text()
    assert ("--torch-backend cu132" in document) == (backend == "cuda")
    assert ("--torch-backend cu130" in document) == (backend == "cu130")
    assert f"/{backend}/aarch64/commits/abc123" in document
    assert "#sha256=deadbeef" in document


@pytest.mark.parametrize(
    ("backend", "has_marker", "backfill"),
    [("cu130", False, False), ("cu130", True, True), ("cuda", False, True)],
)
def test_nightly_reconciles_stored_wheels(tmp_path: Path, backend: str, has_marker: bool, backfill: bool) -> None:
    root = Path(__file__).resolve().parents[2]
    (tmp_path / ".github").symlink_to(root / ".github", target_is_directory=True)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    (tmp_path / "pyproject.toml").write_text('name = "sonar"\n')
    git("add", "pyproject.toml")
    commits = []
    for message in ("before", "intermediate", "target"):
        git("-c", "core.hooksPath=/dev/null", "commit", "--allow-empty", "-qm", message)
        commits.append(git("rev-parse", "HEAD"))
    before, intermediate, target = commits

    rclone = tmp_path / "rclone-bin/rclone"
    rclone.parent.mkdir()
    rclone.write_text(
        """#!/bin/bash
set -eu
case "$1" in
  cat) cat "$2" ;;
  rcat) mkdir -p "$(dirname "$2")"; cat >"$2" ;;
  copyto) mkdir -p "$(dirname "$3")"; cp "$2" "$3" ;;
  lsf) cd "$2" || exit 3; find . -name 'sonar-*.whl' | cut -c3- ;;
  *) exit 1 ;;
esac
"""
    )
    rclone.chmod(0o755)
    remote = tmp_path / "b2:test/platform-wheels/nightly" / backend / "x86_64"
    marker = remote / "_ci/last-built-main.txt"
    if has_marker:
        marker.parent.mkdir(parents=True)
        marker.write_text(before)
    local = "cu132" if backend == "cuda" else backend
    for commit in (intermediate, target):
        directory = remote / "commits" / commit
        directory.mkdir(parents=True)
        (directory / f"sonar-1.0.dev1+{local}.g{commit[:9]}-cp311-abi3-linux_x86_64.whl").touch()
    subprocess.run(
        ["bash", ".github/scripts/reconcile_platform_wheels.sh", "wheels/main", "pages"],
        cwd=tmp_path,
        env={
            **os.environ,
            "B2_S3_BUCKET": "test",
            "B2_PUBLIC_BASE_URL": "https://storage.test",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_SHA": target,
            "PUSH_BEFORE": before,
            "PLATFORM_BUILD_SCRIPT": "/bin/false",
            "PLATFORM_BACKEND": backend,
            "PLATFORM_VERSION_LOCAL": local,
            "PLATFORM_ARCHITECTURE": "x86_64",
        },
        check=True,
    )
    assert marker.read_text().strip() == target
    assert (remote / "commits" / intermediate / "sonar/index.html").exists() == backfill
    tip = (remote / "sonar/index.html").read_text()
    assert f"--torch-backend {local}" in tip
    assert f"/{backend}/x86_64/commits/{target}/sonar-1.0.dev1%2B{local}.g{target[:9]}" in tip
    index = tmp_path / "pages/whl/nightly" / backend / "x86_64/simple/sonar/index.html"
    document = index.read_text()
    assert document == (remote / "index.html").read_text()
    assert f"/whl/nightly/{backend}/x86_64/simple" in document
    assert f"--torch-backend {local}" in document
