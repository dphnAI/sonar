# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def cuda_driver(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Exercise the real dynamic loader without depending on the test host GPU."""
    compiler = shutil.which("cc")
    if platform.system() != "Linux" or compiler is None:
        pytest.skip("CUDA driver probe tests require Linux and a C compiler")
    assert compiler is not None
    directory = tmp_path_factory.mktemp("cuda compat")
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-x", "c", "-", "-o", str(directory / "libcuda.so.1")],
        input="""
        #include <stdlib.h>
        static int value(const char *name, int fallback) {
            const char *text = getenv(name);
            return text ? atoi(text) : fallback;
        }
        int cuDriverGetVersion(int *version) {
            *version = value("TEST_DRIVER_API", 13020);
            return value("TEST_DRIVER_STATUS", 0);
        }
        int cuInit(unsigned int flags) {
            return value("TEST_INIT_STATUS", 0);
        }
        int cuDeviceGetCount(int *count) {
            *count = value("TEST_DEVICE_COUNT", 1);
            return value("TEST_COUNT_STATUS", 0);
        }
        """,
        text=True,
        check=True,
        capture_output=True,
    )
    return directory


@pytest.fixture
def installer_environment(tmp_path: Path) -> dict[str, str]:
    commands = {
        "uname": 'case "$1" in -s) echo "$TEST_OS";; -m) echo "$TEST_MACHINE";; *) exit 1;; esac',
        "nvidia-smi": (
            'case "${1:-}" in\n'
            '  -L) echo "GPU 0: Test GPU";;\n'
            '  --query-gpu=compute_cap) printf "%s\\n" "$TEST_COMPUTE_CAPS";;\n'
            '  "") echo "$TEST_CUDA_LABEL: $TEST_CUDA_VERSION";;\n'
            "  *) exit 1;;\n"
            "esac"
        ),
        "getconf": 'echo "glibc 2.35"',
        "ldconfig": 'echo "libnuma.so.1"',
        "uv": "exit 99",
    }
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in commands.items():
        command = bin_dir / name
        command.write_text(f"#!/bin/sh\n{body}\n")
        command.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "SONAR_BASE_URL": "https://sonar.invalid",
        "TEST_OS": "Linux",
        "TEST_MACHINE": "aarch64",
        "TEST_COMPUTE_CAPS": "11.0",
        "TEST_CUDA_VERSION": "13.2",
        "TEST_CUDA_LABEL": "CUDA Version",
        "SONAR_ENABLE_CUDA_COMPATIBILITY": "0",
        "SONAR_CUDA_COMPATIBILITY_PATH": "",
    }


def _installer_dry_run(
    tmp_path: Path, env: dict[str, str], backend: str, channel: str = "release", *options: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "sh",
            str(Path(__file__).resolve().parents[2] / "docs/public/install.sh"),
            "--yes",
            "--dry-run",
            "--backend",
            backend,
            "--channel",
            channel,
            "--venv",
            str(tmp_path / "venv"),
            *options,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("machine", "backend", "channel"),
    [
        ("aarch64", "auto", "release"),
        ("arm64", "cuda", "nightly"),
        ("amd64", "cuda", "release"),
        ("x86_64", "auto", "nightly"),
        ("x86_64", "cu130", "release"),
        ("amd64", "cu130", "nightly"),
        ("aarch64", "cpu", "release"),
    ],
)
def test_installer_selects_platform_index(
    tmp_path: Path,
    installer_environment: dict[str, str],
    cuda_driver: Path,
    machine: str,
    backend: str,
    channel: str,
) -> None:
    installer_environment.update(TEST_MACHINE=machine, TEST_COMPUTE_CAPS="8.0", LD_LIBRARY_PATH=str(cuda_driver))
    result = _installer_dry_run(tmp_path, installer_environment, backend, channel)

    assert result.returncode == 0, result.stdout + result.stderr
    architecture = "aarch64" if machine in ("aarch64", "arm64") else "x86_64"
    selected_backend = "cuda" if backend == "auto" else backend
    index = f"https://sonar.invalid/whl/{channel}/{selected_backend}/{architecture}/simple"
    assert index in result.stdout
    if selected_backend in ("cuda", "cu130"):
        variant = "cu132" if selected_backend == "cuda" else "cu130"
        assert f"https://download.pytorch.org/whl/{variant}" in result.stdout
    else:
        assert "'--torch-backend' 'cpu'" in result.stdout
    assert not (tmp_path / "venv").exists()


@pytest.mark.parametrize("cuda_label", ["CUDA Version", "CUDA UMD Version"])
@pytest.mark.parametrize(
    ("machine", "os_name", "cuda_version", "compute_caps", "error"),
    [
        ("aarch64", "Linux", "13.2", "8.0", None),
        ("aarch64", "Linux", "13.2", "11.0", None),
        ("aarch64", "Linux", "13.2", "11.0\n12.1", None),
        ("x86_64", "Linux", "13.2", "12.1", None),
        ("x86_64", "Linux", "13.4", "12.0", None),
        ("x86_64", "Linux", "13.2", "11.0", "compute capability: 11.0"),
        ("aarch64", "Linux", "13.2", "8.7", "compute capability: 8.7"),
        ("aarch64", "Linux", "13.2", "11.0\n8.7", "compute capability: 8.7"),
        ("aarch64", "Linux", "12.9", "11.0", "requires CUDA 13.2"),
        ("aarch64", "Linux", "13.0", "11.0", "requires CUDA 13.2"),
        ("aarch64", "Linux", "13.2", "", "Could not determine"),
        ("aarch64", "Darwin", "13.2", "11.0", "does not publish a cuda wheel"),
        ("ppc64le", "Linux", "13.2", "8.0", "does not publish wheels"),
    ],
)
def test_installer_validates_cuda_platform(
    tmp_path: Path,
    installer_environment: dict[str, str],
    machine: str,
    cuda_driver: Path,
    os_name: str,
    cuda_version: str,
    cuda_label: str,
    compute_caps: str,
    error: str | None,
) -> None:
    installer_environment.update(
        TEST_MACHINE=machine,
        TEST_OS=os_name,
        TEST_CUDA_VERSION=cuda_version,
        TEST_CUDA_LABEL=cuda_label,
        TEST_COMPUTE_CAPS=compute_caps,
    )
    installer_environment.update(
        LD_LIBRARY_PATH=str(cuda_driver), TEST_DRIVER_API="13000" if cuda_version in ("12.9", "13.0") else "13020"
    )
    result = _installer_dry_run(tmp_path, installer_environment, "cuda")

    if error is None:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "https://download.pytorch.org/whl/cu132" in result.stdout
    else:
        assert result.returncode != 0, result.stdout + result.stderr
        assert error in result.stderr
        assert "https://sonar.invalid/whl/" not in result.stdout
    assert not (tmp_path / "venv").exists()


@pytest.mark.parametrize(
    "backend,smi,api,expected",
    [
        ("auto", "13.0", "13000", "cu130"),
        ("cuda", "13.1", "13010", "cu130"),
        ("auto", "13.2", "13000", "cu130"),
        ("cuda", "12.9", "13020", "cuda"),
        ("cu130", "13.2", "13020", "cu130"),
    ],
)
def test_installer_selects_loaded_cuda_api(
    tmp_path: Path, installer_environment, cuda_driver: Path, backend, smi, api, expected
) -> None:
    installer_environment.update(
        TEST_MACHINE="x86_64",
        TEST_COMPUTE_CAPS="8.0",
        TEST_CUDA_VERSION=smi,
        LD_LIBRARY_PATH=str(cuda_driver),
        TEST_DRIVER_API=api,
    )
    result = _installer_dry_run(tmp_path, installer_environment, backend)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"/whl/release/{expected}/x86_64/simple" in result.stdout
    variant = "cu130" if expected == "cu130" else "cu132"
    assert f"https://download.pytorch.org/whl/{variant}" in result.stdout


@pytest.mark.parametrize(
    "backend,overrides,error",
    [
        ("auto", {"TEST_DRIVER_API": "12090"}, "requires CUDA 13.0"),
        ("cu130", {"TEST_DRIVER_API": "12090"}, "requires CUDA 13.0"),
        ("auto", {"TEST_DRIVER_API": "13000", "TEST_INIT_STATUS": "803"}, "cuInit failed"),
        ("cuda", {"TEST_DEVICE_COUNT": "0"}, "exposes no devices"),
        ("cu130", {"TEST_COMPUTE_CAPS": "11.0"}, "compute capability: 11.0"),
        ("auto", {"TEST_DRIVER_API": "13000", "SONAR_ENABLE_CUDA_COMPATIBILITY": "1"}, "requires CUDA 13.2"),
    ],
)
def test_installer_rejects_unusable_x86_cuda(
    tmp_path: Path, installer_environment, cuda_driver: Path, backend, overrides, error
) -> None:
    installer_environment.update(
        TEST_MACHINE="x86_64",
        TEST_COMPUTE_CAPS="8.0",
        LD_LIBRARY_PATH=str(cuda_driver),
        SONAR_CUDA_COMPATIBILITY_PATH=str(cuda_driver),
    )
    installer_environment.update(overrides)
    result = _installer_dry_run(tmp_path, installer_environment, backend)
    assert result.returncode != 0
    assert error in result.stderr
    assert "/whl/" not in result.stdout


@pytest.mark.parametrize("backend", ["auto", "cuda", "cu130"])
def test_installer_skips_cuda_probe(tmp_path: Path, installer_environment, backend) -> None:
    installer_environment.update(TEST_MACHINE="x86_64", TEST_CUDA_VERSION="12.9", TEST_DEVICE_COUNT="0")
    result = _installer_dry_run(tmp_path, installer_environment, backend, "release", "--skip-platform-checks")
    assert result.returncode == 0, result.stdout + result.stderr
    expected = "cu130" if backend == "cu130" else "cuda"
    assert f"/whl/release/{expected}/x86_64/simple" in result.stdout


def test_installer_has_no_arm_cu130_wheel(tmp_path: Path, installer_environment) -> None:
    result = _installer_dry_run(tmp_path, installer_environment, "cu130", "release", "--skip-platform-checks")
    assert result.returncode != 0
    assert "does not publish a cu130 wheel" in result.stderr


@pytest.mark.parametrize("explicit_path", [False, True])
@pytest.mark.parametrize(
    "overrides,error",
    [
        ({}, None),
        ({"TEST_DRIVER_API": "13000"}, "requires CUDA 13.2"),
        ({"TEST_DRIVER_STATUS": "999"}, "cuDriverGetVersion failed"),
        ({"TEST_INIT_STATUS": "803"}, "cuInit failed"),
        ({"TEST_DEVICE_COUNT": "0"}, "exposes no devices"),
        ({"TEST_COUNT_STATUS": "100"}, "cuDeviceGetCount failed"),
        ({"TEST_COMPUTE_CAPS": "8.7"}, "compute capability: 8.7"),
    ],
)
def test_installer_probes_compatibility_driver(
    tmp_path: Path, installer_environment: dict[str, str], cuda_driver: Path, explicit_path: bool, overrides, error
) -> None:
    installer_environment.update(
        TEST_CUDA_VERSION="13.0",
        LD_LIBRARY_PATH=str(tmp_path / "unused"),
        SONAR_ENABLE_CUDA_COMPATIBILITY="true" if explicit_path else "0",
        SONAR_CUDA_COMPATIBILITY_PATH=str(cuda_driver),
    )
    if not explicit_path:
        installer_environment["LD_LIBRARY_PATH"] = str(cuda_driver)
    installer_environment.update(overrides)
    result = _installer_dry_run(tmp_path, installer_environment, "cuda")
    if error is None:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "https://download.pytorch.org/whl/cu132" in result.stdout
        export = next(line.strip() for line in result.stdout.splitlines() if "export LD_LIBRARY_PATH=" in line)
        subprocess.run(
            [
                "sh",
                "-c",
                f"{export}; exec python3 -c 'import ctypes; assert ctypes.CDLL(\"libcuda.so.1\").cuInit(0) == 0'",
            ],
            env={**installer_environment, "LD_LIBRARY_PATH": ""},
            capture_output=True,
            text=True,
            check=True,
        )
    else:
        assert result.returncode != 0, result.stdout + result.stderr
        assert error in result.stderr
        assert "https://sonar.invalid/whl/" not in result.stdout
    assert not (tmp_path / "venv").exists()


def test_installer_rejects_missing_explicit_compatibility_library(tmp_path: Path, installer_environment) -> None:
    installer_environment.update(
        TEST_CUDA_VERSION="13.0",
        SONAR_ENABLE_CUDA_COMPATIBILITY="1",
        SONAR_CUDA_COMPATIBILITY_PATH=str(tmp_path / "missing"),
    )
    result = _installer_dry_run(tmp_path, installer_environment, "cuda")
    assert result.returncode != 0
    assert "CUDA compatibility library not found" in result.stderr
    assert not (tmp_path / "venv").exists()


def _wheel(name: str, version: str, *, dependency: bool = False) -> tuple[str, bytes]:
    module = name.replace("-", "_")
    dist_info = f"{module}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    source = f'__version__ = "{version}"\n'
    if dependency:
        metadata += "Requires-Dist: sonar-installer-test-dependency==1.0\n"
        source += "import sonar_installer_test_dependency\n"
    files = {
        f"{module}/__init__.py": source,
        f"{dist_info}/METADATA": metadata,
        f"{dist_info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[f"{dist_info}/RECORD"] = "".join(f"{path},,\n" for path in files) + f"{dist_info}/RECORD,,\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)
    return f"{module}-{version}-py3-none-any.whl", buffer.getvalue()


@pytest.mark.parametrize(
    ("preflight_status", "resolution_status", "already_installed", "index_content"),
    [
        pytest.param(404, 404, False, "wheel", id="missing-index"),
        pytest.param(503, 503, False, "wheel", id="unavailable-index"),
        pytest.param(200, 404, False, "wheel", id="index-disappears"),
        pytest.param(200, 503, False, "wheel", id="index-fails-during-resolution"),
        pytest.param(200, 404, True, "wheel", id="cannot-reuse-unrelated-install"),
        pytest.param(200, 200, False, "wheel", id="trusted-package-public-dependency"),
        pytest.param(200, 200, True, "wheel", id="replace-unrelated-install"),
        pytest.param(200, 200, False, "empty", id="empty-index"),
        pytest.param(200, 200, False, "unrelated", id="unrelated-page"),
        pytest.param(200, 200, False, "sdist", id="source-distribution-only"),
        pytest.param(200, 200, False, "missing-torch", id="missing-torch-index"),
    ],
)
@pytest.mark.parametrize("platform_backend", ["default", "cuda", "cu130"])
def test_installer_pins_sonar_index(
    tmp_path: Path,
    preflight_status: int,
    platform_backend: str,
    resolution_status: int,
    already_installed: bool,
    index_content: str,
) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required for installer integration tests")
        return
    architecture = platform.machine().lower()
    if sys.platform != "linux" or architecture not in ("x86_64", "aarch64"):
        pytest.skip("installer integration test requires a supported Linux platform")
    backend = "rocm" if architecture == "x86_64" else "cpu"
    variant = {"cuda": "cu132", "cu130": "cu130"}.get(platform_backend)
    if variant:
        backend = platform_backend
    if backend == "cu130":
        architecture = "x86_64"
    if index_content == "missing-torch" and not variant:
        pytest.skip("CUDA-specific index failure")
    if backend == "cpu":
        try:
            ctypes.CDLL("libnuma.so.1")
        except OSError:
            pytest.skip("CPU installer requires libnuma; tests must not install system packages")

    trusted_version = "0.1+cu130" if backend == "cu130" else "0.1"
    trusted_name, trusted_wheel = _wheel("sonar", trusted_version, dependency=True)
    unrelated_name, unrelated_wheel = _wheel("sonar", "9.9")
    dependency_name, dependency_wheel = _wheel("sonar-installer-test-dependency", "1.0")
    wheels = {
        f"/files/{trusted_name}": trusted_wheel,
        f"/files/{unrelated_name}": unrelated_wheel,
        f"/files/{dependency_name}": dependency_wheel,
    }
    torch_pages = {}
    public_torch_pages = {}
    for package in ("torch", "torchvision", "torchaudio", "torchcodec"):
        name, wheel = _wheel(package, f"1.0+{variant}")
        wheels[f"/files/{name}"] = wheel
        torch_pages[f"/torch/{variant}/{package}/"] = name
        name, wheel = _wheel(package, "9.9+cpu")
        wheels[f"/files/{name}"] = wheel
        public_torch_pages[f"/fallback/simple/{package}/"] = name
    trusted_page = f"/whl/release/{backend}/{architecture}/simple/sonar/"
    fallback_page = "/fallback/simple/sonar/"
    dependency_page = "/fallback/simple/sonar-installer-test-dependency/"
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            requests.append(self.path)
            if self.path not in wheels:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(wheels[self.path])))
            self.end_headers()

        def do_GET(self) -> None:
            requests.append(self.path)
            if self.path == trusted_page:
                status = preflight_status if requests.count(trusted_page) == 1 else resolution_status
                if status != 200:
                    self.send_error(status)
                    return
                name = trusted_name
            elif self.path == fallback_page:
                name = unrelated_name
            elif self.path == dependency_page:
                name = dependency_name
            elif self.path in torch_pages:
                if index_content == "missing-torch":
                    self.send_error(404)
                    return
                name = torch_pages[self.path]
            elif self.path in public_torch_pages:
                name = public_torch_pages[self.path]
            elif self.path in wheels:
                payload = wheels[self.path]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            else:
                self.send_error(404)
                return
            if self.path == trusted_page and index_content == "empty":
                payload = b"<html><body></body></html>"
            elif self.path == trusted_page and index_content == "unrelated":
                payload = b'<html><body><a href="/login">Sign in to access the internet</a></body></html>'
            elif self.path == trusted_page and index_content == "sdist":
                payload = b'<a href="/files/sonar-0.1.tar.gz">sonar-0.1.tar.gz</a>'
            else:
                payload = f'<a href="/files/{name}">{name}</a>'.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    env = {key: value for key, value in os.environ.items() if not key.startswith("UV_")}
    env.update(
        SONAR_BASE_URL=base_url,
        UV_DEFAULT_INDEX=f"{base_url}/fallback/simple",
        UV_NO_CONFIG="1",
        UV_NO_SOURCES="1",
        UV_CACHE_DIR=str(tmp_path / "uv-cache"),
        UV_PYTHON_DOWNLOADS="never",
        UV_HTTP_RETRIES="0",
        NO_PROXY="127.0.0.1,localhost",
    )
    if variant:
        # Emulate an older uv's enum while delegating resolution to the real uv.
        # Only redirect the public index URL; source selection remains uv's job.
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        wrapper = bin_dir / "uv"
        wrapper.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if 'cu132' in args or '--torch-backend=cu132' in args:\n"
            "    sys.exit('invalid torch backend: cu132')\n"
            "if '--requirements' in args:\n"
            "    project = pathlib.Path(args[args.index('--requirements') + 1])\n"
            "    project.write_text(project.read_text().replace(\n"
            "        'https://download.pytorch.org/whl/',\n"
            f"        {base_url + '/torch/'!r}))\n"
            f"os.execv({uv!r}, [{uv!r}, *args])\n"
        )
        wrapper.chmod(0o755)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
        if backend == "cu130" and platform.machine() != "x86_64":
            # All test wheels are pure Python. Simulate an x86 host on ARM runners.
            uname = bin_dir / "uname"
            uname.write_text('#!/bin/sh\nif [ "$1" = -m ]; then echo x86_64; else echo Linux; fi\n')
            uname.chmod(0o755)
            (tmp_path / "sitecustomize.py").write_text("import platform\nplatform.machine = lambda: 'x86_64'\n")
            env["PYTHONPATH"] = str(tmp_path)
    venv = tmp_path / "venv"
    try:
        if preflight_status == 200:
            subprocess.run([uv, "venv", "--python", sys.executable, str(venv)], env=env, check=True)
        python = str(venv / "bin/python")
        if already_installed:
            unrelated = tmp_path / unrelated_name
            unrelated.write_bytes(unrelated_wheel)
            existing = [str(unrelated)]
            if variant:
                other = "cu132" if variant == "cu130" else "cu130"
                for package in ("torch", "torchvision", "torchaudio", "torchcodec"):
                    filename, payload = _wheel(package, f"1.0+{other}")
                    (tmp_path / filename).write_bytes(payload)
                    existing.append(str(tmp_path / filename))
            subprocess.run([uv, "pip", "install", "--python", python, *existing], env=env, check=True)
        result = subprocess.run(
            [
                "sh",
                str(Path(__file__).resolve().parents[2] / "docs/public/install.sh"),
                "--yes",
                "--backend",
                backend,
                "--channel",
                "release",
                "--skip-platform-checks",
                "--venv",
                str(venv),
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if preflight_status == resolution_status == 200 and index_content == "wheel":
            assert result.returncode == 0, result.stdout + result.stderr
            installed = subprocess.check_output(
                [python, "-I", "-c", "import sonar; print(sonar.__version__)"], text=True
            ).strip()
            assert installed == trusted_version
            assert dependency_page in requests
            if variant:
                versions = json.loads(
                    subprocess.check_output(
                        [
                            python,
                            "-I",
                            "-c",
                            (
                                "import importlib.metadata as m, json; "
                                "print(json.dumps([m.version(p) for p in "
                                "('torch', 'torchvision', 'torchaudio', 'torchcodec')]))"
                            ),
                        ],
                        text=True,
                    )
                )
                assert versions == [f"1.0+{variant}"] * 4
        elif preflight_status != 200:
            assert result.returncode != 0, result.stdout + result.stderr
            assert not venv.exists()
        else:
            assert result.returncode != 0, result.stdout + result.stderr
            installed = json.loads(
                subprocess.check_output(
                    [
                        python,
                        "-I",
                        "-c",
                        (
                            "import importlib.metadata as m, json; "
                            "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"
                        ),
                    ],
                    text=True,
                )
            )
            assert installed.get("sonar") == ("9.9" if already_installed else None)
            assert not (venv / ".sonar-install.json").exists()
        assert fallback_page not in requests, result.stdout + result.stderr
        if variant:
            assert not set(public_torch_pages).intersection(requests)
            assert f"/torch/{variant}/sonar-installer-test-dependency/" not in requests
        if index_content == "sdist":
            assert "/files/sonar-0.1.tar.gz" not in requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
