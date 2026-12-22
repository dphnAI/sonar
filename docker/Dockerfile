# syntax=docker/dockerfile:1.27@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e
# The Sonar Dockerfile is used to construct Sonar image that can be directly used
# to run the OpenAI compatible server.

# Please update any changes made here to
# docs/contributing/dockerfile/dockerfile.md and
# docs/assets/contributing/dockerfile-stages-dependency.png

# =============================================================================
# STAGE MAP
# =============================================================================
# The file is five phases, in this order. A `# ====` banner opens each phase
# and a `####` banner opens each stage, so searching for `STAGE: <name>` or
# `PHASE <n>` jumps to it. Stages appear in the order listed here.
#
# PHASE 1, build environment (manylinux):
#   toolchain            compilers, sccache, uv venv           (no Python requirements)
#   ├─ requirement-pins  PyTorch/FlashInfer/Rubin pins plus [tool.uv]
#   │                    cut out of pyproject.toml (each cached by content)
#   └─ base              + PyTorch                             (no other requirement edit reruns it)
#
# PHASE 2, build artifacts (each top-level stage names its phase 1 parent):
#   hybrid-test-wheels  [base]       mamba-ssm / causal-conv1d wheels for the test image
#   rust-build-cache    [toolchain]  compiles the Rust frontend           (changes with rust/)
#   └─ rust-build                    stamps the commit's version into it   (reruns on every commit)
#   build-deps          [base]       + build requirements
#   ├─ csrc-build                    compiles the C++/CUDA extensions     (slow; changes with csrc/, cmake/, setup.py, sonar/envs.py)
#   │  └─ kernel-symbol-map-build → kernel-symbol-map  CI artifact, only built by its own bake target
#   └─ build                         packages the Sonar wheel              (reruns on every commit)
#   extensions-build    [base]       DeepEP wheels
#   dev                 [base]       + all runtime and dev requirements   (not used by CI)
#
# PHASE 3, runtime base (FROM the nvidia/cuda image):
#   sonar-runtime-base    Python, CUDA JIT tools, PyTorch, FlashInfer kernels, runtime requirements
#
# PHASE 4, CI test image (`--target test`):
#   test-deps  [sonar-runtime-base]  + test requirements, KV connectors and EFA (x86_64 CUDA 13), DeepEP
#   test-wheel [test-deps]         installs the wheel and splits it into native, Rust and Python files
#   test-src   [toolchain]         lays out the source tree
#   test       [test-deps]         adds the files from test-wheel and test-src in separate layers
#
# PHASE 5, release image (`--target sonar-openai`):
#   sonar-base  [sonar-runtime-base]  + DeepEP, Sonar wheel
#   └─ sonar-openai-base  + optional KV connectors and EFA, Rubin overrides, labels
#      ├─ sonar-sagemaker
#      └─ sonar-openai          release image (default `docker-bake.hcl` target)
#         └─ sonar-openai-nonroot  non-root variant (last stage, so `docker build` without --target builds it)
#
# Ordering rule: within a stage, steps that change rarely come first. A step
# reruns when its own inputs change or when any step above it reran, so keep
# per-commit inputs (the wheel, `COPY .`, `.git`) at the bottom.
# =============================================================================

# =============================================================================
# VERSION MANAGEMENT
# =============================================================================
# ARG defaults in this Dockerfile are the source of truth for pinned versions.
# docker/versions.json is auto-generated for use with docker buildx bake.
#
# When updating versions:
# 1. Edit the ARG defaults below
# 2. Run: python tools/generate_versions_json.py
#
# To query versions programmatically:
#   jq -r '.variable.CUDA_VERSION.default' docker/versions.json
#
# To build with bake:
#   docker buildx bake -f docker/docker-bake.hcl -f docker/versions.json
# =============================================================================

ARG CUDA_VERSION=13.2.1
ARG PYTHON_VERSION=3.14
ARG UBUNTU_VERSION=24.04
ARG INSTALL_RUBIN_PRERELEASE=false
# DeepEPv2 requires NCCL >= 2.30.4 (GIN backend).
# This version is used for CUDA 12+ builds to keep the DeepEP build and
# runtime NCCL versions compatible.
# DeepEPv2 GDA over EFA requires NCCL 2.31.x or later.
# NCCL >= 2.32.3 fixes P2P IPC registration reuse across multi-segment VMM
# allocations under expandable_segments (NVIDIA/nccl#2362).
ARG NCCL_VERSION=2.32.3
# cuBLAS bug 6854729: under concurrent GPU load, some GEMMs with beta != 0 can
# return wrong results on Blackwell, Blackwell Ultra and Rubin (introduced in
# 12.8.3, fixed in 13.6.3 and 13.8.2). torch pins an older nvidia-cublas as a
# transitive dep, so override it for CUDA 13+ builds. Set empty to disable.
# https://docs.nvidia.com/cuda/cublas-patch-release-notes/index.html
ARG CUBLAS_VERSION=13.8.2.12
# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors
# in the release image and in the CUDA 13 x86_64 test image.
ARG EFA_INSTALLER_VERSION=1.51.0
ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c

# By parameterizing the base images, we allow third-party to use their own
# base images. One use case is hermetic builds with base images stored in
# private registries that use a different repository naming conventions.
#
# Example:
# docker build --build-arg BUILD_BASE_IMAGE=registry.acme.org/mirror/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu20.04

# Important: We build with an old version of Ubuntu to maintain broad
# compatibility with other Linux OSes. The main reason for this is that the
# glibc version is baked into the distro, and binaries built with one glibc
# version are not backwards compatible with OSes that use an earlier version.
ARG BUILD_BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04
# Using cuda base image with minimal dependencies necessary for JIT compilation (FlashInfer, DeepGEMM, EP kernels)
ARG FINAL_BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION}

# By parameterizing the Deadsnakes repository URL, we allow third-party to use
# their own mirror. When doing so, we don't benefit from the transparent
# installation of the GPG key of the PPA, as done by add-apt-repository, so we
# also need a URL for the GPG key.
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL

# The PyPA get-pip.py script is a self contained script+zip file, that provides
# both the installer script and the pip base85-encoded zip archive. This allows
# bootstrapping pip in environment where a distribution package does not exist.
#
# By parameterizing the URL for get-pip.py installation script, we allow
# third-party to use their own copy of the script stored in a private mirror.
# We set the default value to the PyPA owned get-pip.py script.
#
# Reference: https://pip.pypa.io/en/stable/installation/#get-pip-py
ARG GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"

# PIP supports fetching the packages from custom indexes, allowing third-party
# to host the packages in private mirrors. The PIP_INDEX_URL and
# PIP_EXTRA_INDEX_URL are standard PIP environment variables to override the
# default indexes. By letting them empty by default, PIP will use its default
# indexes if the build process doesn't override the indexes.
#
# Uv uses different variables. We set them by default to the same values as
# PIP, but they can be overridden.
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG UV_INDEX_URL=${PIP_INDEX_URL}
ARG UV_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}

# PyTorch provides its own indexes for standard and nightly builds
ARG PYTORCH_CUDA_INDEX_BASE_URL=https://download.pytorch.org/whl

# PIP supports multiple authentication schemes, including keyring
# By parameterizing the PIP_KEYRING_PROVIDER variable and setting it to
# disabled by default, we allow third-party to use keyring authentication for
# their private Python indexes, while not changing the default behavior which
# is no authentication.
#
# Reference: https://pip.pypa.io/en/stable/topics/authentication/#keyring-support
ARG PIP_KEYRING_PROVIDER=disabled
ARG UV_KEYRING_PROVIDER=${PIP_KEYRING_PROVIDER}

# Flag enables built-in KV-connector dependency libs into docker images
ARG INSTALL_KV_CONNECTORS=false

# =============================================================================
# PHASE 1 of 5: BUILD ENVIRONMENT
# Rust uses the toolchain directly. CUDA builds also need the pinned PyTorch.
# =============================================================================

#################### STAGE: toolchain ####################
# Keep the compiler toolchain independent of Python requirements.
FROM ${BUILD_BASE_IMAGE} AS toolchain

ARG TARGETPLATFORM
ARG PYTHON_VERSION
ARG USE_SCCACHE
ARG SCCACHE_DOWNLOAD_URL
ARG SCCACHE_ENDPOINT
ARG SCCACHE_BUCKET_NAME=aphrodite-build-sccache
ARG SCCACHE_REGION_NAME=us-west-2
ARG SCCACHE_S3_NO_CREDENTIALS=0

ENV DEBIAN_FRONTEND=noninteractive
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_INSTALL_DIR=/opt/uv/bin

# Install system dependencies including build tools
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        ccache \
        software-properties-common \
        git \
        curl \
        sudo \
        python3-pip \
        libibverbs-dev \
        libelf-dev \
        libdw-dev \
    # DeepGEMM and DeepSelect require GCC 13's C++20 <format> support.
    && curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0xC8EC952E2A0E1FBDC5090F6A2C277A0A352154E5" \
        | gpg --dearmor -o /usr/share/keyrings/ubuntu-toolchain-r.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ubuntu-toolchain-r.gpg] https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") main" \
        > /etc/apt/sources.list.d/ubuntu-toolchain-r.list \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends gcc-13 g++-13 \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 130 --slave /usr/bin/g++ g++ /usr/bin/g++-13 \
    # Install python dev headers if available (needed for cmake FindPython on Ubuntu 24.04
    # which ships cmake 3.28 and requires Development.SABIModule; silently skipped on
    # Ubuntu 20.04/22.04 where python3.x-dev is not available without a PPA)
    && (apt-get install -y --no-install-recommends python${PYTHON_VERSION}-dev 2>/dev/null || true) \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    && /opt/uv/bin/uv venv --seed /opt/venv --python ${PYTHON_VERSION} \
    && rm -f /usr/bin/python3 /usr/bin/python3-config /usr/bin/pip \
    && ln -s /opt/venv/bin/python3 /usr/bin/python3 \
    && ln -s /opt/venv/bin/python3-config /usr/bin/python3-config \
    && ln -s /opt/venv/bin/pip /usr/bin/pip \
    && python3 --version && python3 -m pip --version

# Install sccache once in base so Rust and CMake/CUDA builds share the same
# binary and remote cache configuration.
RUN if [ "$USE_SCCACHE" = "1" ]; then \
        echo "Installing sccache..." \
        && case "${TARGETPLATFORM}" in \
          linux/arm64) SCCACHE_ARCH="aarch64" ;; \
          linux/amd64) SCCACHE_ARCH="x86_64" ;; \
          *) echo "Unsupported TARGETPLATFORM for sccache: ${TARGETPLATFORM}" >&2; exit 1 ;; \
        esac \
        && SCCACHE_VERSION="v0.8.1" \
        && SCCACHE_DL_URL="${SCCACHE_DOWNLOAD_URL:-https://github.com/mozilla/sccache/releases/download/${SCCACHE_VERSION}/sccache-${SCCACHE_VERSION}-${SCCACHE_ARCH}-unknown-linux-musl.tar.gz}" \
        && curl -L -o /tmp/sccache.tar.gz "${SCCACHE_DL_URL}" \
        && tar -xzf /tmp/sccache.tar.gz -C /tmp \
        && mv /tmp/sccache-${SCCACHE_VERSION}-${SCCACHE_ARCH}-unknown-linux-musl/sccache /usr/bin/sccache \
        && chmod +x /usr/bin/sccache \
        && rm -rf /tmp/sccache.tar.gz /tmp/sccache-${SCCACHE_VERSION}-${SCCACHE_ARCH}-unknown-linux-musl; \
    fi

ENV SCCACHE_BUCKET=${USE_SCCACHE:+${SCCACHE_BUCKET_NAME}}
ENV SCCACHE_REGION=${USE_SCCACHE:+${SCCACHE_REGION_NAME}}
ENV SCCACHE_S3_NO_CREDENTIALS=${USE_SCCACHE:+${SCCACHE_S3_NO_CREDENTIALS}}
ENV SCCACHE_IDLE_TIMEOUT=${USE_SCCACHE:+0}

# Activate virtual environment and add uv to PATH
ENV PATH="/opt/venv/bin:/opt/uv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/venv"

# Environment for uv
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy

# Verify GCC version
RUN gcc --version

WORKDIR /workspace

#################### STAGE: requirement-pins ####################
# Extract pins so each stage copies only the versions it needs.
FROM toolchain AS requirement-pins
ARG CUDA_VERSION
ARG INSTALL_RUBIN_PRERELEASE
COPY requirements/cuda.txt /tmp/cuda.txt
# flashinfer.txt also carries the pins of the FlashInfer dependencies that
# requirements/cuda.txt pins, so they are installed once, at the pinned version.
RUN mkdir /pins \
    && if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' /tmp/cuda.txt; \
    fi \
    && grep -E '^(torch|torchaudio|torchvision)==' /tmp/cuda.txt \
        | sed 's/[[:space:]]*#.*$//' > /pins/torch.txt \
    && test "$(wc -l < /pins/torch.txt)" -eq 3 \
    && grep -E '^(flashinfer-python|nvidia-cutlass-dsl(\[cu13\])?|apache-tvm-ffi|nvidia-cudnn-frontend)[=<>!~]' /tmp/cuda.txt \
        | sed 's/[[:space:]]*#.*$//' > /pins/flashinfer.txt \
    && test "$(wc -l < /pins/flashinfer.txt)" -eq 4
# Keep this file empty for builds that don't use Rubin pins.
COPY requirements/rubin-prerelease.txt /tmp/rubin-prerelease.txt
RUN if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        cp /tmp/rubin-prerelease.txt /pins/rubin-prerelease.txt; \
    else \
        : > /pins/rubin-prerelease.txt; \
    fi
# Extract only the uv settings that affect test dependencies.
COPY pyproject.toml tools/ci/extract_uv_config.py /tmp/
RUN python3 /tmp/extract_uv_config.py /tmp/pyproject.toml /pins/uv-pyproject.toml

#################### STAGE: base ####################
# Install PyTorch here and defer other runtime dependencies until after compilation.
FROM toolchain AS base

ARG INSTALL_RUBIN_PRERELEASE
ARG CUDA_VERSION
ARG PYTORCH_CUDA_INDEX_BASE_URL

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=requirement-pins /pins/rubin-prerelease.txt /tmp/sonar-requirements/rubin-prerelease.txt
# setup.py reads this path when packaging the compiled extensions.
COPY --from=requirement-pins /pins/torch.txt requirements/cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease PyTorch..." \
        && uv pip install --python /opt/venv/bin/python3 \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/sonar-requirements/rubin-prerelease.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 torch torchaudio torchvision --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        # uv searches --extra-index-url before --index-url, so the CUDA-specific
        # PyTorch index goes in --extra-index-url to be searched first. With
        # unsafe-first-match, PyTorch packages then come from that index rather
        # than PyPI's default CUDA build (for example cu130 in a cu132 image).
        uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

# Track PyTorch lib versions used during build and match in downstream instances.
# We do this for both nightly and release so we can strip dependencies/*.txt as needed.
# Otherwise library dependencies can upgrade/downgrade torch incorrectly.
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip freeze | grep -i "^torch=\|^torchvision=\|^torchaudio=" > torch_lib_versions.txt \
    && TORCH_LIB_VERSIONS=$(cat torch_lib_versions.txt | xargs) \
    && echo "Installed torch libs: ${TORCH_LIB_VERSIONS}"

# CUDA arch list used by torch
# Explicitly set the list to avoid issues with torch 2.2
# See https://github.com/pytorch/pytorch/pull/123243
# From versions.json: .torch.cuda_arch_list
ARG torch_cuda_arch_list='7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0+PTX'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}

# =============================================================================
# PHASE 2 of 5: BUILD ARTIFACTS
# The wheels that phases 4 and 5 install, plus the symbol map and dev image.
# =============================================================================

#################### STAGE: hybrid-test-wheels ####################
# mamba-ssm and causal-conv1d for the hybrid-model tests, built from pinned
# commits against base's torch. It rebuilds with base, in parallel with the
# longer csrc-build, so it adds no time to the image build. No arm64 or Rubin
# job runs these tests, so those builds leave /wheels empty. A failed build
# fails the image, except on torch nightly: its torch changes every run, so it
# warns, and only the hybrid jobs fail (in tools/check_hybrid_test_deps.py) instead
# of the whole nightly run.
FROM base AS hybrid-test-wheels
ARG max_jobs=2
COPY requirements/build/hybrid-test-deps.txt requirements/build/hybrid-test-deps.txt
COPY tools/build_hybrid_test_wheels.sh tools/build_hybrid_test_wheels.sh
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /wheels \
    && if [ "$TARGETPLATFORM" = "linux/arm64" ] || [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then exit 0; fi \
    && uv pip install --python /opt/venv/bin/python3 --require-hashes --reinstall \
        -r requirements/build/hybrid-test-deps.txt \
    && { MAX_JOBS=${max_jobs} bash tools/build_hybrid_test_wheels.sh /wheels \
         || { [ "${PYTORCH_NIGHTLY}" = "1" ] \
              && echo "WARNING: mamba-ssm/causal-conv1d failed to build against torch nightly" \
              && rm -rf /wheels/*; }; }

#################### STAGE: rust-build-cache ####################
# Rust can build alongside the CUDA extensions without PyTorch.
FROM toolchain AS rust-build-cache

ENV CARGO_BUILD_JOBS=4
ENV CARGO_NET_RETRY=10
ENV RUSTUP_MAX_RETRIES=10
ENV CARGO_HOME=/root/.cargo
ENV RUSTUP_HOME=/root/.rustup
ENV PATH=${CARGO_HOME}/bin:${PATH}
ENV SCCACHE_SERVER_PORT=4227

WORKDIR /workspace

COPY --from=rust-input \
    /rust-input/sonar/requirements/build/rust.txt \
    requirements/build/rust.txt

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        make \
        unzip \
        protobuf-compiler \
        libprotobuf-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable \
    && rustc --version \
    && cargo --version

RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install \
      --python /opt/venv/bin/python3 \
      -r requirements/build/rust.txt

COPY --from=rust-input /rust-input/sonar/rust rust
COPY --from=rust-input \
    /rust-input/sonar/tools/build_rust.py \
    tools/build_rust.py

RUN --mount=type=cache,id=sonar-cuda-cargo-registry,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,id=sonar-cuda-cargo-git,target=/root/.cargo/git,sharing=locked \
    --mount=type=cache,id=sonar-cuda-cargo-target,target=/workspace/rust/target,sharing=locked \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi; \
        export RUSTC_WRAPPER=sccache; \
        sccache --show-stats; \
    fi \
    && python3 tools/build_rust.py --release \
    && if [ "$USE_SCCACHE" = "1" ]; then \
        sccache --show-stats; \
    fi

#################### STAGE: rust-build ####################
# Stamp the exact Git-derived package version into the cached binary.
FROM rust-build-cache AS rust-build

RUN --mount=type=bind,source=.git,target=.git \
    SETUPTOOLS_SCM_PRETEND_METADATA="{dirty=false}" \
    python3 tools/build_rust.py --stamp sonar/sonar-rs

#################### STAGE: build-deps ####################
# Share build requirements between csrc-build and build.
FROM base AS build-deps

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL

COPY requirements/build/cuda.txt requirements/build/cuda.txt

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing build requirements with Rubin prerelease PyTorch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing build requirements without torch..." \
        && python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        && echo "Installing torch nightly..." \
        && grep -i "^torch=" torch_lib_versions.txt > /tmp/torch-only.txt \
        && test -s /tmp/torch-only.txt \
        && uv pip install --python /opt/venv/bin/python3 -r /tmp/torch-only.txt --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && rm -f /tmp/torch-only.txt; \
    else \
        echo "Installing build requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

#################### STAGE: csrc-build ####################
# A fixed wheel version keeps Git metadata out of the native build cache key.
FROM build-deps AS csrc-build

COPY pyproject.toml setup.py CMakeLists.txt ./
COPY tools/build_rust.py tools/build_deepgemm_C.py tools/
COPY cmake cmake/
COPY csrc csrc/
COPY sonar/envs.py sonar/envs.py
COPY sonar/__init__.py sonar/__init__.py

# max jobs used by Ninja to build extensions
ARG max_jobs=2
ENV MAX_JOBS=${max_jobs}
# number of threads used by nvcc
ARG nvcc_threads=8
ENV NVCC_THREADS=$nvcc_threads

# Flag to control whether to use pre-built Sonar wheels
ARG SONAR_USE_PRECOMPILED=""
ARG SONAR_MERGE_BASE_COMMIT=""
ARG SONAR_MAIN_CUDA_VERSION=""

ENV SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+csrc.build"

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi

# Build the Sonar wheel
# if USE_SCCACHE is set, use sccache to speed up compilation
# AWS credentials mounted at ~/.aws/credentials for sccache S3 auth (optional)
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi \
        && export CMAKE_BUILD_TYPE=Release \
        && export SONAR_USE_PRECOMPILED="${SONAR_USE_PRECOMPILED}" \
        && export SONAR_PRECOMPILED_WHEEL_COMMIT="${SONAR_MERGE_BASE_COMMIT}" \
        && export SONAR_MAIN_CUDA_VERSION="${SONAR_MAIN_CUDA_VERSION}" \
        && export SONAR_DOCKER_BUILD_CONTEXT=1 \
        && sccache --show-stats \
        && python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311 \
        && sccache --show-stats; \
    fi

ARG sonar_target_device="cuda"
ENV SONAR_TARGET_DEVICE=${sonar_target_device}
ENV CCACHE_DIR=/root/.cache/ccache
RUN --mount=type=cache,target=/root/.cache/ccache \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "$USE_SCCACHE" != "1" ]; then \
        # Clean any existing CMake artifacts
        rm -rf .deps && \
        mkdir -p .deps && \
        export SONAR_USE_PRECOMPILED="${SONAR_USE_PRECOMPILED}" && \
        export SONAR_PRECOMPILED_WHEEL_COMMIT="${SONAR_MERGE_BASE_COMMIT}" && \
        export SONAR_DOCKER_BUILD_CONTEXT=1 && \
        python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311; \
    fi

#################### STAGE: kernel-symbol-map-build, kernel-symbol-map ####################
# Keep the per-commit CI symbol map outside the image build path.
FROM csrc-build AS kernel-symbol-map-build
ARG SONAR_KERNEL_SYMBOL_MAP=""
ARG buildkite_commit=""
COPY tools/ci/kernel_symbol_map.py tools/ci/kernel_symbol_map.py
# The optional map generator can leave the export directory empty.
RUN mkdir -p /kernel-symbol-map \
    && if [ "${SONAR_KERNEL_SYMBOL_MAP}" = "1" ]; then \
        python3 tools/ci/kernel_symbol_map.py \
            --build-root build --source-root . --commit "${buildkite_commit}" \
            --out /kernel-symbol-map/kernel_symbol_map.json.gz; \
    else echo "Skipping kernel symbol map (SONAR_KERNEL_SYMBOL_MAP != 1)"; fi

FROM scratch AS kernel-symbol-map
COPY --from=kernel-symbol-map-build /kernel-symbol-map/ /

#################### STAGE: build ####################
# Packages the Sonar wheel from the source tree plus the prebuilt native and
# Rust artifacts. Source edits invalidate the steps after the source copy.
FROM build-deps AS build

# Copy pre-built csrc wheel directly
COPY --from=csrc-build /workspace/dist /precompiled-wheels
# Exclude .git (~362 MB) so it is not exported in the mode=max cache
# layer on every commit; the RUNs below bind-mount .git when needed.
COPY --exclude=.git . .

# setup.py packages these separately built Rust artifacts as-is.
RUN rm -f sonar/sonar-rs sonar/_rust_*.so
COPY --from=rust-build /workspace/sonar/sonar-rs sonar/sonar-rs
COPY --from=rust-build /workspace/sonar/_rust_*.so sonar/

ARG GIT_REPO_CHECK=0
RUN --mount=type=bind,source=.git,target=.git \
    if [ "$GIT_REPO_CHECK" != "0" ]; then bash tools/check_repo.sh ; fi

ARG sonar_target_device="cuda"
ARG SONAR_VERSION_OVERRIDE=""
ARG max_jobs=2
ARG nvcc_threads=8
ARG python_abi_tag=cp38
ARG USE_SCCACHE
ARG SCCACHE_ENDPOINT
ENV SONAR_TARGET_DEVICE=${sonar_target_device}
ENV SONAR_VERSION_OVERRIDE=${SONAR_VERSION_OVERRIDE}
ENV MAX_JOBS=${max_jobs}
ENV NVCC_THREADS=${nvcc_threads}
ENV CMAKE_BUILD_TYPE=Release
ENV SONAR_USE_PRECOMPILED_RUST=1

# Skip adding +precompiled suffix to version (preserves git-derived version)
ENV SONAR_SKIP_PRECOMPILED_VERSION_SUFFIX=1

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 tools/use_existing_torch.py --prefix; \
    fi

# Build the Sonar wheel
RUN --mount=type=cache,id=sonar-wheel-uv,target=/opt/uv/cache \
    --mount=type=cache,id=sonar-wheel-ccache-v2,target=/root/.cache/ccache,sharing=locked \
    --mount=type=cache,id=sonar-wheel-deps-v2,target=/workspace/.deps,sharing=locked \
    --mount=type=bind,source=.git,target=.git \
    if [ "${sonar_target_device}" = "cuda" ]; then \
        export SONAR_USE_PRECOMPILED=1; \
        export SONAR_PRECOMPILED_WHEEL_LOCATION=$(ls /precompiled-wheels/*.whl); \
    fi && \
    python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp311

# Record the wheel checksum so downstream stages can bust their layer cache
# when the wheel changes, without copying the wheel itself into the image.
RUN sha256sum dist/*.whl > dist/wheel.sha256

# Check the size of the CUDA 13 wheel uploaded to PyPI
COPY .buildkite/check-wheel-size.py check-wheel-size.py
# sync the default value with .buildkite/check-wheel-size.py
ARG SONAR_MAX_SIZE_MB=500
ENV SONAR_MAX_SIZE_MB=$SONAR_MAX_SIZE_MB
ARG RUN_WHEEL_CHECK=true
RUN if [ "$RUN_WHEEL_CHECK" = "true" ] && \
        [ "${CUDA_VERSION%%.*}" = "13" ]; then \
        python3 check-wheel-size.py dist; \
    else \
        echo "Skipping wheel size check."; \
    fi

RUN python3 .github/scripts/verify_cuda_wheel_artifacts.py \
    "$(find dist -maxdepth 1 -type f -name '*.whl' -print -quit)"

#################### WHEEL BUILD IMAGE ####################

COPY tools/ep_kernels/install_python_libraries.sh /tmp/install_python_libraries.sh
COPY tools/ep_kernels/patches /tmp/patches
ARG DEEPEP_COMMIT_HASH=a56d6156febcd9976e55adc85b5155bfac9f28f8
ARG NVSHMEM_VER
ARG NCCL_VERSION
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /tmp/ep_kernels_workspace/dist && \
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            > /tmp/nccl-override.txt && \
        export UV_OVERRIDE=/tmp/nccl-override.txt; \
    fi && \
    DEEPEP_ARCH_LIST='9.0a 10.0a' && \
    if [ "$(printf '%s\n' 12.9 "$CUDA_VERSION" | sort -V | head -n1)" = 12.9 ]; then \
        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.3a"; \
    fi && \
    if nvcc --list-gpu-code | grep -Fx 'sm_107a' >/dev/null; then \
        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.7a"; \
    fi && \
    export TORCH_CUDA_ARCH_LIST="$DEEPEP_ARCH_LIST" && \
    /tmp/install_python_libraries.sh \
        --workspace /tmp/ep_kernels_workspace \
        --mode wheel \
        ${DEEPEP_COMMIT_HASH:+--deepep-ref "$DEEPEP_COMMIT_HASH"} \
        ${NVSHMEM_VER:+--nvshmem-ver "$NVSHMEM_VER"} && \
    find /tmp/ep_kernels_workspace/nvshmem -name '*.a' -delete

# The checksum invalidates installs when the mounted wheels change.
RUN sha256sum /tmp/ep_kernels_workspace/dist/*.whl \
    > /tmp/ep_kernels_workspace/dist/wheels.sha256

#################### STAGE: dev ####################
# Development image: base plus all runtime and dev requirements. On the path
# to neither shipped image.
FROM base AS dev

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL

# Install libnuma-dev, required by fastsafetensors (fixes #20384)
RUN apt-get update && apt-get install -y --no-install-recommends libnuma-dev && rm -rf /var/lib/apt/lists/*

# Install the full runtime requirements (base carries PyTorch only).
COPY requirements/common.txt requirements/common.txt
COPY requirements/cuda.txt requirements/cuda.txt
COPY pyproject.toml pyproject.toml
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' requirements/cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt; \
    fi \
    && if [ "$(uname -m)" = "aarch64" ]; then \
        # Install these wheels on Ubuntu. They require a newer glibc on Arm.
        sed -i '/^PyNvVideoCodec\b/d; /^tilelang\b/d' requirements/cuda.txt; \
    fi \
    && if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] || [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        /opt/venv/bin/python3 tools/use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt; \
    else \
        uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

# Install development dependencies
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/dev.txt requirements/dev.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing dev requirements plus torch nightly..." \
        && python3 tools/use_existing_torch.py --prefix \
        && test -s torch_lib_versions.txt \
        && cat torch_lib_versions.txt >> requirements/test/cuda.in \
        && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && uv pip install --python /opt/venv/bin/python3 -r torch_lib_versions.txt --pre \
        -r requirements/dev.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing dev requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/dev.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match; \
    fi

#################### DEV IMAGE ####################
#################### SONAR INSTALLATION IMAGE ####################
# image with Sonar installed
FROM ${FINAL_BASE_IMAGE} AS sonar-base

ARG INSTALL_RUBIN_PRERELEASE
ARG TARGETPLATFORM
ARG max_jobs=2
ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG NCCL_VERSION
ARG CUBLAS_VERSION
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL
ARG GET_PIP_URL

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /sonar-workspace

# Install Python and system dependencies
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        software-properties-common \
        curl \
        sudo \
        ffmpeg \
        libturbojpeg \
        libwebp7 \
        libsm6 \
        libxext6 \
        libgl1 \
    && curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0xC8EC952E2A0E1FBDC5090F6A2C277A0A352154E5" \
        | gpg --dearmor -o /usr/share/keyrings/ubuntu-toolchain-r.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ubuntu-toolchain-r.gpg] https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") main" \
        > /etc/apt/sources.list.d/ubuntu-toolchain-r.list \
    && if [ ! -z ${DEADSNAKES_MIRROR_URL} ] ; then \
        if [ ! -z "${DEADSNAKES_GPGKEY_URL}" ] ; then \
            mkdir -p -m 0755 /etc/apt/keyrings ; \
            curl -L ${DEADSNAKES_GPGKEY_URL} | gpg --dearmor > /etc/apt/keyrings/deadsnakes.gpg ; \
            sudo chmod 644 /etc/apt/keyrings/deadsnakes.gpg ; \
            echo "deb [signed-by=/etc/apt/keyrings/deadsnakes.gpg] ${DEADSNAKES_MIRROR_URL} $(lsb_release -cs) main" > /etc/apt/sources.list.d/deadsnakes.list ; \
        fi ; \
    else \
        for i in 1 2 3; do \
            add-apt-repository -y ppa:deadsnakes/ppa && break || \
            { echo "Attempt $i failed, retrying in 5s..."; sleep 5; }; \
        done ; \
    fi \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
        libibverbs-dev \
        libelf-dev \
        libdw-dev \
        gcc-13 \
        g++-13 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 130 --slave /usr/bin/g++ g++ /usr/bin/g++-13 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 \
    && update-alternatives --set python3 /usr/bin/python${PYTHON_VERSION} \
    && ln -sf /usr/bin/python${PYTHON_VERSION}-config /usr/bin/python3-config \
    && rm -f /usr/lib/python${PYTHON_VERSION}/EXTERNALLY-MANAGED \
    && curl -sS ${GET_PIP_URL} | python${PYTHON_VERSION} \
    && python3 --version && python3 -m pip --version

# Install CUDA development tools for runtime JIT compilation
# (FlashInfer, DeepGEMM, EP kernels all require compilation at runtime)
RUN CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-') && \
    apt-get update -y && \
    apt-get install -y --no-install-recommends --allow-change-held-packages \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cudart-${CUDA_VERSION_DASH} \
        cuda-nvrtc-${CUDA_VERSION_DASH} \
        # FlashInfer's runtime JIT-compiled kernels (e.g. trtllm_fmha_kernel_launcher.cu)
        # #include <nvrtc.h>, which only the -dev package ships.
        cuda-nvrtc-dev-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH} \
        libcublas-${CUDA_VERSION_DASH} \
        # Required by fastsafetensors (fixes #20384)
        libnuma-dev \
        # numactl CLI for NUMA binding at runtime
        numactl && \
    rm -rf /var/lib/apt/lists/* && \
    # Drop six large CUDA static archives (~1.2 GB) that Sonar and FlashInfer
    # runtime JIT do not link (they link the shared CUDA libraries instead).
    # Exact filenames, NOT a *_static.a wildcard: nvcc links libcudart_static.a
    # by default and -rdc device linking needs libcudadevrt.a, so both stay.
    # CUDA packages vary by version, so some archives may be absent.
    rm -f /usr/local/cuda/lib64/libcublas_static.a \
          /usr/local/cuda/lib64/libcublasLt_static.a \
          /usr/local/cuda/lib64/libcurand_static.a \
          /usr/local/cuda/lib64/libnvrtc_static.a \
          /usr/local/cuda/lib64/libnvrtc-builtins_static.a \
          /usr/local/cuda/lib64/libnvptxcompiler_static.a

# Ensures nvcc/ptxas (installed above, needed at runtime for FlashInfer/
# DeepGEMM/EP kernel JIT compilation) are reachable on PATH. Harmless no-op
# if already set by FINAL_BASE_IMAGE.
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# Install the initialized-snapshot runtime on the architecture supported by
# `sonar snapshot`. CRIU and its CUDA plugin are built from the same pinned
# source. The `cuda-checkpoint`-compatible helper is built from NVIDIA Dynamo's
# Apache-2.0 source against the public CUDA Driver checkpoint APIs instead of
# redistributing NVIDIA's proprietary cuda-checkpoint binary. The helper uses
# checkpoint APIs (CUcheckpointGpuPair) that first appear in the CUDA 13
# headers, so CUDA 12.x images skip the snapshot runtime.
COPY tools/install_snapshot_runtime.sh /usr/local/bin/install_snapshot_runtime.sh
RUN if [ "${TARGETPLATFORM}" = "linux/amd64" ] \
        && [ "${CUDA_VERSION%%.*}" -ge 13 ]; then \
        MAX_JOBS="${max_jobs}" /usr/local/bin/install_snapshot_runtime.sh; \
    else \
        echo "Initialized snapshots are not installed for ${TARGETPLATFORM} with CUDA ${CUDA_VERSION}"; \
    fi

ENV CRIU_CUDA_PLUGIN_DIR=/usr/local/lib/criu

# Install uv for faster pip installs (--no-cache-dir avoids baking pip's wheel cache)
RUN python3 -m pip install --no-cache-dir uv

# Environment for uv
ENV UV_HTTP_TIMEOUT=500
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_COMPILE_BYTECODE=1
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" \
    && chgrp -R 0 /opt/uv \
    && chmod -R g+rwX,a+rX /opt/uv

# DeepEPv2 GIN requires NCCL >= 2.30.4 at both compile and runtime. torch pins
# an older version as a transitive dep; this override forces uv to use our
# pinned version whenever nvidia-nccl-cu* is resolved.
RUN CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    : > /etc/uv-overrides.txt && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            >> /etc/uv-overrides.txt; \
    fi && \
    if [ -n "$CUBLAS_VERSION" ] && [ "$CUDA_MAJOR" -ge 13 ]; then \
        echo "nvidia-cublas==${CUBLAS_VERSION}" \
            >> /etc/uv-overrides.txt; \
    fi
ENV UV_OVERRIDE=/etc/uv-overrides.txt

# Enable CUDA forward compatibility by setting '-e SONAR_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV SONAR_ENABLE_CUDA_COMPATIBILITY=0
# The final image's compat libraries, which can be newer than torch's CUDA.
ENV SONAR_CUDA_COMPATIBILITY_PATH=/usr/local/cuda/compat

# The three installs below go from largest and rarest to change to smallest
# and most often changed, so a routine dependency bump reruns only the last
# one and hosts do not pull PyTorch or the FlashInfer kernels again.
ARG PYTORCH_CUDA_INDEX_BASE_URL

# 1. PyTorch and its CUDA libraries. Reruns only when a PyTorch pin changes.
COPY --from=requirement-pins /pins/torch.txt /tmp/pins/torch.txt
COPY --from=requirement-pins /pins/rubin-prerelease.txt /tmp/sonar-requirements/rubin-prerelease.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/sonar-requirements/rubin-prerelease.txt; \
    else \
        # The CUDA-specific index goes in --extra-index-url, which uv ranks
        # above --index-url: see the same install in the base stage.
        uv pip install --system \
            -r /tmp/pins/torch.txt \
            --index-url https://pypi.org/simple \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            --index-strategy unsafe-first-match; \
    fi

# 2. FlashInfer with its precompiled kernels for all GPU architectures (the
# default). Keep the installed torch and CUDA bindings: resolving FlashInfer
# alone can replace the CUDA 13 torch wheel with a CUDA 12 build.
# `sonar download-kernels` wraps this command but Sonar is only installed in later
# stages, and running it there would rebuild this large layer for every wheel.
COPY --from=requirement-pins /pins/flashinfer.txt /tmp/pins/flashinfer.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=cache,target=/opt/pip/cache \
    uv pip freeze --system > /tmp/pins/installed.txt \
    && if ! grep -q '^torch==' /tmp/pins/installed.txt; then \
        echo "Expected an installed torch version before installing FlashInfer" >&2; \
        exit 1; \
    fi \
    && grep -E '^(torch|cuda-bindings)==' /tmp/pins/installed.txt > /tmp/pins/constraints.txt \
    && uv pip install --system -c /tmp/pins/constraints.txt \
        -r /tmp/pins/flashinfer.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        --index-strategy unsafe-first-match \
    && PIP_CACHE_DIR=/opt/pip/cache flashinfer download-kernels

# 3. Every other runtime requirement. The packages installed above already
# satisfy their pins, so this adds only the rest.
COPY requirements/common.txt /tmp/common.txt
COPY requirements/cuda.txt /tmp/requirements-cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' /tmp/requirements-cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' /tmp/requirements-cuda.txt; \
    fi && \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        sed -Ei '/^[[:space:]]*(torch|torchvision|torchaudio)[[:space:]]*==/Id' \
            /tmp/requirements-cuda.txt \
        && uv pip install --system -r /tmp/requirements-cuda.txt \
        && uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/sonar-requirements/rubin-prerelease.txt; \
    else \
        uv pip install --system \
            -r /tmp/requirements-cuda.txt \
            --index-url https://pypi.org/simple \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            --index-strategy unsafe-first-match; \
    fi && \
    rm -r /tmp/requirements-cuda.txt /tmp/common.txt /tmp/sonar-requirements /tmp/pins

# FlashInfer's PyPI wheel leaves out the sources of its experimental kernels.
# Sonar JIT-compiles one of them, the Cake NVFP4 MLA decode (`nvfp4` KV cache on
# MLA), which needs CUDA 13.4+. Copy its sources from the same release's sdist
# into the installed package, where FlashInfer looks for them. pip does not
# track these files, so rerun this after changing FlashInfer in a derived image.
RUN if [ "$(printf '%s\n' 13.4 "${CUDA_VERSION}" | sort -V | head -n1)" = "13.4" ]; then \
        src=flashinfer/experimental/cake_mla_nvfp4_paged_decode/csrc \
        && ver=$(python3 -c 'from importlib.metadata import version; print(version("flashinfer-python"))') \
        && site=$(python3 -c 'from importlib.metadata import distribution; print(distribution("flashinfer-python").locate_file(""))') \
        && curl -fsSL --retry 3 -o /tmp/flashinfer-sdist.tar.gz \
            "https://files.pythonhosted.org/packages/source/f/flashinfer-python/flashinfer_python-${ver}.tar.gz" \
        && rm -rf "${site:?}/${src}" \
        && tar -xzf /tmp/flashinfer-sdist.tar.gz --no-same-owner -C "${site}" --strip-components=1 \
            "flashinfer_python-${ver}/${src}" \
        && rm /tmp/flashinfer-sdist.tar.gz; \
    fi

# Install gdrcopy
# TODO (huydhn): There is no prebuilt gdrcopy package on 12.9 at the moment
ARG GDRCOPY_CUDA_VERSION=12.8
ARG GDRCOPY_OS_VERSION=Ubuntu22_04
ARG TARGETPLATFORM
COPY tools/install_gdrcopy.sh /tmp/install_gdrcopy.sh
RUN set -eux; \
    case "${TARGETPLATFORM}" in \
      linux/arm64) UUARCH="aarch64" ;; \
      linux/amd64) UUARCH="x64" ;; \
      *) echo "Unsupported TARGETPLATFORM: ${TARGETPLATFORM}" >&2; exit 1 ;; \
    esac; \
    /tmp/install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "${GDRCOPY_CUDA_VERSION}" "${UUARCH}" && \
    rm /tmp/install_gdrcopy.sh

# Install sonar-openai dependencies (saves rebuild time)
# These are stable packages that don't depend on Sonar itself
# From versions.json: .bitsandbytes.x86_64, .bitsandbytes.arm64
# From versions.json: .openai_server_extras.timm, .openai_server_extras.runai_model_streamer,
# .openai_server_extras.gguf (NVFP4 GGUF checkpoints, e.g. RecursiveSI/flint-nvfp4-gguf)
ARG BITSANDBYTES_VERSION_X86=0.46.1
ARG BITSANDBYTES_VERSION_ARM64=0.42.0
ARG TIMM_VERSION=">=1.0.17"
ARG RUNAI_MODEL_STREAMER_VERSION=">=0.17.1"
ARG GGUF_VERSION=">=0.19.0"
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "$TARGETPLATFORM" = "linux/arm64" ]; then \
        BITSANDBYTES_VERSION="${BITSANDBYTES_VERSION_ARM64}"; \
    else \
        BITSANDBYTES_VERSION="${BITSANDBYTES_VERSION_X86}"; \
    fi; \
    uv pip install --system accelerate 'modelscope<1.38' \
        "bitsandbytes>=${BITSANDBYTES_VERSION}" "timm${TIMM_VERSION}" "runai-model-streamer[s3,gcs,azure]${RUNAI_MODEL_STREAMER_VERSION}" \
        "gguf${GGUF_VERSION}"

# Search /usr/local/nvidia/lib64 before the image's CUDA path so container
# providers can mount host drivers there (https://github.com/vllm-project/vllm/issues/18859).
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}

# ============================================================
# SONAR INSTALLATION (depends on build stage)
# ============================================================

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install EP kernels wheels (DeepEP) built in `extensions-build` before the
# per-commit Sonar wheel so wheel rebuilds do not rerun DeepEP. Copy only the
# checksum to bust the layer cache and bind-mount the wheels to keep them out
# of the image.
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=extensions-build,src=/tmp/ep_kernels_workspace/dist,target=/tmp/ep-kernels-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh 0 "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/ep-kernels-dist/*.whl

# Install the Sonar wheel, with the same checksum-plus-bind-mount pattern.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
COPY --from=build /workspace/dist/wheel.sha256 /tmp/sonar-wheel.sha256
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/tmp/sonar-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh "${PYTORCH_NIGHTLY}" "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/sonar-dist/*.whl

# Expose the Rust frontend bundled in the wheel on the container's PATH.
RUN ln -s "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/sonar/sonar-rs" /usr/local/bin/sonar-rs \
    && sonar-rs --version

RUN --mount=type=cache,target=/opt/uv/cache \
. /etc/environment && \
uv pip list

# Copy examples and benchmarks at the end to minimize cache invalidation
COPY examples examples
COPY benchmarks benchmarks
COPY ./sonar/collect_env.py .
#################### SONAR INSTALLATION IMAGE ####################
#################### TEST IMAGE ####################
# image to run unit testing suite
# note that this uses Sonar installed by `pip`
FROM sonar-base AS test

ADD . /sonar-workspace/

ARG PYTHON_VERSION

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL

RUN apt-get update -y \
    && apt-get install -y git \
    && rm -rf /var/lib/apt/lists/*

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install hybrid test wheels offline. The test lock supplies their dependencies.
RUN --mount=type=bind,from=hybrid-test-wheels,source=/wheels,target=/tmp/hybrid-test-wheels \
    --mount=type=cache,target=/opt/uv/cache \
    if ls /tmp/hybrid-test-wheels/*.whl >/dev/null 2>&1; then \
        uv pip install --system --no-deps --offline /tmp/hybrid-test-wheels/*.whl \
        && cp /tmp/hybrid-test-wheels/commits.txt /opt/hybrid-test-deps-commits.txt; \
    fi

# Install development dependencies (for testing)
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/dev.txt requirements/dev.txt
# Use the extracted uv settings when installing test dependencies.
COPY --from=requirement-pins /pins/uv-pyproject.toml pyproject.toml
COPY tools/use_existing_torch.py tools/use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
    if [ "$CUDA_MAJOR" -ge 12 ]; then \
        if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
            echo "Installing dev requirements plus torch nightly..." \
            && python3 tools/use_existing_torch.py --prefix \
            && test -s torch_lib_versions.txt \
            && cat torch_lib_versions.txt >> requirements/test/cuda.in \
            && uv pip compile --generate-hashes requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            && uv pip install --system -r torch_lib_versions.txt --pre \
            -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        else \
            echo "Installing dev requirements..." \
            && uv pip install --system -r requirements/dev.txt \
            --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            --extra-index-url https://pypi.org/simple \
            --index-strategy unsafe-first-match; \
        fi \
    fi

# Install missing KV connectors from the lock on stable x86 CUDA 13.
COPY requirements/test/kv_connectors_cuda.txt requirements/test/kv_connectors_cuda.txt
COPY tools/kv_connector_lock.py tools/kv_connector_lock.py
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        uv pip freeze --system | sort > /tmp/kv-before.txt \
        && python3 tools/kv_connector_lock.py plan \
            requirements/test/kv_connectors_cuda.txt /tmp/kv-new.txt \
        # The NCCL UV_OVERRIDE would enter --require-hashes as an unhashed requirement.
        && env -u UV_OVERRIDE uv pip install --system --require-hashes --no-deps \
            -r /tmp/kv-new.txt \
        && uv pip freeze --system | sort > /tmp/kv-after.txt \
        && if comm -23 /tmp/kv-before.txt /tmp/kv-after.txt | grep .; then \
            echo "kv_connectors_cuda.txt changed the packages above; recompile it" >&2; \
            exit 1; \
        fi \
        && rm -f /tmp/kv-before.txt /tmp/kv-after.txt /tmp/kv-new.txt; \
    fi

# AWS EFA userspace (libfabric, aws-ofi-nccl) for the multi-node P/D and NCCL
# suites that run on EFA hosts. NIXL's LIBFABRIC plugin, installed just above,
# loads libfabric at runtime and silently falls back to another backend
# without it. Same gate as the KV connector layer, which install_efa.sh relies
# on to find the NIXL plugin. NCCL_NET_PLUGIN is deliberately left unset so
# single-node GPU jobs keep NCCL's built-in transports.
ARG EFA_INSTALLER_VERSION
ARG EFA_INSTALLER_SHA256
RUN --mount=type=bind,source=tools/install_efa.sh,target=/tmp/install_efa.sh,ro \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        /tmp/install_efa.sh "${EFA_INSTALLER_VERSION}" "${EFA_INSTALLER_SHA256}"; \
    fi

# Resolve runtime dependencies here so installing the wheel cannot change them.
COPY requirements/cuda.txt requirements/cuda.txt
RUN --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    # The same CUDA 12 substitutions setup.py makes in the wheel's requirements.
    if [ "${CUDA_VERSION%%.*}" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' requirements/cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt; \
    fi \
    && if [ "${PYTORCH_NIGHTLY}" = "1" ]; then python3 tools/use_existing_torch.py --prefix; fi \
    && /tmp/uv_install_cuda.sh "${PYTORCH_NIGHTLY}" "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" -r requirements/cuda.txt

# torchao and conch for the Quantization steps, which put /opt/quantization-deps on
# PYTHONPATH. Kept out of site-packages so other jobs never see them (see
# requirements/test/quantization_deps.in): importing torchao initializes CUDA, which
# breaks tests that fork, and an installed conch changes Sonar's kernel choice.
COPY requirements/test/quantization_deps_cuda.txt requirements/test/quantization_deps_cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        # The NCCL UV_OVERRIDE would enter --require-hashes as an unhashed requirement.
        env -u UV_OVERRIDE uv pip install --python python3 --require-hashes --no-deps \
            --target /opt/quantization-deps -r requirements/test/quantization_deps_cuda.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu132; \
    fi \
    && if ! python3 -c "import importlib.util, sys; sys.exit(any(importlib.util.find_spec(m) for m in ('torchao', 'conch')))"; then \
        echo "torchao or conch is importable from the default path; keep them in /opt/quantization-deps only" >&2; \
        exit 1; \
    fi

# Install the test helpers at their final source paths.
COPY tests/sonar_test_utils tests/sonar_test_utils
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system -e tests/sonar_test_utils

# Install DeepEP last so wheel changes leave other test dependencies cached.
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=extensions-build,src=/tmp/ep_kernels_workspace/dist,target=/tmp/ep-kernels-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh 0 "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/ep-kernels-dist/*.whl

#################### STAGE: test-wheel ####################
# Split the installed wheel into native, Rust and Python files.
FROM test-deps AS test-wheel

COPY tools/ci/split_sonar_install.py /tmp/split_sonar_install.py
COPY --from=build /workspace/dist/wheel.sha256 /tmp/sonar-wheel.sha256
# Only Sonar files reach the final stage. Reject changes to other packages.
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/tmp/sonar-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    uv pip freeze --system > /tmp/deps-before.txt \
    && /tmp/uv_install_cuda.sh "${PYTORCH_NIGHTLY}" "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/sonar-dist/*.whl \
    && uv pip freeze --system > /tmp/deps-after.txt \
    && if ! grep -v '^sonar[ =]' /tmp/deps-after.txt | diff /tmp/deps-before.txt -; then \
        echo "Installing the Sonar wheel changed the test dependencies above;" \
             "add them to requirements/test/cuda.in and recompile the lock" >&2; \
        exit 1; \
    fi \
    && if [ "${CUDA_VERSION%%.*}" = "13" ] && [ "${PYTORCH_NIGHTLY}" != "1" ] \
        && [ "$TARGETPLATFORM" != "linux/arm64" ]; then \
        python3 tools/kv_connector_lock.py verify requirements/test/kv_connectors_cuda.txt; \
    fi \
    && python3 /tmp/split_sonar_install.py /split

#################### STAGE: test-src ####################
# Prepare the source tree independently of test dependencies.
FROM toolchain AS test-src
COPY --exclude=.git --exclude=.ci-merge-base . /src
# Keep the editable install source off the import path.
RUN cd /src && mkdir src && mv sonar src/sonar
# A shallow checkout may lack origin/main or a common ancestor (exit 1).
RUN --mount=type=bind,source=.git,target=/git \
    git -c safe.directory='*' --git-dir=/git show-ref --verify --quiet refs/remotes/origin/main \
    && git -c safe.directory='*' --git-dir=/git merge-base HEAD origin/main > /src/.ci-merge-base \
    || { test "$?" = 1 && rm -f /src/.ci-merge-base; }

#################### STAGE: test ####################
# Link each tree separately so Python edits can reuse the native layer.
FROM test-deps AS test

COPY --link --from=test-wheel /split/native/ /
COPY --link --from=test-wheel /split/rust/ /
COPY --link --from=test-wheel /split/python/ /
COPY --link --from=test-src /src/ /sonar-workspace/

# enable fast downloads from hf (for testing)
ENV HF_XET_HIGH_PERFORMANCE 1

# increase timeout for hf downloads (for testing)
ENV HF_HUB_DOWNLOAD_TIMEOUT 60

# Catch GPU<->CPU syncs in execute_model/sample_tokens
ENV SONAR_GPU_SYNC_CHECK=error

# =============================================================================
# PHASE 5 of 5: RELEASE IMAGE
# From here to the end of the file: the image users run
# (`--target sonar-openai`).
# =============================================================================

#################### STAGE: sonar-base ####################
FROM sonar-runtime-base AS sonar-base

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install DeepEP first so a new Sonar wheel can reuse this layer.
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=extensions-build,src=/tmp/ep_kernels_workspace/dist,target=/tmp/ep-kernels-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh 0 "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/ep-kernels-dist/*.whl

# Copy the checksum for cache invalidation and mount the wheel for installation.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
COPY --from=build /workspace/dist/wheel.sha256 /tmp/sonar-wheel.sha256
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/tmp/sonar-dist \
    --mount=type=bind,source=tools/uv_install_cuda.sh,target=/tmp/uv_install_cuda.sh \
    --mount=type=cache,target=/opt/uv/cache \
    /tmp/uv_install_cuda.sh "${PYTORCH_NIGHTLY}" "${CUDA_VERSION}" "${PYTORCH_CUDA_INDEX_BASE_URL}" /tmp/sonar-dist/*.whl

# Expose the Rust frontend bundled in the wheel on the container's PATH.
RUN ln -s "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/sonar/sonar-rs" /usr/local/bin/sonar-rs \
    && sonar-rs --version

RUN --mount=type=cache,target=/opt/uv/cache uv pip list --system

# Copy examples and benchmarks at the end to minimize cache invalidation
COPY examples examples
COPY benchmarks benchmarks
COPY ./sonar/collect_env.py .

#################### STAGE: sonar-openai-base ####################
# base openai image with additional requirements, for any subsequent openai-style images
FROM sonar-base AS sonar-openai-base
ARG INSTALL_KV_CONNECTORS
ARG EFA_INSTALLER_VERSION
ARG EFA_INSTALLER_SHA256

# install kv_connectors if requested
ARG torch_cuda_arch_list='7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0+PTX'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}
COPY tools/install_kv_connectors.sh /tmp/install_kv_connectors.sh
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/kv_connectors.txt,target=/tmp/sonar-requirements/kv_connectors.txt,ro \
    --mount=type=bind,source=requirements/kv_connectors_cu12.txt,target=/tmp/sonar-requirements/kv_connectors_cu12.txt,ro \
    --mount=type=bind,source=requirements/test/kv_connectors_cuda.overrides,target=/tmp/sonar-requirements/kv_connectors.overrides,ro \
    --mount=type=bind,source=tools/install_kv_connectors.sh,target=/tmp/install_kv_connectors.sh,ro \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        /tmp/install_kv_connectors.sh /tmp/sonar-requirements; \
    fi

# Install the AWS EFA userspace with the KV connectors: NIXL's LIBFABRIC plugin
# and Mooncake's EFA transport load libfabric at runtime.
RUN --mount=type=bind,source=tools/install_efa.sh,target=/tmp/install_efa.sh,ro \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then /tmp/install_efa.sh "${EFA_INSTALLER_VERSION}" "${EFA_INSTALLER_SHA256}"; fi
# Mooncake registers GPU memory for RDMA via nvidia-peermem by default. Hosts
# without that module loaded (e.g. GB200) must pass WITH_NVIDIA_PEERMEM=0 at run
# time; see docs/features/mooncake_connector_usage.md. Deliberately not an ENV
# here so the image does not override mooncake's own default.

# Install Rubin prerelease dependencies when explicitly requested. Keep this the
# last install that resolves dependencies: it restores the torch nightly and the
# Triton it requires after the Sonar and KV connector installs above. Only the
# nixl-cu12 cleanup below may follow it.
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,from=requirement-pins,source=/pins/rubin-prerelease.txt,target=/tmp/sonar-requirements/rubin-prerelease.txt,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease requirements..." \
        && uv pip install --system \
            --prerelease=allow --index-strategy unsafe-first-match \
            -r /tmp/sonar-requirements/rubin-prerelease.txt; \
    fi

# The nixl meta-package depends on both nixl-cu12 and nixl-cu13 and imports the
# one matching torch's CUDA major, so on CUDA 13 nixl-cu12 is unused. Drop it,
# as the CI image does (kv_connectors_cuda.txt omits nixl-cu12). This runs after
# every install that resolves nixl's dependencies: both the KV connector and the
# Rubin prerelease requirements pin nixl, and either would reinstall nixl-cu12.
# Both wheels install the same example scripts and asio.pc, which the uninstall
# removes, so reinstall nixl-cu13 to restore them.
RUN --mount=type=cache,target=/opt/uv/cache \
    set -eu; \
    NIXL_CU12_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu12'))" 2>/dev/null || true); \
    NIXL_CU13_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu13'))" 2>/dev/null || true); \
    if [ "${CUDA_VERSION%%.*}" = "13" ] && [ -n "${NIXL_CU12_VERSION}" ] && [ -n "${NIXL_CU13_VERSION}" ]; then \
        uv pip uninstall --system nixl-cu12; \
        uv pip install --system --no-deps --reinstall "nixl-cu13==${NIXL_CU13_VERSION}"; \
    fi

# Declared below the KV/EFA/Rubin RUNs so rebuilding the same commit with a
# new build URL or tag does not invalidate them.
ARG SONAR_BUILD_COMMIT
ARG SONAR_BUILD_PIPELINE
ARG SONAR_BUILD_URL
ARG SONAR_IMAGE_TAG
ENV SONAR_USAGE_SOURCE production-docker-image

#################### STAGE: sonar-sagemaker ####################
FROM sonar-openai-base AS sonar-sagemaker

COPY examples/sagemaker-entrypoint.sh .
RUN chmod +x sagemaker-entrypoint.sh
ENTRYPOINT ["./sagemaker-entrypoint.sh"]

#################### STAGE: sonar-openai ####################
FROM sonar-openai-base AS sonar-openai

ENTRYPOINT ["sonar", "run"]
#################### OPENAI API SERVER ####################

#################### MAIN WHEEL EXPORT ####################
# Stage to export only the main sonar wheel for distribution.
# Usage:
#   DOCKER_BUILDKIT=1 docker build --target main-wheel-export --output ./dist -f docker/Dockerfile .
FROM scratch AS main-wheel-export
ARG COMMON_WORKDIR=/workspace
COPY --from=build ${COMMON_WORKDIR}/dist/*.whl /
#################### MAIN WHEEL EXPORT ####################
