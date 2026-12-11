include(FetchContent)

# If DEEPGEMM_SRC_DIR is set, DeepGEMM is built from that directory
# instead of downloading.
# It can be set as an environment variable or passed as a cmake argument.
# The environment variable takes precedence.
if (DEFINED ENV{DEEPGEMM_SRC_DIR})
  set(DEEPGEMM_SRC_DIR $ENV{DEEPGEMM_SRC_DIR})
endif()

# Local tree: set deepgemm_SOURCE_DIR directly (no FetchContent download).
# Upstream git: use FetchContent_Populate with explicit options (CMP0169 NEW
# disallows one-argument Populate(dep) after Declare; MakeAvailable would run
# DeepGEMM's top-level CMakeLists.txt, which Sonar must not load).
if(DEEPGEMM_SRC_DIR)
  # cmake_path(ABSOLUTE_PATH <var> ...) reads the path from <var>; NORMALIZE is a
  # flag (no trailing path argument). Resolve relative paths against Sonar root.
  set(_deepgemm_user_src "${DEEPGEMM_SRC_DIR}")
  cmake_path(ABSOLUTE_PATH _deepgemm_user_src
    BASE_DIRECTORY "${CMAKE_SOURCE_DIR}"
    NORMALIZE)
  set(DEEPGEMM_SRC_DIR "${_deepgemm_user_src}")
  if(NOT IS_DIRECTORY "${DEEPGEMM_SRC_DIR}")
    message(FATAL_ERROR
      "DEEPGEMM_SRC_DIR is not an existing directory: '${DEEPGEMM_SRC_DIR}'")
  endif()
  set(deepgemm_SOURCE_DIR "${DEEPGEMM_SRC_DIR}")
  message(STATUS "DeepGEMM using local DEEPGEMM_SRC_DIR: ${deepgemm_SOURCE_DIR}")
else()
  set(_DEEPGEMM_UPSTREAM_REPO "https://github.com/vllm-project/DeepGEMM.git")
  # Pinned to the fork's dev branch: upstream's 26/09/30 release (2.8.1)
  # plus the SM120 port, the SM90 paged-MQA kv_block=32/next_n=4 port,
  # configurable SwiGLU alpha/beta, SiTU for FP8/FP4 Mega MoE, and NVFP4
  # Mega MoE, plus swiglustep for BF16/FP8/NVFP4 Mega MoE and F8_128x4
  # SFs for the FP8 einsum output (vllm-project/DeepGEMM#40), plus
  # fp4_fp4_mega_moe and fused post-expert RMSNorm for Muse Spark Open
  # (sonar-project/DeepGEMM#39), and the MX MegaMoE alignment fix
  # (sonar-project/DeepGEMM#43), plus the restored FP32 MQA logits and their
  # `logits_dtype` switch (sonar-project/DeepGEMM#46) and the mega_mhc
  # CUDA-graph replay barrier fix (sonar-project/DeepGEMM#48), plus the SM90
  # FP8 x FP4 Mega MoE kernel (sonar-project/DeepGEMM#44) and the MegaMoE
  # combine-readiness fix under CUDA graph replay (sonar-project/DeepGEMM#59),
  # plus the SM90 paged-MQA metadata kernel compiled once for every batch size
  # (sonar-project/DeepGEMM#63), the SM90 mHC prenorm GEMM WGMMA register
  # reuse fix (sonar-project/DeepGEMM#64), and the SM90 FP8 Mega MoE kernel
  # with 128x128 block scales (sonar-project/DeepGEMM#57), plus the SM90 Mega
  # MoE task-group L1 warmup deadlock fix (sonar-project/DeepGEMM#66),
  # upstream's 26/11/26 release (2.9.4, sonar-project/DeepGEMM#71), the SM90
  # `__fmul2_rn` and SM120 epilogue `apply_values` build fixes
  # (sonar-project/DeepGEMM#72, #73), the fork code moved into
  # `deep_gemm/mega_moe/` (sonar-project/DeepGEMM#78), SM100 Mega MoE relu2,
  # per-expert post-expert RMSNorm and BF16 shared experts
  # (sonar-project/DeepGEMM#79), 2 KiB dispatch pulls for SM90 FP8 Mega MoE
  # (sonar-project/DeepGEMM#70), the device-only `fast_exp_ftz` fix for
  # the nvcc AOT host pass (sonar-project/DeepGEMM#82), TRT-LLM MXFP4
  # ReLU² weights for the SM100 FP8/FP4 Mega MoE extension
  # (sonar-project/DeepGEMM#84), the SM100 Mega MoE BLOCK_M hint
  # `num_tokens_for_block_m` (sonar-project/DeepGEMM#83), and FP8 shared
  # experts with TRT-LLM routed weights (sonar-project/DeepGEMM#85).
  # Targets the PyTorch 2.11 stable ABI (requires PyTorch 2.14+ headers at build time) and CPython 3.10 limited API.
  set(_DEEPGEMM_UPSTREAM_TAG "462baad06ad20b42a4b59d2f79959e5b11a08aa3")

  set(_deepgemm_fc_root "${FETCHCONTENT_BASE_DIR}")
  if(NOT _deepgemm_fc_root)
    set(_deepgemm_fc_root "${CMAKE_BINARY_DIR}/_deps")
  endif()
  string(SHA256 _deepgemm_cache_key "${_DEEPGEMM_UPSTREAM_TAG}:${_deepgemm_patch_hash}")
  string(SUBSTRING "${_deepgemm_cache_key}" 0 12 _deepgemm_cache_key)
  set(_deepgemm_src "${_deepgemm_fc_root}/deepgemm-${_deepgemm_cache_key}-src")
  set(_deepgemm_bin "${_deepgemm_fc_root}/deepgemm-${_deepgemm_cache_key}-build")
  set(_deepgemm_sub "${_deepgemm_fc_root}/deepgemm-${_deepgemm_cache_key}-subbuild")

  if(EXISTS "${_deepgemm_src}/deep_gemm/_C.py")
    set(deepgemm_SOURCE_DIR "${_deepgemm_src}")
    set(deepgemm_BINARY_DIR "${_deepgemm_bin}")
  else()
    FetchContent_Populate(
      deepgemm
      SUBBUILD_DIR "${_deepgemm_sub}"
      SOURCE_DIR "${_deepgemm_src}"
      BINARY_DIR "${_deepgemm_bin}"
      GIT_REPOSITORY "${_DEEPGEMM_UPSTREAM_REPO}"
      GIT_TAG "${_DEEPGEMM_UPSTREAM_TAG}"
      GIT_SUBMODULES "third-party/cutlass" "third-party/deep_jit"
      GIT_PROGRESS TRUE
    )
  endif()
  # Patch only the fetched tree; an explicit local source stays caller-owned.
  find_package(Git REQUIRED QUIET)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_deepgemm_patch}"
    WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
    RESULT_VARIABLE _deepgemm_patch_applied
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT _deepgemm_patch_applied EQUAL 0)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply "${_deepgemm_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      COMMAND_ERROR_IS_FATAL ANY)
  endif()
  message(STATUS "DeepGEMM is available at ${deepgemm_SOURCE_DIR}")
endif()

# DeepGEMM requires CUDA 12.3+ for SM90, 12.9+ for SM100 (official upstream),
# and 12.8+ for SM120 / SM12x. CUDA 13+ can use the family-specific SM12x
# arch; CUDA 12.x builds the arch-specific SM120/SM121 variants.
cuda_archs_for_compiler(DEEPGEMM_ARCHS "${CUDA_ARCHS}"
  12.3: 9.0a
  12.8: 10.0a 12.0a 12.1a
  12.9: 10.0f # overrides 10.0a
  13.0: 12.0f # overrides 12.0a 12.1a
  13.4: 10.7f
)

if(DEEPGEMM_ARCHS)
  message(STATUS "DeepGEMM CUDA architectures: ${DEEPGEMM_ARCHS}")

  #
  # DeepGEMM integration notes
  # --------------------------
  # We vendor DeepGEMM into sonar/third_party/deep_gemm/ and bundle:
  #   - deep_gemm/_C.py (Python shim over torch.ops.deep_gemm)
  #   - deep_gemm/_C_extension.abi3.so (single limited-API extension)
  # The build is delegated to tools/build_deepgemm_C.py (setup.py build_ext).
  #
  # One CPython limited-API binary covers every supported Python minor.
  # This supersedes the per-interpreter pybind11 builds while retaining
  # Python 3.11-3.14 support and the SM120/NVFP4/Kimi kernel extensions.
  # DeepGEMM still needs the vendored CUDA headers for runtime JIT.
  #

  message(STATUS "DeepGEMM extension will be built with: ${Python_EXECUTABLE}")

  # add_custom_command does no implicit header scanning; glob explicitly so
  # header-only edits in DeepGEMM/cutlass/deep_jit re-trigger the rebuild.
  file(GLOB_RECURSE _dg_headers
    "${deepgemm_SOURCE_DIR}/csrc/*.h"
    "${deepgemm_SOURCE_DIR}/csrc/*.hpp"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.h"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.hpp"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.cuh"
    "${deepgemm_SOURCE_DIR}/third-party/deep_jit/include/*.h"
    "${deepgemm_SOURCE_DIR}/third-party/deep_jit/include/*.hpp")

  set(_dg_dir "${CMAKE_CURRENT_BINARY_DIR}/deepgemm_C")
  set(_dg_marker "${_dg_dir}/.built")
  add_custom_command(
    OUTPUT "${_dg_marker}"
    COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/tools/build_deepgemm_C.py"
            "${deepgemm_SOURCE_DIR}" "${_dg_dir}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_dg_marker}"
    DEPENDS "${CMAKE_SOURCE_DIR}/tools/build_deepgemm_C.py"
            "${deepgemm_SOURCE_DIR}/csrc/python_api.cpp"
            "${deepgemm_SOURCE_DIR}/deep_gemm/_C.py"
            "${deepgemm_SOURCE_DIR}/setup.py"
            ${_dg_headers}
    COMMENT "Building DeepGEMM _C_extension (abi3)"
    VERBATIM)
  add_custom_target(_deep_gemm_C ALL DEPENDS "${_dg_marker}")

  # A reused install/staging directory may still contain the old pybind
  # extension. Python would import it before the new _C.py facade.
  install(CODE [[
    file(GLOB _dg_legacy_extensions LIST_DIRECTORIES FALSE
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/sonar/third_party/deep_gemm/_C.cpython-*.so"
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/sonar/third_party/deep_gemm/_C.abi3.so")
    if(_dg_legacy_extensions)
      file(REMOVE ${_dg_legacy_extensions})
    endif()
  ]] COMPONENT _deep_gemm_C)

  install(DIRECTORY "${_dg_dir}/"
    DESTINATION sonar/third_party/deep_gemm
    COMPONENT _deep_gemm_C
    FILES_MATCHING
      PATTERN "_C.py"
      PATTERN "_C_extension*.so")

  #
  # Vendor DeepGEMM Python package files
  #
  install(FILES
    "${deepgemm_SOURCE_DIR}/deep_gemm/__init__.py"
    "${deepgemm_SOURCE_DIR}/deep_gemm/locality_domain.py"
    DESTINATION sonar/third_party/deep_gemm
    COMPONENT _deep_gemm_C)

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/utils/"
    DESTINATION sonar/third_party/deep_gemm/utils
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/testing/"
    DESTINATION sonar/third_party/deep_gemm/testing
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/legacy/"
    DESTINATION sonar/third_party/deep_gemm/legacy
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/mega/"
    DESTINATION sonar/third_party/deep_gemm/mega
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/mega_moe/"
    DESTINATION sonar/third_party/deep_gemm/mega_moe
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  # Generate envs.py (normally generated by DeepGEMM's setup.py build step)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/deep_gemm_envs.py"
    "# Pre-installed environment variables\npersistent_envs = dict()\n")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/deep_gemm_envs.py"
    DESTINATION sonar/third_party/deep_gemm
    RENAME envs.py
    COMPONENT _deep_gemm_C)

  #
  # Install include files needed for JIT compilation at runtime.
  # The JIT compiler finds these relative to the package directory.
  #

  # DeepGEMM's own CUDA headers
  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/include/"
    DESTINATION sonar/third_party/deep_gemm/include
    COMPONENT _deep_gemm_C)

  # CUTLASS and CuTe headers (vendored for JIT, separate from Sonar's CUTLASS)
  install(DIRECTORY "${deepgemm_SOURCE_DIR}/third-party/cutlass/include/"
    DESTINATION sonar/third_party/deep_gemm/include
    COMPONENT _deep_gemm_C)

else()
  message(STATUS "DeepGEMM will not compile: "
    "unsupported CUDA architecture ${CUDA_ARCHS}")
  # Create empty target so setup.py doesn't fail on unsupported systems
  add_custom_target(_deep_gemm_C)
endif()
