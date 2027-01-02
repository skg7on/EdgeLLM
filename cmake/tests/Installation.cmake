# Copyright 2026 EdgeLLM contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Keep each relocated install separate across build directories and test cases.
# The named form registers the exact CTest name; the legacy wrapper appends
# `.installed` for the predecessor packages.
function(edgellm_add_named_install_test name script labels)
  if(DEFINED ENV{TMPDIR})
    set(tmp "$ENV{TMPDIR}")
  else()
    set(tmp "/tmp")
  endif()
  string(SHA256 build_hash "${CMAKE_BINARY_DIR}")
  string(SUBSTRING "${build_hash}" 0 8 build_tag)
  set(root "${tmp}/edgellm-${name}-${CMAKE_BUILD_TYPE}-${build_tag}")

  add_test(NAME ${name}
    COMMAND "${CMAKE_COMMAND}"
      "-DEDGELLM_BUILD_DIR=${CMAKE_BINARY_DIR}"
      "-DEDGELLM_CMAKE=${CMAKE_COMMAND}"
      "-DEDGELLM_PREFIX_DIR=${root}/prefix"
      "-DEDGELLM_WORK_DIR=${root}/work"
      "-DEDGELLM_CONFIG=$<CONFIG>"
      ${ARGN}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/${script}")
  set_tests_properties(${name} PROPERTIES
    LABELS "${labels}" TIMEOUT 300)
endfunction()

function(edgellm_add_install_test package script labels)
  edgellm_add_named_install_test(${package}.installed "${script}" "${labels}"
    ${ARGN})
endfunction()

set(_edgellm_bundle_args
  "-DEDGELLM_BUNDLE_MLX=${EDGELLM_BUNDLE_MLX}"
  "-DEDGELLM_MLX_LIBRARY_SHA256=${EDGELLM_MLX_LIBRARY_SHA256}"
  "-DEDGELLM_MLX_METALLIB_SHA256=${EDGELLM_MLX_METALLIB_SHA256}")

edgellm_add_install_test(T-M0-01 installed_smoke.cmake integration
  "-DEDGELLM_MLX_ENABLED=${EDGELLM_MLX}" ${_edgellm_bundle_args})
edgellm_add_install_test(T-M2-06 install_consumer.cmake integration
  "-DEDGELLM_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
  "-DEDGELLM_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
  "-DEDGELLM_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
  "-DEDGELLM_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
  "-DEDGELLM_EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}")
edgellm_add_install_test(T-M1-06 installed_generate.cmake integration
  "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
  "-DEDGELLM_MLX_ENABLED=${EDGELLM_MLX}")
edgellm_add_named_install_test(T-M2-06.tiny_cli engine_cli.cmake integration
  "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
  "-DEDGELLM_MLX_ENABLED=${EDGELLM_MLX}")
edgellm_add_named_install_test(T-M2-06.probe probe.cmake integration
  "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
  "-DEDGELLM_MLX_ENABLED=${EDGELLM_MLX}")
if(EDGELLM_MLX)
  edgellm_add_install_test(T-M0-02 mlx_installed.cmake "integration;mlx"
    ${_edgellm_bundle_args})
  edgellm_add_named_install_test(T-M2-06.qwen25 installed_engine_qwen.cmake
    "integration;mlx"
    "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DQWEN_MODEL_ROOT=$ENV{QWEN25_MODEL_ROOT}"
    "-DQWEN_CASES=$ENV{QWEN25_CASES}"
    "-DEXPECTED_LOCK=qwen2.5-1.5b-instruct-4bit"
    "-DEXPECTED_KV=fp16"
    "-DEXPECTED_LAYERS=28"
    "-DEXPECTED_PROMPT_IDS=34"
    "-DEXPECTED_GENERATED=256"
    "-DEXPECTED_UTF8=1162"
    "-DORACLE_SUBDIR=acceptance"
    "-DCASE_NAME=qwen25")
  set_tests_properties(T-M2-06.qwen25 PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 2400)
  edgellm_add_named_install_test(T-M2-06.qwen3 installed_engine_qwen.cmake
    "integration;mlx"
    "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DQWEN_MODEL_ROOT=$ENV{QWEN3_MODEL_ROOT}"
    "-DQWEN_CASES=$ENV{QWEN3_CASES}"
    "-DEXPECTED_LOCK=qwen3-4b"
    "-DEXPECTED_KV=bf16"
    "-DEXPECTED_LAYERS=36"
    "-DEXPECTED_PROMPT_IDS=17"
    "-DEXPECTED_GENERATED=256"
    "-DEXPECTED_UTF8=1266"
    "-DORACLE_SUBDIR=false"
    "-DCASE_NAME=qwen3")
  set_tests_properties(T-M2-06.qwen3 PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 2400)
  edgellm_add_install_test(T-M1-09 installed_qwen.cmake "integration;mlx"
    "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DQWEN25_MODEL_ROOT=$ENV{QWEN25_MODEL_ROOT}"
    "-DQWEN25_CASES=$ENV{QWEN25_CASES}"
    "-DQWEN25_LOCK=${CMAKE_CURRENT_SOURCE_DIR}/fixtures/manifests/qwen2.5-1.5b-instruct.json"
    "-DEDGELLM_STREAM_PROBE=$<TARGET_FILE:edgellm_installed_stream_probe>"
    ${_edgellm_bundle_args})
  edgellm_add_install_test(T-M1-10 installed_qwen3.cmake "integration;mlx"
    "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DQWEN3_MODEL_ROOT=$ENV{QWEN3_MODEL_ROOT}"
    "-DQWEN3_CASES=$ENV{QWEN3_CASES}"
    "-DQWEN3_LOCK=${CMAKE_CURRENT_SOURCE_DIR}/fixtures/manifests/qwen3-4b.json"
    "-DQWEN25_MODEL_ROOT=$ENV{QWEN25_MODEL_ROOT}"
    "-DQWEN25_CASES=$ENV{QWEN25_CASES}"
    "-DEDGELLM_STREAM_PROBE=$<TARGET_FILE:edgellm_installed_stream_probe>"
    ${_edgellm_bundle_args})
endif()
