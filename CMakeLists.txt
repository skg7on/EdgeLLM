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

cmake_minimum_required(VERSION 3.25)

project(EdgeLLM VERSION 0.1.0 LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
include(Platform)

option(EDGELLM_MLX "Build the Apple MLX smoke target" OFF)
option(EDGELLM_CPU_REF "Build the CPU reference backend" OFF)
option(EDGELLM_SERVER "Build the server application" OFF)
option(EDGELLM_TESTS "Build tests and register CTest cases" ON)
option(EDGELLM_DYNAMIC_PLUGINS "Build the dynamic plugin loader" OFF)
option(EDGELLM_BUNDLE_MLX
  "Install the tested libmlx.dylib and mlx.metallib into the prefix" ON)
set(EDGELLM_MLX_ROOT "" CACHE PATH
  "MLX installation prefix; empty uses the Homebrew defaults")

include(Dependencies)
edgellm_verify_vendored_json()
include(GNUInstallDirs)

if(EDGELLM_MLX)
  edgellm_find_mlx()
endif()

foreach(_inert_option IN ITEMS EDGELLM_CPU_REF EDGELLM_SERVER EDGELLM_DYNAMIC_PLUGINS)
  if(${_inert_option})
    message(WARNING
      "${_inert_option}=ON is declared by the RFC but has no target in M0.01; "
      "the option currently has no effect.")
  endif()
endforeach()

add_library(edgellm_core STATIC
  src/runtime/version.cpp
  src/model/json.cpp
  src/model/sha256.cpp
  src/model/canonical_json.cpp
  src/model/spec.cpp
  src/model/registry.cpp
  src/state/sequence_cursor.cpp
  src/weights/manifest.cpp
  src/weights/safetensors.cpp
  src/weights/weight_manifest.cpp
  src/weights/loader.cpp
  src/sampling/reference.cpp
  src/tokenizer/adapter.cpp
  src/tokenizer/stream_decoder.cpp)
target_compile_features(edgellm_core PUBLIC cxx_std_20)
set_target_properties(edgellm_core PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(edgellm_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:include>")
target_include_directories(edgellm_core SYSTEM PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
target_include_directories(edgellm_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>")
edgellm_apply_warnings(edgellm_core)

add_library(edgellm_mock STATIC backends/mock/registration.cpp)
target_compile_features(edgellm_mock PUBLIC cxx_std_20)
set_target_properties(edgellm_mock PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_mock PUBLIC edgellm_core)
edgellm_apply_warnings(edgellm_mock)

add_library(edgellm_cpu_ref STATIC
  backends/cpu_ref/tensor.cpp
  backends/cpu_ref/ops.cpp
  backends/cpu_ref/decoder.cpp
  backends/cpu_ref/load_tiny.cpp)
target_compile_features(edgellm_cpu_ref PUBLIC cxx_std_20)
set_target_properties(edgellm_cpu_ref PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_cpu_ref PUBLIC edgellm_core)
target_include_directories(edgellm_cpu_ref PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref>")
target_include_directories(edgellm_cpu_ref SYSTEM PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
edgellm_apply_warnings(edgellm_cpu_ref)

add_executable(edgellm_cli apps/cli/main.cpp apps/cli/generation.cpp)
target_compile_features(edgellm_cli PRIVATE cxx_std_20)
set_target_properties(edgellm_cli PROPERTIES
  OUTPUT_NAME edgellm
  CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_cli PRIVATE edgellm_mock edgellm_cpu_ref)
target_include_directories(edgellm_cli SYSTEM PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
edgellm_apply_warnings(edgellm_cli)

if(EDGELLM_MLX)
  function(edgellm_add_mlx_executable target output_name)
    add_executable(${target} ${ARGN})
    target_compile_features(${target} PRIVATE cxx_std_20)
    set_target_properties(${target} PROPERTIES
      OUTPUT_NAME ${output_name}
      CXX_EXTENSIONS OFF
      INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}"
      INSTALL_RPATH_USE_LINK_PATH FALSE)
    target_include_directories(${target} SYSTEM PRIVATE
      "${EDGELLM_MLX_INCLUDE_DIR}"
      "${EDGELLM_MLX_INCLUDE_DIR}/metal_cpp")
    target_include_directories(${target} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/spikes/mlx")
    target_link_libraries(${target} PRIVATE
      edgellm_core
      "${EDGELLM_MLX_LIBRARY}"
      "-framework Metal"
      "-framework Foundation"
      "-framework QuartzCore"
      "-framework Accelerate")
    edgellm_apply_warnings(${target})
  endfunction()

  edgellm_add_mlx_executable(edgellm_mlx edgellm-mlx-smoke
    spikes/mlx/smoke.cpp)
  edgellm_add_mlx_executable(edgellm_mlx_ops_probe edgellm-mlx-ops-probe
    spikes/mlx/ops.cpp)
  edgellm_add_mlx_executable(edgellm_mlx_async_probe edgellm-mlx-async-probe
    spikes/mlx/async.cpp)
  edgellm_add_mlx_executable(edgellm_mlx_memory_probe edgellm-mlx-memory-probe
    spikes/mlx/memory.cpp)

  if(EDGELLM_TESTS)
    edgellm_add_mlx_executable(edgellm_mlx_golden edgellm-mlx-golden
      tests/golden/mlx_ops.cpp)
    edgellm_add_mlx_executable(edgellm_mlx_completion edgellm-mlx-completion
      tests/integration/mlx_completion.cpp)
    edgellm_add_mlx_executable(edgellm_m1_weight_load edgellm-m1-weight-load
      tests/integration/weight_load.cpp
      backends/mlx/model/weights.cpp)
    target_include_directories(edgellm_m1_weight_load PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx/model"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
    target_compile_definitions(edgellm_m1_weight_load PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

    set(_edgellm_mlx_forward_sources
      backends/mlx/model/decoder.cpp
      backends/mlx/model/linear.cpp
      backends/mlx/model/attention.cpp
      backends/mlx/model/qwen2.cpp
      backends/mlx/model/weights.cpp
      backends/mlx/runtime/context.cpp)

    edgellm_add_mlx_executable(edgellm_m1_mlx_decoder edgellm-m1-mlx-decoder
      tests/golden/mlx_decoder.cpp
      ${_edgellm_mlx_forward_sources})
    target_include_directories(edgellm_m1_mlx_decoder PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
    target_include_directories(edgellm_m1_mlx_decoder SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
    target_compile_definitions(edgellm_m1_mlx_decoder PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME T-M1-04.golden COMMAND edgellm_m1_mlx_decoder)
    set_tests_properties(T-M1-04.golden PROPERTIES LABELS "golden;mlx" TIMEOUT 300)

    edgellm_add_mlx_executable(edgellm_m1_qwen3_decoder edgellm-m1-qwen3-decoder
      tests/golden/qwen3_decoder.cpp
      ${_edgellm_mlx_forward_sources})
    target_include_directories(edgellm_m1_qwen3_decoder PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
    target_include_directories(edgellm_m1_qwen3_decoder SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
    target_compile_definitions(edgellm_m1_qwen3_decoder PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME T-M1-07.qwen3 COMMAND edgellm_m1_qwen3_decoder)
    set_tests_properties(T-M1-07.qwen3 PROPERTIES LABELS "golden;mlx" TIMEOUT 300)

    edgellm_add_mlx_executable(edgellm_native_bench edgellm-native-bench
      backends/mlx/bench/native_bench.cpp
      ${_edgellm_mlx_forward_sources})
    target_include_directories(edgellm_native_bench PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx")
    target_include_directories(edgellm_native_bench SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
    target_compile_definitions(edgellm_native_bench PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

    edgellm_add_mlx_executable(edgellm_native_generate edgellm-native-generate
      backends/mlx/app/native_generate.cpp
      backends/mlx/cache/dense_cache.cpp
      ${_edgellm_mlx_forward_sources})
    target_include_directories(edgellm_native_generate PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx")
    target_include_directories(edgellm_native_generate SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
    target_compile_definitions(edgellm_native_generate PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

    set(_edgellm_m108_trace "${CMAKE_BINARY_DIR}/m1.08-trace.gputrace")
    add_test(NAME T-M1-08.trace
      COMMAND edgellm_m1_mlx_decoder --trace "${_edgellm_m108_trace}")
    set_tests_properties(T-M1-08.trace PROPERTIES
      LABELS "integration;mlx"
      ENVIRONMENT "MTL_CAPTURE_ENABLED=1"
      SKIP_RETURN_CODE 77
      TIMEOUT 300)

    edgellm_add_mlx_executable(edgellm_m1_mlx_linear edgellm-m1-mlx-linear
      tests/golden/mlx_linear.cpp
      backends/mlx/model/linear.cpp)
    target_include_directories(edgellm_m1_mlx_linear PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
    target_include_directories(edgellm_m1_mlx_linear SYSTEM PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
    target_link_libraries(edgellm_m1_mlx_linear PRIVATE edgellm_cpu_ref)
    target_compile_definitions(edgellm_m1_mlx_linear PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME T-M1-04.linear COMMAND edgellm_m1_mlx_linear)
    set_tests_properties(T-M1-04.linear PROPERTIES LABELS "unit;mlx" TIMEOUT 300)

    edgellm_add_mlx_executable(edgellm_m1_mlx_attention edgellm-m1-mlx-attention
      tests/golden/mlx_attention.cpp
      backends/mlx/model/attention.cpp
      backends/mlx/runtime/context.cpp)
    target_include_directories(edgellm_m1_mlx_attention PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
    target_link_libraries(edgellm_m1_mlx_attention PRIVATE edgellm_cpu_ref)
    target_compile_definitions(edgellm_m1_mlx_attention PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME T-M1-04.attention COMMAND edgellm_m1_mlx_attention)
    set_tests_properties(T-M1-04.attention PROPERTIES LABELS "unit;mlx" TIMEOUT 300)

    edgellm_add_mlx_executable(edgellm_m1_dense_cache edgellm-m1-dense-cache
      tests/integration/dense_cache.cpp
      backends/mlx/cache/dense_cache.cpp)
    target_include_directories(edgellm_m1_dense_cache PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
    target_compile_definitions(edgellm_m1_dense_cache PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME T-M1-05.dense COMMAND edgellm_m1_dense_cache)
    set_tests_properties(T-M1-05.dense PROPERTIES LABELS "integration;mlx" TIMEOUT 300)
  endif()

  set(_edgellm_paged_kv_kernel_dir "${CMAKE_BINARY_DIR}/paged-kv-kernels")
  file(COPY
    "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv/page_write.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv/direct_read.metal"
    DESTINATION "${_edgellm_paged_kv_kernel_dir}")

  if(EDGELLM_TESTS)
    edgellm_add_mlx_executable(edgellm_paged_kv_probe edgellm-paged-kv-probe
      spikes/paged_kv/probe_main.cpp
      spikes/paged_kv/arena.cpp
      spikes/paged_kv/mlx_extension.cpp
      spikes/paged_kv/metal_bridge.cpp)
    target_include_directories(edgellm_paged_kv_probe PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv")

    set(_edgellm_m005_out "${CMAKE_BINARY_DIR}/m0.05")

    foreach(_entry IN ITEMS
        "metal_control|metal-control|direct"
        "metal_control_lifetime|metal-control|lifetime"
        "mlx_extension|A|direct"
        "mlx_extension_lifetime|A|lifetime"
        "metal_bridge|B|direct"
        "metal_bridge_lifetime|B|lifetime")
      string(REPLACE "|" ";" _fields "${_entry}")
      list(GET _fields 0 _test_name)
      list(GET _fields 1 _route)
      list(GET _fields 2 _case)
      add_test(NAME "T-M0-05.${_test_name}"
        COMMAND edgellm_paged_kv_probe
          --route "${_route}"
          --case "${_case}"
          --kernel-dir "${_edgellm_paged_kv_kernel_dir}"
          --out "${_edgellm_m005_out}/${_test_name}")
      set_tests_properties("T-M0-05.${_test_name}" PROPERTIES
        LABELS "integration;mlx"
        SKIP_RETURN_CODE 77
        TIMEOUT 600)
    endforeach()

    add_test(NAME T-M0-05.traffic
      COMMAND edgellm_paged_kv_probe
        --route metal-control
        --case scale
        --kernel-dir "${_edgellm_paged_kv_kernel_dir}"
        --out "${_edgellm_m005_out}/traffic-control")
    set_tests_properties(T-M0-05.traffic PROPERTIES
      LABELS "integration;mlx;perf"
      SKIP_RETURN_CODE 77
      TIMEOUT 600)

    add_test(NAME T-M0-05.traffic_bridge
      COMMAND edgellm_paged_kv_probe
        --route B
        --case scale
        --kernel-dir "${_edgellm_paged_kv_kernel_dir}"
        --out "${_edgellm_m005_out}/traffic-bridge"
        --trace "${_edgellm_m005_out}/route-b.gputrace")
    set_tests_properties(T-M0-05.traffic_bridge PROPERTIES
      LABELS "integration;mlx;perf"
      ENVIRONMENT "MTL_CAPTURE_ENABLED=1"
      SKIP_RETURN_CODE 77
      TIMEOUT 900)
  endif()
endif()

if(EDGELLM_TESTS)
  enable_testing()

  add_executable(edgellm_paged_kv_fixture tests/integration/paged_spike.cpp)
  target_compile_features(edgellm_paged_kv_fixture PRIVATE cxx_std_20)
  set_target_properties(edgellm_paged_kv_fixture PROPERTIES CXX_EXTENSIONS OFF)
  target_include_directories(edgellm_paged_kv_fixture PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv")
  edgellm_apply_warnings(edgellm_paged_kv_fixture)
  add_test(NAME T-M0-05.fixture COMMAND edgellm_paged_kv_fixture)
  set_tests_properties(T-M0-05.fixture PROPERTIES
    LABELS "integration;unit"
    TIMEOUT 60)

  add_executable(edgellm_abi_c11 tests/conformance/abi_c11.c)
  target_include_directories(edgellm_abi_c11 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
  set_target_properties(edgellm_abi_c11 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF)
  target_compile_features(edgellm_abi_c11 PRIVATE c_std_11)
  edgellm_apply_warnings(edgellm_abi_c11)
  add_test(NAME T-M0-01.abi_c11 COMMAND edgellm_abi_c11)
  set_tests_properties(T-M0-01.abi_c11 PROPERTIES LABELS conformance)

  add_executable(edgellm_abi_contract_c11
    tests/conformance/abi_contract_c11.c)
  target_include_directories(edgellm_abi_contract_c11 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
  set_target_properties(edgellm_abi_contract_c11 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF)
  target_compile_features(edgellm_abi_contract_c11 PRIVATE c_std_11)
  edgellm_apply_warnings(edgellm_abi_contract_c11)
  add_test(NAME T-M0-06.abi_c11 COMMAND edgellm_abi_contract_c11)
  set_tests_properties(T-M0-06.abi_c11 PROPERTIES
    LABELS "conformance")

  add_executable(edgellm_abi_contract_cpp
    tests/conformance/abi_contract_cpp.cpp)
  target_compile_features(edgellm_abi_contract_cpp PRIVATE cxx_std_20)
  set_target_properties(edgellm_abi_contract_cpp PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_abi_contract_cpp PRIVATE edgellm_core)
  edgellm_apply_warnings(edgellm_abi_contract_cpp)
  add_test(NAME T-M0-06.abi_cpp COMMAND edgellm_abi_contract_cpp)
  set_tests_properties(T-M0-06.abi_cpp PROPERTIES
    LABELS "conformance;unit")

  add_executable(edgellm_mock_events tests/conformance/mock_events.cpp)
  target_compile_features(edgellm_mock_events PRIVATE cxx_std_20)
  set_target_properties(edgellm_mock_events PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_mock_events PRIVATE edgellm_core)
  edgellm_apply_warnings(edgellm_mock_events)
  add_test(NAME T-M0-06.mock_events COMMAND edgellm_mock_events)
  set_tests_properties(T-M0-06.mock_events PROPERTIES
    LABELS "unit;conformance")

  add_executable(edgellm_m1_types tests/unit/error_context.cpp)
  target_compile_features(edgellm_m1_types PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_types PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_types PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_types PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_compile_definitions(edgellm_m1_types PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_types)
  add_test(NAME T-M1-01.types COMMAND edgellm_m1_types)
  set_tests_properties(T-M1-01.types PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_json tests/unit/bounded_json.cpp)
  target_compile_features(edgellm_m1_json PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_json PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_json PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_json PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_include_directories(edgellm_m1_json SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
  target_compile_definitions(edgellm_m1_json PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_json)
  add_test(NAME T-M1-01.json COMMAND edgellm_m1_json)
  set_tests_properties(T-M1-01.json PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_digest tests/unit/canonical_digest.cpp)
  target_compile_features(edgellm_m1_digest PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_digest PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_digest PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_digest PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_include_directories(edgellm_m1_digest SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
  target_compile_definitions(edgellm_m1_digest PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_digest)
  add_test(NAME T-M1-01.digest COMMAND edgellm_m1_digest)
  set_tests_properties(T-M1-01.digest PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_model_spec tests/unit/model_spec.cpp)
  target_compile_features(edgellm_m1_model_spec PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_model_spec PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_model_spec PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_model_spec PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_include_directories(edgellm_m1_model_spec SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
  target_compile_definitions(edgellm_m1_model_spec PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_model_spec)
  add_test(NAME T-M1-01.model_spec COMMAND edgellm_m1_model_spec)
  set_tests_properties(T-M1-01.model_spec PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_safetensors tests/unit/safetensors.cpp)
  target_compile_features(edgellm_m1_safetensors PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_safetensors PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_safetensors PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_safetensors PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_compile_definitions(edgellm_m1_safetensors PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_safetensors)
  add_test(NAME T-M1-02.safetensors COMMAND edgellm_m1_safetensors)
  set_tests_properties(T-M1-02.safetensors PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_local_budget tests/unit/local_budget.cpp)
  target_compile_features(edgellm_m1_local_budget PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_local_budget PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_local_budget PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_local_budget PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_compile_definitions(edgellm_m1_local_budget PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_local_budget)
  add_test(NAME T-M1-02.budget COMMAND edgellm_m1_local_budget)
  set_tests_properties(T-M1-02.budget PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_sequence_cursor tests/unit/sequence_cursor.cpp)
  target_compile_features(edgellm_m1_sequence_cursor PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_sequence_cursor PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_sequence_cursor PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_sequence_cursor PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_compile_definitions(edgellm_m1_sequence_cursor PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_sequence_cursor)
  add_test(NAME T-M1-05.cursor COMMAND edgellm_m1_sequence_cursor)
  set_tests_properties(T-M1-05.cursor PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_sampler tests/unit/sampler.cpp)
  target_compile_features(edgellm_m1_sampler PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_sampler PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_sampler PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_sampler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_compile_definitions(edgellm_m1_sampler PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_sampler)
  add_test(NAME T-M1-06.sampler COMMAND edgellm_m1_sampler)
  set_tests_properties(T-M1-06.sampler PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_tokenizer tests/golden/tokenizer.cpp)
  target_compile_features(edgellm_m1_tokenizer PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_tokenizer PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_tokenizer PRIVATE edgellm_core)
  target_include_directories(edgellm_m1_tokenizer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_include_directories(edgellm_m1_tokenizer SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
  target_compile_definitions(edgellm_m1_tokenizer PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_tokenizer)
  add_test(NAME T-M1-06.tokenizer COMMAND edgellm_m1_tokenizer)
  set_tests_properties(T-M1-06.tokenizer PROPERTIES LABELS "golden;unit" TIMEOUT 60)

  add_executable(edgellm_m1_generation tests/integration/cli_generation.cpp
    apps/cli/generation.cpp)
  target_compile_features(edgellm_m1_generation PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_generation PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_generation PRIVATE edgellm_core edgellm_cpu_ref)
  target_include_directories(edgellm_m1_generation PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref")
  target_compile_definitions(edgellm_m1_generation PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_generation)
  add_test(NAME T-M1-06.generation COMMAND edgellm_m1_generation)
  set_tests_properties(T-M1-06.generation PROPERTIES LABELS integration TIMEOUT 120)

  add_executable(edgellm_m1_cli tests/integration/cli.cpp)
  target_compile_features(edgellm_m1_cli PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_cli PROPERTIES CXX_EXTENSIONS OFF)
  target_include_directories(edgellm_m1_cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_include_directories(edgellm_m1_cli SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
  target_compile_definitions(edgellm_m1_cli PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_cli)
  add_test(NAME T-M1-06.cli COMMAND edgellm_m1_cli $<TARGET_FILE:edgellm_cli>)
  set_tests_properties(T-M1-06.cli PROPERTIES LABELS integration TIMEOUT 120)

  add_executable(edgellm_m1_attention_ref tests/unit/attention_reference.cpp)
  target_compile_features(edgellm_m1_attention_ref PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_attention_ref PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_attention_ref PRIVATE edgellm_cpu_ref)
  target_include_directories(edgellm_m1_attention_ref PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_compile_definitions(edgellm_m1_attention_ref PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_attention_ref)
  add_test(NAME T-M1-03.attention COMMAND edgellm_m1_attention_ref)
  set_tests_properties(T-M1-03.attention PROPERTIES LABELS unit TIMEOUT 60)

  add_executable(edgellm_m1_cpu_decoder tests/golden/cpu_decoder.cpp)
  target_compile_features(edgellm_m1_cpu_decoder PRIVATE cxx_std_20)
  set_target_properties(edgellm_m1_cpu_decoder PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_m1_cpu_decoder PRIVATE edgellm_cpu_ref)
  target_include_directories(edgellm_m1_cpu_decoder PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
  target_include_directories(edgellm_m1_cpu_decoder SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
  target_compile_definitions(edgellm_m1_cpu_decoder PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  edgellm_apply_warnings(edgellm_m1_cpu_decoder)
  add_test(NAME T-M1-03.golden COMMAND edgellm_m1_cpu_decoder)
  set_tests_properties(T-M1-03.golden PROPERTIES LABELS "golden;unit" TIMEOUT 300)

  # GCC 13's -Warray-bounds reports false positives inside libstdc++/nlohmann
  # templates instantiated in these test translation units. Keep the warning
  # on project code and suppress it only for the nlohmann-consuming tests.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    foreach(_edgellm_nlohmann_test IN ITEMS
        edgellm_m1_json
        edgellm_m1_digest
        edgellm_m1_model_spec
        edgellm_m1_cpu_decoder)
      target_compile_options(${_edgellm_nlohmann_test} PRIVATE
        -Wno-array-bounds)
    endforeach()
  endif()

  if(DEFINED ENV{TMPDIR})
    set(_edgellm_test_tmp "$ENV{TMPDIR}")
  else()
    set(_edgellm_test_tmp "/tmp")
  endif()
  string(SHA256 _edgellm_build_hash "${CMAKE_BINARY_DIR}")
  string(SUBSTRING "${_edgellm_build_hash}" 0 8 _edgellm_build_tag)
  set(_edgellm_smoke_prefix
    "${_edgellm_test_tmp}/edgellm-T-M0-01-${CMAKE_BUILD_TYPE}-${_edgellm_build_tag}/prefix")
  set(_edgellm_smoke_work
    "${_edgellm_test_tmp}/edgellm-T-M0-01-${CMAKE_BUILD_TYPE}-${_edgellm_build_tag}/work")

  add_test(NAME T-M0-01.installed
    COMMAND "${CMAKE_COMMAND}"
      "-DEDGELLM_BUILD_DIR=${CMAKE_BINARY_DIR}"
      "-DEDGELLM_CMAKE=${CMAKE_COMMAND}"
      "-DEDGELLM_PREFIX_DIR=${_edgellm_smoke_prefix}"
      "-DEDGELLM_WORK_DIR=${_edgellm_smoke_work}"
      "-DEDGELLM_CONFIG=$<CONFIG>"
      "-DEDGELLM_MLX_ENABLED=${EDGELLM_MLX}"
      "-DEDGELLM_BUNDLE_MLX=${EDGELLM_BUNDLE_MLX}"
      "-DEDGELLM_MLX_LIBRARY_SHA256=${EDGELLM_MLX_LIBRARY_SHA256}"
      "-DEDGELLM_MLX_METALLIB_SHA256=${EDGELLM_MLX_METALLIB_SHA256}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/installed_smoke.cmake")
  set_tests_properties(T-M0-01.installed PROPERTIES
    LABELS integration
    TIMEOUT 300)

  set(_edgellm_m106_prefix
    "${_edgellm_test_tmp}/edgellm-T-M1-06-${CMAKE_BUILD_TYPE}-${_edgellm_build_tag}/prefix")
  set(_edgellm_m106_work
    "${_edgellm_test_tmp}/edgellm-T-M1-06-${CMAKE_BUILD_TYPE}-${_edgellm_build_tag}/work")

  add_test(NAME T-M1-06.installed
    COMMAND "${CMAKE_COMMAND}"
      "-DEDGELLM_BUILD_DIR=${CMAKE_BINARY_DIR}"
      "-DEDGELLM_CMAKE=${CMAKE_COMMAND}"
      "-DEDGELLM_PREFIX_DIR=${_edgellm_m106_prefix}"
      "-DEDGELLM_WORK_DIR=${_edgellm_m106_work}"
      "-DEDGELLM_CONFIG=$<CONFIG>"
      "-DEDGELLM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/installed_generate.cmake")
  set_tests_properties(T-M1-06.installed PROPERTIES
    LABELS integration
    TIMEOUT 300)

  if(EDGELLM_MLX)
    add_test(NAME T-M0-02.golden COMMAND edgellm_mlx_golden)
    set_tests_properties(T-M0-02.golden PROPERTIES
      LABELS "golden;mlx"
      TIMEOUT 300)

    add_test(NAME T-M0-02.completion COMMAND edgellm_mlx_completion)
    set_tests_properties(T-M0-02.completion PROPERTIES
      LABELS "integration;mlx"
      TIMEOUT 300)

    add_test(NAME T-M1-02.load COMMAND edgellm_m1_weight_load load)
    set_tests_properties(T-M1-02.load PROPERTIES
      LABELS "integration;mlx"
      TIMEOUT 300)

    add_test(NAME T-M1-02.cycles COMMAND edgellm_m1_weight_load cycles)
    set_tests_properties(T-M1-02.cycles PROPERTIES
      LABELS "integration;mlx;perf"
      TIMEOUT 300)

    set(_edgellm_m002_prefix
      "${_edgellm_test_tmp}/edgellm-T-M0-02-${CMAKE_BUILD_TYPE}-${_edgellm_build_tag}/prefix")
    set(_edgellm_m002_work
      "${_edgellm_test_tmp}/edgellm-T-M0-02-${CMAKE_BUILD_TYPE}-${_edgellm_build_tag}/work")
    add_test(NAME T-M0-02.installed
      COMMAND "${CMAKE_COMMAND}"
        "-DEDGELLM_BUILD_DIR=${CMAKE_BINARY_DIR}"
        "-DEDGELLM_CMAKE=${CMAKE_COMMAND}"
        "-DEDGELLM_PREFIX_DIR=${_edgellm_m002_prefix}"
        "-DEDGELLM_WORK_DIR=${_edgellm_m002_work}"
        "-DEDGELLM_CONFIG=$<CONFIG>"
        "-DEDGELLM_BUNDLE_MLX=${EDGELLM_BUNDLE_MLX}"
        "-DEDGELLM_MLX_LIBRARY_SHA256=${EDGELLM_MLX_LIBRARY_SHA256}"
        "-DEDGELLM_MLX_METALLIB_SHA256=${EDGELLM_MLX_METALLIB_SHA256}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/mlx_installed.cmake")
    set_tests_properties(T-M0-02.installed PROPERTIES
      LABELS "integration;mlx"
      TIMEOUT 300)

    set(_edgellm_m002_trace
      "${CMAKE_BINARY_DIR}/m0.02-trace.gputrace")
    add_test(NAME T-M0-02.trace
      COMMAND edgellm_mlx_async_probe --trace "${_edgellm_m002_trace}")
    set_tests_properties(T-M0-02.trace PROPERTIES
      LABELS "integration;mlx"
      ENVIRONMENT "MTL_CAPTURE_ENABLED=1"
      SKIP_RETURN_CODE 77
      TIMEOUT 300)
  endif()

  set(_edgellm_audit_args
    "-DCOMPILE_COMMANDS=${CMAKE_BINARY_DIR}/compile_commands.json"
    "-DEDGELLM_CLI=$<TARGET_FILE:edgellm_cli>"
    "-DEDGELLM_MLX=${EDGELLM_MLX}")
  if(EDGELLM_MLX)
    list(APPEND _edgellm_audit_args
      "-DEDGELLM_MLX_INCLUDE_DIR=${EDGELLM_MLX_INCLUDE_DIR}"
      "-DEDGELLM_MLX_SMOKE=$<TARGET_FILE:edgellm_mlx>")
  endif()
  add_test(NAME T-M0-01.core_audit
    COMMAND "${CMAKE_COMMAND}" ${_edgellm_audit_args}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/core_include_audit.cmake")
  set_tests_properties(T-M0-01.core_audit PROPERTIES LABELS unit)

  find_program(EDGELLM_CLANG_FORMAT NAMES clang-format)
  if(EDGELLM_CLANG_FORMAT)
    add_test(NAME T-M0-01.format
      COMMAND "${CMAKE_COMMAND}"
        "-DCLANG_FORMAT=${EDGELLM_CLANG_FORMAT}"
        "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/format_check.cmake")
    set_tests_properties(T-M0-01.format PROPERTIES LABELS unit)
  else()
    message(STATUS
      "clang-format not found; T-M0-01.format is not registered")
  endif()

  # Offline fixture tooling is test-only; Python never enters the runtime.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME T-M1-01.dependency
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/vendored_dependency_contract.py"
        --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(T-M1-01.dependency PROPERTIES
      LABELS "unit;conformance"
      TIMEOUT 60)

    add_test(NAME T-M0-04.contract
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/perf/bench_contract.py"
        --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(T-M0-04.contract PROPERTIES
      LABELS "unit;perf"
      TIMEOUT 60)

    add_test(NAME T-M1-07.baseline
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/perf/native_baseline.py"
        --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(T-M1-07.baseline PROPERTIES
      LABELS "unit;perf"
      TIMEOUT 60)

    add_test(NAME T-M0-06.catalog
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/catalog_contract.py")
    set_tests_properties(T-M0-06.catalog PROPERTIES
      LABELS "unit;conformance"
      TIMEOUT 60)

    add_test(NAME T-M0-06.contract
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/gate_contract.py")
    set_tests_properties(T-M0-06.contract PROPERTIES
      LABELS "unit;conformance"
      TIMEOUT 120)

    add_test(NAME T-M0-05.contract
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/paged_gate_contract.py")
    set_tests_properties(T-M0-05.contract PROPERTIES
      LABELS "unit;conformance"
      TIMEOUT 120)

    add_test(NAME T-M0-03.contract
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/fixture_contract.py"
        --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(T-M0-03.contract PROPERTIES
      LABELS "golden;unit"
      TIMEOUT 300)

    foreach(_case IN ITEMS oracle_export oracle_qualification real_model_lock)
      add_test(NAME T-M0-03.${_case}_contract
        COMMAND "${Python3_EXECUTABLE}" -I
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/${_case}_contract.py")
      set_tests_properties(T-M0-03.${_case}_contract PROPERTIES
        LABELS "golden;unit"
        TIMEOUT 300)
    endforeach()

    add_test(NAME T-M0-03.oracle_mlx
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/oracle_mlx_check.py"
        --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(T-M0-03.oracle_mlx PROPERTIES
      LABELS "golden;mlx"
      SKIP_RETURN_CODE 77
      TIMEOUT 300)
  else()
    message(STATUS
      "Python3 interpreter not found; T-M0-03 tests are not registered")
  endif()
endif()

install(TARGETS edgellm_core edgellm_mock edgellm_cli
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/edgellm")

if(EDGELLM_MLX)
  install(TARGETS edgellm_mlx edgellm_mlx_ops_probe
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  if(EDGELLM_BUNDLE_MLX)
    install(FILES "${EDGELLM_MLX_LIBRARY}" "${EDGELLM_MLX_METALLIB}"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    foreach(_edgellm_mlx_executable IN ITEMS
        edgellm-mlx-smoke
        edgellm-mlx-ops-probe)
      install(CODE "
        set(EXECUTABLE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/${_edgellm_mlx_executable}\")
        set(OLD_INSTALL_NAME \"${EDGELLM_MLX_INSTALL_NAME}\")
        include(\"${CMAKE_CURRENT_LIST_DIR}/cmake/BundleMlx.cmake\")
      ")
    endforeach()
  endif()
endif()
