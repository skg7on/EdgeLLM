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

edgellm_add_mlx_executable(edgellm_mlx_golden edgellm-mlx-golden
  tests/golden/mlx_ops.cpp)
edgellm_add_mlx_executable(edgellm_mlx_completion edgellm-mlx-completion
  tests/integration/mlx_completion.cpp)
add_test(NAME T-M0-02.golden COMMAND edgellm_mlx_golden)
set_tests_properties(T-M0-02.golden PROPERTIES
  LABELS "golden;mlx"
  TIMEOUT 300)

add_test(NAME T-M0-02.completion COMMAND edgellm_mlx_completion)
set_tests_properties(T-M0-02.completion PROPERTIES
  LABELS "integration;mlx"
  TIMEOUT 300)

edgellm_add_mlx_executable(edgellm_m1_weight_load edgellm-m1-weight-load
  tests/integration/weight_load.cpp
  backends/mlx/model/weights.cpp)
target_include_directories(edgellm_m1_weight_load PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx/model"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
target_compile_definitions(edgellm_m1_weight_load PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# Apple-only: the Apple composition registers mlx and the backend reports real
# device/model rows while execution stays closed.
add_executable(edgellm_m2_mlx_registration
  tests/conformance/mlx_registration.cpp)
edgellm_configure_cxx(edgellm_m2_mlx_registration PRIVATE)
target_link_libraries(edgellm_m2_mlx_registration PRIVATE
  edgellm_builtins_apple)
target_include_directories(edgellm_m2_mlx_registration PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_mlx_registration PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M2-02.mlx_registration
  COMMAND edgellm_m2_mlx_registration)
set_tests_properties(T-M2-02.mlx_registration PROPERTIES
  LABELS "conformance;unit;mlx"
  TIMEOUT 300)

add_test(NAME T-M1-02.load COMMAND edgellm_m1_weight_load load)
set_tests_properties(T-M1-02.load PROPERTIES
  LABELS "integration;mlx"
  TIMEOUT 300)

add_test(NAME T-M1-02.cycles COMMAND edgellm_m1_weight_load cycles)
set_tests_properties(T-M1-02.cycles PROPERTIES
  LABELS "integration;mlx;perf"
  TIMEOUT 300)

edgellm_add_mlx_decoder(edgellm_m1_mlx_decoder edgellm-m1-mlx-decoder
  tests/golden/mlx_decoder.cpp)
target_include_directories(edgellm_m1_mlx_decoder PRIVATE tests/unit)
add_test(NAME T-M1-04.golden COMMAND edgellm_m1_mlx_decoder)
set_tests_properties(T-M1-04.golden PROPERTIES LABELS "golden;mlx" TIMEOUT 300)

edgellm_add_mlx_decoder(edgellm_m1_qwen3_decoder edgellm-m1-qwen3-decoder
  tests/golden/qwen3_decoder.cpp)
target_include_directories(edgellm_m1_qwen3_decoder PRIVATE tests/unit)
add_test(NAME T-M1-07.qwen3 COMMAND edgellm_m1_qwen3_decoder)
set_tests_properties(T-M1-07.qwen3 PROPERTIES LABELS "golden;mlx" TIMEOUT 300)
add_test(NAME T-M1-10.bf16 COMMAND edgellm_m1_qwen3_decoder real)
set_tests_properties(T-M1-10.bf16 PROPERTIES LABELS "golden;mlx" TIMEOUT 600)

function(edgellm_add_mlx_test target output_name)
  edgellm_add_mlx_executable(${target} ${output_name} ${ARGN})
  target_include_directories(${target} PRIVATE backends/mlx tests/unit)
  target_compile_definitions(${target} PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

edgellm_add_mlx_test(edgellm_m1_mlx_linear edgellm-m1-mlx-linear
  tests/golden/mlx_linear.cpp
  backends/mlx/model/linear.cpp)
edgellm_use_json(edgellm_m1_mlx_linear)
target_link_libraries(edgellm_m1_mlx_linear PRIVATE edgellm_cpu_ref)
add_test(NAME T-M1-04.linear COMMAND edgellm_m1_mlx_linear)
set_tests_properties(T-M1-04.linear PROPERTIES LABELS "unit;mlx" TIMEOUT 300)

edgellm_add_mlx_test(edgellm_m1_mlx_attention edgellm-m1-mlx-attention
  tests/golden/mlx_attention.cpp
  backends/mlx/model/attention.cpp
  backends/mlx/runtime/context.cpp)
target_link_libraries(edgellm_m1_mlx_attention PRIVATE edgellm_cpu_ref)
add_test(NAME T-M1-04.attention COMMAND edgellm_m1_mlx_attention)
set_tests_properties(T-M1-04.attention PROPERTIES LABELS "unit;mlx" TIMEOUT 300)

edgellm_add_mlx_test(edgellm_m1_dense_cache edgellm-m1-dense-cache
  tests/integration/dense_cache.cpp
  backends/mlx/cache/dense_cache.cpp)
add_test(NAME T-M1-05.dense COMMAND edgellm_m1_dense_cache)
set_tests_properties(T-M1-05.dense PROPERTIES LABELS "integration;mlx" TIMEOUT 300)

# M2.03 fenced native dense execution. Apple composition: drives the real MLX
# backend through EngineAccess::start_backend and observes the actual fenced
# destination against the CPU reference and the locked slices.
edgellm_add_mlx_test(edgellm_m2_mlx_fence edgellm-m2-mlx-fence
  tests/integration/mlx_fence.cpp)
edgellm_use_json(edgellm_m2_mlx_fence)
target_link_libraries(edgellm_m2_mlx_fence PRIVATE
  edgellm_builtins_apple
  edgellm_cpu_ref)
target_include_directories(edgellm_m2_mlx_fence PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fault")
add_test(NAME T-M2-03.mlx_fence COMMAND edgellm_m2_mlx_fence)
set_tests_properties(T-M2-03.mlx_fence PROPERTIES
  LABELS "integration;mlx"
  TIMEOUT 300)

# M2.06 live MLX snapshot resolution and load-only negotiation. Requires the
# locked read-only Qwen snapshot roots through QWEN25_MODEL_ROOT /
# QWEN3_MODEL_ROOT; absent inputs report NOT_RUN (exit 77).
add_executable(edgellm_m2_06_mlx_load tests/integration/engine_qwen.cpp)
edgellm_configure_cxx(edgellm_m2_06_mlx_load PRIVATE)
target_link_libraries(edgellm_m2_06_mlx_load PRIVATE edgellm_builtins_apple)
target_include_directories(edgellm_m2_06_mlx_load SYSTEM PRIVATE
  "${EDGELLM_MLX_INCLUDE_DIR}"
  "${EDGELLM_MLX_INCLUDE_DIR}/metal_cpp")
target_include_directories(edgellm_m2_06_mlx_load PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx")
add_test(NAME T-M2-06.mlx_load COMMAND edgellm_m2_06_mlx_load)
set_tests_properties(T-M2-06.mlx_load PROPERTIES
  LABELS "integration;mlx"
  SKIP_RETURN_CODE 77
  TIMEOUT 900)

add_test(NAME T-M2-06.mlx_dense COMMAND edgellm_m2_06_mlx_load dense)
set_tests_properties(T-M2-06.mlx_dense PROPERTIES
  LABELS "integration;mlx"
  SKIP_RETURN_CODE 77
  TIMEOUT 1800)

# M2.04 Mac memory series: separate owner ledger, MLX allocator, native Metal
# and macOS observation columns across warm-up and measured tiny dense cycles.
edgellm_add_mlx_test(edgellm_m2_04_footprint edgellm-m2-04-footprint
  tests/integration/footprint.cpp)
edgellm_use_json(edgellm_m2_04_footprint)
target_link_libraries(edgellm_m2_04_footprint PRIVATE edgellm_builtins_apple)
target_include_directories(edgellm_m2_04_footprint PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
add_test(NAME T-M2-04.footprint COMMAND edgellm_m2_04_footprint)
set_tests_properties(T-M2-04.footprint PROPERTIES
  LABELS "integration;mlx"
  TIMEOUT 600)

function(edgellm_add_trace_test name target filename)
  add_test(NAME ${name}
    COMMAND ${target} --trace "${CMAKE_BINARY_DIR}/${filename}")
  set_tests_properties(${name} PROPERTIES
    LABELS "integration;mlx"
    ENVIRONMENT "MTL_CAPTURE_ENABLED=1"
    SKIP_RETURN_CODE 77
    TIMEOUT 300)
endfunction()

edgellm_add_trace_test(T-M0-02.trace edgellm_mlx_async_probe m0.02-trace.gputrace)
edgellm_add_trace_test(T-M1-08.trace edgellm_m1_mlx_decoder m1.08-trace.gputrace)

edgellm_add_mlx_executable(edgellm_m1_09_native edgellm-m1-09-native
  tests/integration/qwen_generation.cpp)
target_include_directories(edgellm_m1_09_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx/app"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
edgellm_use_json(edgellm_m1_09_native)
target_link_libraries(edgellm_m1_09_native PRIVATE
  edgellm_mlx_driver)
target_compile_definitions(edgellm_m1_09_native PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M1-09.native
  COMMAND edgellm_m1_09_native
    $<TARGET_FILE:edgellm_cli>
    $<TARGET_FILE:edgellm_native_generate>)
set_tests_properties(T-M1-09.native PROPERTIES
  LABELS "integration;mlx"
  TIMEOUT 600)

edgellm_add_mlx_executable(edgellm_m1_10_native edgellm-m1-10-native
  tests/integration/qwen3_generation.cpp)
target_include_directories(edgellm_m1_10_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx/app"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
edgellm_use_json(edgellm_m1_10_native)
target_link_libraries(edgellm_m1_10_native PRIVATE
  edgellm_mlx_driver)
target_compile_definitions(edgellm_m1_10_native PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M1-10.native
  COMMAND edgellm_m1_10_native $<TARGET_FILE:edgellm_native_bench>)
set_tests_properties(T-M1-10.native PROPERTIES
  LABELS "integration;mlx"
  TIMEOUT 600)

add_executable(edgellm_installed_stream_probe
  tests/integration/installed_stream_probe.cpp)
edgellm_configure_cxx(edgellm_installed_stream_probe PRIVATE)
