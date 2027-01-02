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

function(edgellm_add_mlx_executable target output_name)
  add_executable(${target} ${ARGN})
  edgellm_configure_cxx(${target} PRIVATE)
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME ${output_name}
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
endfunction()

edgellm_add_mlx_executable(edgellm_mlx edgellm-mlx-smoke
  spikes/mlx/smoke.cpp)
edgellm_add_mlx_executable(edgellm_mlx_ops_probe edgellm-mlx-ops-probe
  spikes/mlx/ops.cpp)
edgellm_add_mlx_executable(edgellm_mlx_async_probe edgellm-mlx-async-probe
  spikes/mlx/async.cpp)
edgellm_add_mlx_executable(edgellm_mlx_memory_probe edgellm-mlx-memory-probe
  spikes/mlx/memory.cpp)

# Built-in MLX registration and the native model loader it binds. This static
# library is the only place an ABI backend may include MLX; core and portable
# targets never depend on it. It builds with tests disabled.
add_library(edgellm_mlx_registration STATIC
  backends/mlx/registration.cpp
  backends/mlx/model/decoder.cpp
  backends/mlx/model/qwen_profile.cpp
  backends/mlx/model/linear.cpp
  backends/mlx/model/attention.cpp
  backends/mlx/model/qwen2.cpp
  backends/mlx/model/weights.cpp
  backends/mlx/runtime/context.cpp
  backends/mlx/runtime/events.cpp
  backends/mlx/runtime/executor.cpp
  backends/mlx/runtime/memory.cpp)
edgellm_configure_cxx(edgellm_mlx_registration PUBLIC)
target_include_directories(edgellm_mlx_registration SYSTEM PRIVATE
  "${EDGELLM_MLX_INCLUDE_DIR}"
  "${EDGELLM_MLX_INCLUDE_DIR}/metal_cpp")
target_include_directories(edgellm_mlx_registration PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx")
edgellm_use_json(edgellm_mlx_registration)
target_link_libraries(edgellm_mlx_registration PUBLIC
  edgellm_core
  "${EDGELLM_MLX_LIBRARY}"
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
  "-framework Accelerate")

# The direct Apple Qwen driver and its dense cache build with tests disabled
# and reuse the decoder sources already owned by edgellm_mlx_registration.
add_library(edgellm_mlx_driver STATIC
  backends/mlx/app/qwen_generation.cpp
  backends/mlx/cache/dense_cache.cpp)
edgellm_configure_cxx(edgellm_mlx_driver PUBLIC)
target_include_directories(edgellm_mlx_driver SYSTEM PRIVATE
  "${EDGELLM_MLX_INCLUDE_DIR}"
  "${EDGELLM_MLX_INCLUDE_DIR}/metal_cpp")
target_include_directories(edgellm_mlx_driver PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref"
  "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli")
edgellm_use_json(edgellm_mlx_driver)
target_link_libraries(edgellm_mlx_driver PUBLIC
  edgellm_mlx_registration
  edgellm_cli_generation)

# Select the direct route only on Apple with MLX enabled.
target_compile_definitions(edgellm_cli PRIVATE EDGELLM_CLI_MLX=1)
target_link_libraries(edgellm_cli PRIVATE edgellm_mlx_driver)
set_target_properties(edgellm_cli PROPERTIES
  INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}"
  INSTALL_RPATH_USE_LINK_PATH FALSE)

# Apple composition: the portable calls plus mlx. Linking the portable
# composition target itself would define register_builtins twice, so the Apple
# target links the same registration libraries instead.
set(EDGELLM_BUILTIN_CALLS
"  if (auto status = register_mock(registry); !status) {
    return status;
  }
  if (auto status = register_cpu_ref(registry); !status) {
    return status;
  }
  if (auto status = register_mlx(registry); !status) {
    return status;
  }")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/common/builtins.cpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/builtins_apple.cpp"
  @ONLY)
add_library(edgellm_builtins_apple STATIC
  "${CMAKE_CURRENT_BINARY_DIR}/generated/builtins_apple.cpp"
  src/runtime/embedding.cpp)
edgellm_configure_cxx(edgellm_builtins_apple PUBLIC)
target_link_libraries(edgellm_builtins_apple PUBLIC
  edgellm_mock
  edgellm_cpu_ref_registration
  edgellm_mlx_registration)
# The Apple CLI resolves the public engine's built-in composition from the
# Apple target only; the portable composition is never linked into it.
target_link_libraries(edgellm_cli PRIVATE edgellm_builtins_apple)

set(_edgellm_paged_kv_kernel_dir "${CMAKE_BINARY_DIR}/paged-kv-kernels")
file(COPY
  "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv/page_write.metal"
  "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv/direct_read.metal"
  DESTINATION "${_edgellm_paged_kv_kernel_dir}")

# Native tools and decoder tests use the same forward pass.
if(EDGELLM_TESTS)
  function(edgellm_add_mlx_decoder target output_name)
    edgellm_add_mlx_executable(${target} ${output_name} ${ARGN}
      backends/mlx/model/decoder.cpp
      backends/mlx/model/linear.cpp
      backends/mlx/model/attention.cpp
      backends/mlx/model/qwen2.cpp
      backends/mlx/model/weights.cpp
      backends/mlx/runtime/context.cpp)
    target_include_directories(${target} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx")
    edgellm_use_json(${target})
    target_compile_definitions(${target} PRIVATE
      EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  endfunction()

  edgellm_add_mlx_decoder(edgellm_native_bench edgellm-native-bench
    backends/mlx/bench/native_bench.cpp)
  edgellm_add_mlx_executable(edgellm_native_generate edgellm-native-generate
    backends/mlx/app/native_generate.cpp)
  target_include_directories(edgellm_native_generate PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli"
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx"
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref")
  edgellm_use_json(edgellm_native_generate)
  target_compile_definitions(edgellm_native_generate PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(edgellm_native_generate PRIVATE edgellm_mlx_driver)
endif()
