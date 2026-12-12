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
  edgellm_add_mlx_decoder(edgellm_native_generate edgellm-native-generate
    backends/mlx/app/native_generate.cpp
    backends/mlx/cache/dense_cache.cpp)
endif()
