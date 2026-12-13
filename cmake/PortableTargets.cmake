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

find_package(Threads REQUIRED)

add_library(edgellm_core STATIC
  src/runtime/version.cpp
  src/runtime/queue.cpp
  src/runtime/request_table.cpp
  src/runtime/engine.cpp
  src/execution/registry.cpp
  src/execution/cpp_adapter.cpp
  src/execution/capabilities.cpp
  src/execution/descriptors.cpp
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
edgellm_configure_cxx(edgellm_core PUBLIC)
target_include_directories(edgellm_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
  "$<INSTALL_INTERFACE:include>")
# Private: the core guards backend thunks through the shared ABI helper.
# Handle-table headers stay backend-only.
target_include_directories(edgellm_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
edgellm_use_json(edgellm_core)
target_link_libraries(edgellm_core PUBLIC Threads::Threads)

add_library(edgellm_mock STATIC backends/mock/registration.cpp)
edgellm_configure_cxx(edgellm_mock PUBLIC)
target_link_libraries(edgellm_mock PUBLIC edgellm_core)

# The installed CLI always uses the reference decoder for tiny-gqa.
add_library(edgellm_cpu_ref STATIC
  backends/cpu_ref/tensor.cpp
  backends/cpu_ref/ops.cpp
  backends/cpu_ref/decoder.cpp
  backends/cpu_ref/load_tiny.cpp)
edgellm_configure_cxx(edgellm_cpu_ref PUBLIC)
target_link_libraries(edgellm_cpu_ref PUBLIC edgellm_core)
target_include_directories(edgellm_cpu_ref PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref>")
edgellm_use_json(edgellm_cpu_ref)

add_executable(edgellm_cli apps/cli/main.cpp apps/cli/generation.cpp)
edgellm_configure_cxx(edgellm_cli PRIVATE)
set_target_properties(edgellm_cli PROPERTIES OUTPUT_NAME edgellm)
target_link_libraries(edgellm_cli PRIVATE edgellm_mock edgellm_cpu_ref)
edgellm_use_json(edgellm_cli)
