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

include(GenerateQwenLocks)
edgellm_generate_qwen_locks(_edgellm_qwen_locks_source)

add_library(edgellm_core STATIC
  ${_edgellm_qwen_locks_source}
  src/runtime/version.cpp
  src/runtime/queue.cpp
  src/runtime/request_table.cpp
  src/runtime/engine.cpp
  src/execution/registry.cpp
  src/execution/cpp_adapter.cpp
  src/execution/capabilities.cpp
  src/execution/completion.cpp
  src/execution/device_worker.cpp
  src/execution/descriptors.cpp
  src/execution/memory_report.cpp
  src/execution/plan.cpp
  src/execution/reservation.cpp
  src/model/json.cpp
  src/model/sha256.cpp
  src/model/canonical_json.cpp
  src/model/spec.cpp
  src/model/registry.cpp
  src/model/local_recipe.cpp
  src/state/sequence_cursor.cpp
  src/state/sequence_state.cpp
  src/state/allocator.cpp
  src/state/budget_governor.cpp
  src/state/ledger.cpp
  src/weights/manifest.cpp
  src/weights/safetensors.cpp
  src/weights/weight_manifest.cpp
  src/weights/loader.cpp
  src/sampling/reference.cpp
  src/tokenizer/adapter.cpp
  src/tokenizer/stream_decoder.cpp
  src/tokenizer/unicode_nfc.cpp
  src/tokenizer/qwen.cpp)
edgellm_configure_cxx(edgellm_core PUBLIC)
target_include_directories(edgellm_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
  "$<INSTALL_INTERFACE:include>")
# Private: the core guards backend thunks through the shared ABI helper.
# Handle-table headers stay backend-only.
target_include_directories(edgellm_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/unicode_nfc")
edgellm_use_json(edgellm_core)
# The installed core resolves the built-in portable composition (mock and
# cpu_ref registration) through one supported link target. Build-tree targets
# never see this interface; they link the registration libraries explicitly.
target_link_libraries(edgellm_core PUBLIC
  Threads::Threads
  "$<INSTALL_INTERFACE:EdgeLLM::_builtins_portable>")
set_target_properties(edgellm_core PROPERTIES EXPORT_NAME core)

# Integrity hashing runs over multi-hundred-megabyte shards during debug tests;
# optimize only the SHA-256 translation unit so debug builds remain usable.
set_source_files_properties(src/model/sha256.cpp PROPERTIES
  COMPILE_OPTIONS "$<$<CONFIG:Debug>:-O2>")

add_library(edgellm_mock STATIC
  backends/mock/registration.cpp
  backends/mock/clock.cpp
  backends/mock/executor.cpp
  backends/mock/faults.cpp
  backends/mock/memory.cpp)
edgellm_configure_cxx(edgellm_mock PUBLIC)
target_include_directories(edgellm_mock PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_link_libraries(edgellm_mock PUBLIC edgellm_core)
set_target_properties(edgellm_mock PROPERTIES EXPORT_NAME _mock)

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
set_target_properties(edgellm_cpu_ref PROPERTIES EXPORT_NAME _cpu_ref)

# Explicit built-in registration. These libraries build even when tests are
# disabled; no static constructor and no dynamic loader decides availability.
add_library(edgellm_cpu_ref_registration STATIC
  backends/cpu_ref/registration.cpp)
edgellm_configure_cxx(edgellm_cpu_ref_registration PUBLIC)
target_include_directories(edgellm_cpu_ref_registration PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_link_libraries(edgellm_cpu_ref_registration PUBLIC
  edgellm_core
  edgellm_cpu_ref)
set_target_properties(edgellm_cpu_ref_registration PROPERTIES
  EXPORT_NAME _cpu_ref_registration)

# The portable composition registers mock then cpu_ref. The Apple composition
# in MlxTargets.cmake appends mlx; both are generated from one template.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(EDGELLM_BUILTIN_CALLS
"  if (auto status = register_mock(registry); !status) {
    return status;
  }
  if (auto status = register_cpu_ref(registry); !status) {
    return status;
  }")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/common/builtins.cpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/builtins_portable.cpp"
  @ONLY)
add_library(edgellm_builtins_portable STATIC
  "${CMAKE_CURRENT_BINARY_DIR}/generated/builtins_portable.cpp"
  src/runtime/embedding.cpp)
edgellm_configure_cxx(edgellm_builtins_portable PUBLIC)
target_link_libraries(edgellm_builtins_portable PUBLIC
  edgellm_mock
  edgellm_cpu_ref_registration)
set_target_properties(edgellm_builtins_portable PROPERTIES
  EXPORT_NAME _builtins_portable)

# Shared tiny/Qwen rendering and stop handling. The Apple driver links this
# library so both routes publish IDs and text through one implementation.
add_library(edgellm_cli_generation STATIC
  apps/cli/generation.cpp
  apps/cli/engine_generation.cpp)
edgellm_configure_cxx(edgellm_cli_generation PUBLIC)
target_include_directories(edgellm_cli_generation PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli")
target_link_libraries(edgellm_cli_generation PUBLIC
  edgellm_core
  edgellm_cpu_ref)

add_executable(edgellm_cli apps/cli/main.cpp)
edgellm_configure_cxx(edgellm_cli PRIVATE)
set_target_properties(edgellm_cli PROPERTIES OUTPUT_NAME edgellm)
# The tiny generation route runs through the public engine, so the CLI links
# exactly one built-in composition: portable on Linux (and MLX-disabled
# builds), the Apple composition added in MlxTargets when MLX is enabled.
if(EDGELLM_MLX)
  target_link_libraries(edgellm_cli PRIVATE edgellm_cli_generation)
else()
  target_link_libraries(edgellm_cli PRIVATE
    edgellm_builtins_portable
    edgellm_cli_generation)
endif()
edgellm_use_json(edgellm_cli)
