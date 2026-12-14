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

# Platform invariants and shared compile options for every EdgeLLM target.

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _edgellm_processor)
if(_edgellm_processor MATCHES "^(arm64|aarch64)$")
  set(_edgellm_arch arm64)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND _edgellm_processor MATCHES "^(x86_64|amd64)$")
  set(_edgellm_arch x86_64)
else()
  message(FATAL_ERROR
    "EdgeLLM supports ARM64 and Linux x86_64. "
    "Unsupported target: ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# Native presets select build settings and must agree with the actual toolchain.
if(DEFINED EDGELLM_PRESET_TARGET AND
    NOT EDGELLM_PRESET_TARGET STREQUAL "${CMAKE_SYSTEM_NAME}-${_edgellm_arch}")
  message(FATAL_ERROR
    "Preset requires ${EDGELLM_PRESET_TARGET}, but the toolchain targets "
    "${CMAKE_SYSTEM_NAME}-${_edgellm_arch}")
endif()

function(edgellm_apply_warnings target)
  if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${target} PRIVATE
      -Wall
      -Wextra
      -Wpedantic
      -Werror)
  endif()
endfunction()

function(edgellm_configure_cxx target visibility)
  target_compile_features(${target} ${visibility} cxx_std_20)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  edgellm_apply_warnings(${target})
endfunction()
