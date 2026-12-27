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

option(EDGELLM_MLX "Build the Apple MLX probes and enable MLX support for tests" OFF)
option(EDGELLM_CPU_REF "Build the CPU reference backend" OFF)
option(EDGELLM_SERVER "Build the server application" OFF)
option(EDGELLM_TESTS "Build tests and register CTest cases" ON)
option(EDGELLM_DYNAMIC_PLUGINS "Build the dynamic plugin loader" OFF)
option(EDGELLM_BUNDLE_MLX
  "Install the tested libmlx.dylib and mlx.metallib into the prefix" ON)
set(EDGELLM_MLX_ROOT "" CACHE PATH
  "MLX installation prefix; empty uses the Homebrew defaults")

foreach(_inert_option IN ITEMS EDGELLM_CPU_REF EDGELLM_SERVER EDGELLM_DYNAMIC_PLUGINS)
  if(${_inert_option})
    message(WARNING
      "${_inert_option}=ON currently has no effect.")
  endif()
endforeach()

include(GNUInstallDirs)
include(Dependencies)
edgellm_verify_vendored_json()
edgellm_verify_vendored_unicode()

set(EDGELLM_QWEN_LOCK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/manifests"
  CACHE PATH "Checked-in Qwen acquisition locks embedded into the runtime")

include(PortableTargets)
if(EDGELLM_MLX)
  edgellm_find_mlx()
  include(MlxTargets)
endif()

if(EDGELLM_TESTS)
  enable_testing()
  if(EDGELLM_MLX)
    include(tests/Mlx)
    include(tests/PagedKV)
  endif()
  include(tests/Portable)
  include(tests/Installation)
  include(tests/Python)
endif()

include(InstallRules)
