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

# T-M2-06 installed relocatable embedding package.
#
# Installs the built tree into an empty prefix A, renames it to a path B that
# contains a space, then configures and builds an external find_package
# consumer from a clean directory using only B. User and system package
# registries are disabled and any ambient EdgeLLM_DIR/CMAKE_PREFIX_PATH is
# cleared. The consumer must resolve EdgeLLM inside B, compile and link with
# no manual include or library flags, and run from an unrelated directory.
#
# The test also inspects the installed package metadata and imported targets,
# rejects producer paths, A, Homebrew, MLX and Python, and includes a negative
# control that hides B's config file and requires a fresh configure to fail
# with the missing-package error.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_SOURCE_DIR)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "install_consumer: ${_var} must be defined")
  endif()
endforeach()

if(NOT DEFINED EDGELLM_INSTALL_LIBDIR OR "${EDGELLM_INSTALL_LIBDIR}" STREQUAL "")
  set(EDGELLM_INSTALL_LIBDIR "lib")
endif()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "install_consumer: refusing to remove an empty or root dir "
    "(prefix=${EDGELLM_PREFIX_DIR}, work=${EDGELLM_WORK_DIR})")
endif()

find_program(_EDGELLM_NINJA NAMES ninja)
set(_ninja_args)
if(_EDGELLM_NINJA)
  set(_ninja_args -G Ninja)
endif()
set(_compiler_args)
if(DEFINED EDGELLM_CXX_COMPILER AND NOT "${EDGELLM_CXX_COMPILER}" STREQUAL "")
  set(_compiler_args "-DCMAKE_CXX_COMPILER=${EDGELLM_CXX_COMPILER}")
endif()
set(_build_type_args)
if(NOT "${EDGELLM_CONFIG}" STREQUAL "")
  set(_build_type_args "-DCMAKE_BUILD_TYPE=${EDGELLM_CONFIG}")
endif()
# Sanitizer-instrumented producer archives require matching consumer build and
# link flags; they stay test-side and are never installed target metadata.
set(_sanitizer_args)
if(DEFINED EDGELLM_CXX_FLAGS AND NOT "${EDGELLM_CXX_FLAGS}" STREQUAL "")
  set(_sanitizer_args "-DCMAKE_CXX_FLAGS=${EDGELLM_CXX_FLAGS}")
endif()
if(DEFINED EDGELLM_EXE_LINKER_FLAGS
    AND NOT "${EDGELLM_EXE_LINKER_FLAGS}" STREQUAL "")
  list(APPEND _sanitizer_args
    "-DCMAKE_EXE_LINKER_FLAGS=${EDGELLM_EXE_LINKER_FLAGS}")
endif()

# Clears every ambient way a package could resolve outside B or drag in the
# tooling environment.
set(_clean_env
  "${EDGELLM_CMAKE}" -E env
  --unset=EdgeLLM_DIR
  --unset=CMAKE_PREFIX_PATH
  --unset=PYTHONPATH
  --unset=PYTHONHOME
  --unset=VIRTUAL_ENV
  --unset=DYLD_LIBRARY_PATH
  --unset=DYLD_FRAMEWORK_PATH
  --unset=DYLD_FALLBACK_LIBRARY_PATH
  --unset=DYLD_INSERT_LIBRARIES
  --unset=LD_LIBRARY_PATH)

function(install_consumer_configure source_dir build_dir prefix out_result)
  execute_process(
    COMMAND ${_clean_env} "${EDGELLM_CMAKE}"
      -S "${source_dir}" -B "${build_dir}"
      ${_ninja_args} ${_compiler_args} ${_build_type_args}
      ${_sanitizer_args}
      "-DCMAKE_PREFIX_PATH=${prefix}"
      -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
      -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
      -DCMAKE_FIND_USE_INSTALL_PREFIX=OFF
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err)
  set(${out_result} "${_rc}" PARENT_SCOPE)
  set(${out_result}_OUTPUT "${_out}" PARENT_SCOPE)
  set(${out_result}_ERROR "${_err}" PARENT_SCOPE)
endfunction()

function(assert_missing_package_error output error label)
  string(FIND "${output}\n${error}"
    "Could not find a package configuration file provided by \"EdgeLLM\""
    _pos)
  if(_pos EQUAL -1)
    message(FATAL_ERROR
      "${label}: configure failed for the wrong reason; expected the "
      "missing EdgeLLM package configuration error\n"
      "stdout:\n${output}\nstderr:\n${error}")
  endif()
endfunction()

function(assert_under_prefix path label prefix)
  if("${path}" STREQUAL "")
    message(FATAL_ERROR "${label}: empty path")
  endif()
  if(NOT EXISTS "${path}")
    message(FATAL_ERROR "${label}: imported path does not exist: ${path}")
  endif()
  file(REAL_PATH "${path}" _real_path)
  file(REAL_PATH "${prefix}" _real_prefix)
  string(FIND "${_real_path}" "${_real_prefix}/" _pos)
  if(NOT _pos EQUAL 0)
    message(FATAL_ERROR
      "${label}: path ${path} resolves outside the relocated prefix "
      "${prefix}: ${_real_path}")
  endif()
endfunction()

function(assert_output_contains output label)
  foreach(_needle IN LISTS ARGN)
    string(FIND "${output}" "${_needle}" _pos)
    if(_pos EQUAL -1)
      message(FATAL_ERROR
        "${label}: output missing '${_needle}'\nstdout:\n${output}")
    endif()
  endforeach()
endfunction()

function(check_portable_links binary label)
  if(APPLE)
    execute_process(
      COMMAND /usr/bin/otool -L "${binary}"
      RESULT_VARIABLE _rc
      OUTPUT_VARIABLE _links
      ERROR_VARIABLE _err)
  else()
    execute_process(
      COMMAND ldd "${binary}"
      RESULT_VARIABLE _rc
      OUTPUT_VARIABLE _links
      ERROR_VARIABLE _err)
  endif()
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "cannot inspect linkage of ${label}: ${_err}")
  endif()
  foreach(_pattern IN ITEMS "[Ll]ibmlx|/mlx" "[Mm]etal" "[Aa]ccelerate" "[Pp]ython")
    if(_links MATCHES "${_pattern}")
      message(FATAL_ERROR
        "portable ${label} links a forbidden runtime (${_pattern}):\n${_links}")
    endif()
  endforeach()
endfunction()

# ---------------------------------------------------------------------------
# 1. Install into A, then relocate to B with a space in the path.
# ---------------------------------------------------------------------------
file(REMOVE_RECURSE "${EDGELLM_PREFIX_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_PREFIX_DIR}")
file(REMOVE_RECURSE "${EDGELLM_WORK_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}")

if(NOT EXISTS "${EDGELLM_BUILD_DIR}")
  message(FATAL_ERROR "build directory missing: ${EDGELLM_BUILD_DIR}")
endif()

set(_install_cmd
  "${EDGELLM_CMAKE}" --install "${EDGELLM_BUILD_DIR}"
  --prefix "${EDGELLM_PREFIX_DIR}")
if(NOT "${EDGELLM_CONFIG}" STREQUAL "")
  list(APPEND _install_cmd --config "${EDGELLM_CONFIG}")
endif()
execute_process(
  COMMAND ${_install_cmd}
  RESULT_VARIABLE _install_rc
  OUTPUT_VARIABLE _install_out
  ERROR_VARIABLE _install_err)
if(NOT _install_rc EQUAL 0)
  message(FATAL_ERROR
    "install failed (${_install_rc})\n${_install_out}\n${_install_err}")
endif()

set(_relocated "${EDGELLM_PREFIX_DIR} relocated")
file(REMOVE_RECURSE "${_relocated}")
file(RENAME "${EDGELLM_PREFIX_DIR}" "${_relocated}")
if(NOT IS_DIRECTORY "${_relocated}")
  message(FATAL_ERROR "relocation failed: ${_relocated}")
endif()

# ---------------------------------------------------------------------------
# 2. Stage the consumer and the tiny fixture outside the project tree.
# ---------------------------------------------------------------------------
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/consumer")
file(COPY "${EDGELLM_SOURCE_DIR}/tests/fixtures/consumer/"
  DESTINATION "${EDGELLM_WORK_DIR}/consumer")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/example")
file(COPY "${EDGELLM_SOURCE_DIR}/examples/embedded/"
  DESTINATION "${EDGELLM_WORK_DIR}/example")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/tiny-gqa")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/"
  DESTINATION "${EDGELLM_WORK_DIR}/tiny-gqa")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/empty-path")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/run")

# ---------------------------------------------------------------------------
# 3. Configure and build the consumer using only B.
# ---------------------------------------------------------------------------
set(_consumer_src "${EDGELLM_WORK_DIR}/consumer")
set(_consumer_build "${EDGELLM_WORK_DIR}/consumer-build")
install_consumer_configure("${_consumer_src}" "${_consumer_build}"
  "${_relocated}" _consumer_cfg)
if(NOT _consumer_cfg EQUAL 0)
  message(FATAL_ERROR
    "consumer configure failed (${_consumer_cfg})\n"
    "stdout:\n${_consumer_cfg_OUTPUT}\nstderr:\n${_consumer_cfg_ERROR}")
endif()

# The resolved package directory must come from B, not a registry or cache.
file(STRINGS "${_consumer_build}/CMakeCache.txt" _edge_dir_lines
  REGEX "^EdgeLLM_DIR:")
if(NOT _edge_dir_lines)
  message(FATAL_ERROR "consumer cache has no EdgeLLM_DIR entry")
endif()
list(GET _edge_dir_lines 0 _edge_dir_line)
string(REGEX REPLACE "^EdgeLLM_DIR:[^=]*=" "" _edge_dir "${_edge_dir_line}")
file(REAL_PATH "${_edge_dir}" _real_edge_dir)
file(REAL_PATH "${_relocated}" _real_relocated)
string(FIND "${_real_edge_dir}" "${_real_relocated}/" _edge_pos)
if(NOT _edge_pos EQUAL 0)
  message(FATAL_ERROR
    "consumer resolved EdgeLLM_DIR outside the relocated prefix: "
    "${_edge_dir} (prefix ${_relocated})")
endif()

execute_process(
  COMMAND ${_clean_env} "${EDGELLM_CMAKE}" --build "${_consumer_build}"
    --config "${EDGELLM_CONFIG}"
  RESULT_VARIABLE _consumer_build_rc
  OUTPUT_VARIABLE _consumer_build_out
  ERROR_VARIABLE _consumer_build_err)
if(NOT _consumer_build_rc EQUAL 0)
  message(FATAL_ERROR
    "consumer build failed (${_consumer_build_rc})\n"
    "stdout:\n${_consumer_build_out}\nstderr:\n${_consumer_build_err}")
endif()

set(_consumer_exe "${_consumer_build}/consumer")
if(NOT EXISTS "${_consumer_exe}")
  message(FATAL_ERROR "consumer executable missing: ${_consumer_exe}")
endif()

# Run from an unrelated directory with PATH pointing at an empty directory.
execute_process(
  COMMAND ${_clean_env}
    "PATH=${EDGELLM_WORK_DIR}/empty-path"
    "${_consumer_exe}" "${EDGELLM_WORK_DIR}/tiny-gqa"
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}/run"
  RESULT_VARIABLE _consumer_rc
  OUTPUT_VARIABLE _consumer_out
  ERROR_VARIABLE _consumer_err)
if(NOT _consumer_rc EQUAL 0)
  message(FATAL_ERROR
    "consumer failed (${_consumer_rc}) from ${EDGELLM_WORK_DIR}/run\n"
    "stdout:\n${_consumer_out}\nstderr:\n${_consumer_err}")
endif()
if(NOT _consumer_out MATCHES "version=[^\r\n]+")
  message(FATAL_ERROR
    "consumer produced no nonempty version_string() result:\n${_consumer_out}")
endif()
assert_output_contains("${_consumer_out}" "consumer"
  "backend=cpu_ref"
  "lock=tiny-gqa"
  "kv=fp32"
  "limits=64/64/1"
  "tokens=153,237"
  "positions=3,4"
  "terminal=max_tokens count=1"
  "drain=ok")

# Portable linkage: no accelerator or Python runtime.
check_portable_links("${_consumer_exe}" "consumer")

# ---------------------------------------------------------------------------
# 3b. The standalone embedding example: normal polling, cancellation and
#     checked drain, built and run from the relocated prefix.
# ---------------------------------------------------------------------------
set(_example_src "${EDGELLM_WORK_DIR}/example")
set(_example_build "${EDGELLM_WORK_DIR}/example-build")
install_consumer_configure("${_example_src}" "${_example_build}"
  "${_relocated}" _example_cfg)
if(NOT _example_cfg EQUAL 0)
  message(FATAL_ERROR
    "example configure failed (${_example_cfg})\n"
    "stdout:\n${_example_cfg_OUTPUT}\nstderr:\n${_example_cfg_ERROR}")
endif()
execute_process(
  COMMAND ${_clean_env} "${EDGELLM_CMAKE}" --build "${_example_build}"
    --config "${EDGELLM_CONFIG}"
  RESULT_VARIABLE _example_build_rc
  OUTPUT_VARIABLE _example_build_out
  ERROR_VARIABLE _example_build_err)
if(NOT _example_build_rc EQUAL 0)
  message(FATAL_ERROR
    "example build failed (${_example_build_rc})\n"
    "stdout:\n${_example_build_out}\nstderr:\n${_example_build_err}")
endif()
set(_example_exe "${_example_build}/embedded_example")
if(NOT EXISTS "${_example_exe}")
  message(FATAL_ERROR "example executable missing: ${_example_exe}")
endif()

execute_process(
  COMMAND ${_clean_env}
    "PATH=${EDGELLM_WORK_DIR}/empty-path"
    "${_example_exe}" --model "${EDGELLM_WORK_DIR}/tiny-gqa"
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}/run"
  RESULT_VARIABLE _example_rc
  OUTPUT_VARIABLE _example_out
  ERROR_VARIABLE _example_err)
if(NOT _example_rc EQUAL 0)
  message(FATAL_ERROR
    "example failed (${_example_rc})\n"
    "stdout:\n${_example_out}\nstderr:\n${_example_err}")
endif()
assert_output_contains("${_example_out}" "example"
  "backend=cpu_ref"
  "tokens=153,237"
  "terminal=max_tokens count=1"
  "drain=ok")

execute_process(
  COMMAND ${_clean_env}
    "PATH=${EDGELLM_WORK_DIR}/empty-path"
    "${_example_exe}" --model "${EDGELLM_WORK_DIR}/tiny-gqa" --cancel
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}/run"
  RESULT_VARIABLE _cancel_rc
  OUTPUT_VARIABLE _cancel_out
  ERROR_VARIABLE _cancel_err
  TIMEOUT 60)
if(NOT _cancel_rc EQUAL 0)
  message(FATAL_ERROR
    "example cancel mode failed (${_cancel_rc})\n"
    "stdout:\n${_cancel_out}\nstderr:\n${_cancel_err}")
endif()
assert_output_contains("${_cancel_out}" "example cancel"
  "cancel=requested id="
  "terminal=cancelled count=1"
  "drain=ok")
check_portable_links("${_example_exe}" "example")

# ---------------------------------------------------------------------------
# 4. Inspect installed package metadata and imported targets.
# ---------------------------------------------------------------------------
set(_cmake_dir "${_relocated}/${EDGELLM_INSTALL_LIBDIR}/cmake/EdgeLLM")
foreach(_required IN ITEMS EdgeLLMConfig.cmake EdgeLLMTargets.cmake)
  if(NOT EXISTS "${_cmake_dir}/${_required}")
    message(FATAL_ERROR "installed package file missing: ${_cmake_dir}/${_required}")
  endif()
endforeach()
file(GLOB _config_files "${_cmake_dir}/*.cmake")
foreach(_file IN LISTS _config_files)
  file(READ "${_file}" _text)
  foreach(_forbidden IN ITEMS
      "${EDGELLM_BUILD_DIR}"
      "${EDGELLM_SOURCE_DIR}"
      "${EDGELLM_PREFIX_DIR}"
      "/opt/homebrew"
      "/usr/local/opt/mlx")
    string(FIND "${_text}" "${_forbidden}" _pos)
    if(NOT _pos EQUAL -1)
      message(FATAL_ERROR
        "${_file} references forbidden path '${_forbidden}'")
    endif()
  endforeach()
  if(_text MATCHES "[Mm][Ll][Xx]")
    message(FATAL_ERROR "${_file} references MLX")
  endif()
  if(_text MATCHES "[Pp]ython")
    message(FATAL_ERROR "${_file} references Python")
  endif()
  if(_text MATCHES "[Mm]etal|[Aa]ccelerate")
    message(FATAL_ERROR "${_file} references an Apple accelerator framework")
  endif()
endforeach()

set(_probe_src "${EDGELLM_WORK_DIR}/import-probe")
set(_probe_build "${EDGELLM_WORK_DIR}/import-probe-build")
file(MAKE_DIRECTORY "${_probe_src}")
file(WRITE "${_probe_src}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.25)
project(import_probe LANGUAGES CXX)
find_package(EdgeLLM CONFIG REQUIRED)
set(_records "")
file(STRINGS "${EdgeLLM_DIR}/EdgeLLMTargets.cmake" _lines
  REGEX "^add_library\\(EdgeLLM::")
foreach(_line IN LISTS _lines)
  string(REGEX REPLACE "^add_library\\(([^ ]+).*" "\\1" _name "${_line}")
  string(APPEND _records "TARGET|${_name}\n")
  foreach(_prop IN ITEMS IMPORTED_LOCATION
      INTERFACE_INCLUDE_DIRECTORIES INTERFACE_COMPILE_FEATURES
      INTERFACE_LINK_LIBRARIES)
    get_target_property(_value ${_name} ${_prop})
    if(NOT "${_value}" STREQUAL "_value-NOTFOUND")
      foreach(_item IN LISTS _value)
        if(_prop STREQUAL "INTERFACE_INCLUDE_DIRECTORIES")
          string(APPEND _records "INCLUDE|${_name}|${_item}\n")
        elseif(_prop STREQUAL "INTERFACE_COMPILE_FEATURES")
          string(APPEND _records "FEATURE|${_name}|${_item}\n")
        elseif(_prop STREQUAL "INTERFACE_LINK_LIBRARIES")
          string(APPEND _records "LINK|${_name}|${_item}\n")
        else()
          string(APPEND _records "LOCATION|${_name}|${_item}\n")
        endif()
      endforeach()
    endif()
  endforeach()
  get_target_property(_configs ${_name} IMPORTED_CONFIGURATIONS)
  if(_configs)
    foreach(_cfg IN LISTS _configs)
      get_target_property(_value ${_name} IMPORTED_LOCATION_${_cfg})
      if(_value)
        string(APPEND _records "LOCATION|${_name}|${_value}\n")
      endif()
    endforeach()
  endif()
endforeach()
file(WRITE "${CMAKE_BINARY_DIR}/imports.txt" "${_records}")
]=])

install_consumer_configure("${_probe_src}" "${_probe_build}"
  "${_relocated}" _probe_cfg)
if(NOT _probe_cfg EQUAL 0)
  message(FATAL_ERROR
    "import probe configure failed (${_probe_cfg})\n"
    "stdout:\n${_probe_cfg_OUTPUT}\nstderr:\n${_probe_cfg_ERROR}")
endif()
file(STRINGS "${_probe_build}/imports.txt" _records)
set(_targets_seen "")
set(_locations_seen 0)
set(_includes_seen 0)
set(_core_features "")
foreach(_record IN LISTS _records)
  if(_record MATCHES "^TARGET\\|(.+)$")
    list(APPEND _targets_seen "${CMAKE_MATCH_1}")
  elseif(_record MATCHES "^LOCATION\\|([^|]+)\\|(.+)$")
    assert_under_prefix("${CMAKE_MATCH_2}" "imported archive ${CMAKE_MATCH_1}"
      "${_relocated}")
    math(EXPR _locations_seen "${_locations_seen} + 1")
  elseif(_record MATCHES "^INCLUDE\\|([^|]+)\\|(.+)$")
    assert_under_prefix("${CMAKE_MATCH_2}" "imported include ${CMAKE_MATCH_1}"
      "${_relocated}")
    math(EXPR _includes_seen "${_includes_seen} + 1")
  elseif(_record MATCHES "^LINK\\|([^|]+)\\|(.+)$")
    set(_item "${CMAKE_MATCH_2}")
    if(_item MATCHES "[Mm][Ll][Xx]|[Pp]ython|[Mm]etal|[Aa]ccelerate")
      message(FATAL_ERROR
        "imported target ${CMAKE_MATCH_1} links a forbidden dependency: ${_item}")
    endif()
    if(_item MATCHES "^/")
      assert_under_prefix("${_item}" "imported link path ${CMAKE_MATCH_1}"
        "${_relocated}")
    endif()
  elseif(_record MATCHES "^FEATURE\\|([^|]+)\\|(.+)$")
    if(CMAKE_MATCH_1 STREQUAL "EdgeLLM::core")
      list(APPEND _core_features "${CMAKE_MATCH_2}")
    endif()
  endif()
endforeach()

list(FIND _targets_seen "EdgeLLM::core" _core_pos)
if(_core_pos EQUAL -1)
  message(FATAL_ERROR
    "installed package does not export EdgeLLM::core (saw: ${_targets_seen})")
endif()
if(_locations_seen EQUAL 0)
  message(FATAL_ERROR "installed package exports no imported archive location")
endif()
if(_includes_seen EQUAL 0)
  message(FATAL_ERROR "installed package exports no include directory")
endif()

# ---------------------------------------------------------------------------
# 5. Negative control: hide B's config and require a fresh configure to fail
#    with the missing-package error; restore the file before exiting.
# ---------------------------------------------------------------------------
set(_config_file "${_cmake_dir}/EdgeLLMConfig.cmake")
set(_hidden_config "${_config_file}.hidden")
file(RENAME "${_config_file}" "${_hidden_config}")
set(_hidden_build "${EDGELLM_WORK_DIR}/hidden-build")
install_consumer_configure("${_consumer_src}" "${_hidden_build}"
  "${_relocated}" _hidden_cfg)
file(RENAME "${_hidden_config}" "${_config_file}")
if(_hidden_cfg EQUAL 0)
  message(FATAL_ERROR
    "hide-config negative control failed: configure succeeded without "
    "${_config_file}")
endif()
assert_missing_package_error("${_hidden_cfg_OUTPUT}" "${_hidden_cfg_ERROR}"
  "hide-config negative control")

message(STATUS
  "T-M2-06 installed consumer passed (prefix=${_relocated}, "
  "targets=${_targets_seen})")
