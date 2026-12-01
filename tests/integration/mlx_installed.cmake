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

# T-M0-02 installed MLX probe.
#
# Installs the already-built tree into an empty temporary prefix outside the
# build tree, runs the installed M0.02 operator probe from an unrelated working
# directory with Python and loader overrides cleared, verifies the operator
# matrix and the custom Metal kernel, and proves the bundled libmlx.dylib plus
# mlx.metallib are the ones used.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_BUNDLE_MLX
    EDGELLM_MLX_LIBRARY_SHA256
    EDGELLM_MLX_METALLIB_SHA256)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "mlx_installed: ${_var} must be defined")
  endif()
endforeach()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "mlx_installed: refusing to remove an empty or root prefix/work dir "
    "(prefix=${EDGELLM_PREFIX_DIR}, work=${EDGELLM_WORK_DIR})")
endif()

set(_probe "${EDGELLM_PREFIX_DIR}/bin/edgellm-mlx-ops-probe")
set(_libdir "${EDGELLM_PREFIX_DIR}/lib")
set(_env
  "${EDGELLM_CMAKE}" -E env
  --unset=PYTHONPATH
  --unset=PYTHONHOME
  --unset=VIRTUAL_ENV
  --unset=DYLD_LIBRARY_PATH
  --unset=DYLD_FRAMEWORK_PATH
  --unset=DYLD_FALLBACK_LIBRARY_PATH
  --unset=DYLD_INSERT_LIBRARIES
  --unset=LD_LIBRARY_PATH
  --unset=CMAKE_PREFIX_PATH)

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
if(NOT EXISTS "${_probe}")
  message(FATAL_ERROR
    "installed M0.02 probe missing after install: ${_probe}\n"
    "install output:\n${_install_out}")
endif()

execute_process(
  COMMAND ${_env} DYLD_PRINT_LIBRARIES=1 "${_probe}"
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _probe_rc
  OUTPUT_VARIABLE _probe_out
  ERROR_VARIABLE _probe_err)
if(NOT _probe_rc EQUAL 0)
  message(FATAL_ERROR
    "installed M0.02 probe failed (${_probe_rc}) from ${EDGELLM_WORK_DIR}\n"
    "stdout:\n${_probe_out}\nstderr:\n${_probe_err}")
endif()
foreach(_needle IN ITEMS
    "probe=mlx-m0.02"
    "device=gpu"
    "numeric_fail=0"
    "numeric_required_pass=1"
    "custom_kernel_ok=1"
    "custom_kernel_result=[3, 5, 7]")
  string(FIND "${_probe_out}" "${_needle}" _pos)
  if(_pos EQUAL -1)
    message(FATAL_ERROR
      "installed M0.02 probe output missing '${_needle}'\n"
      "stdout:\n${_probe_out}\nstderr:\n${_probe_err}")
  endif()
endforeach()

if(EDGELLM_BUNDLE_MLX)
  foreach(_artifact IN ITEMS
      "${_libdir}/libmlx.dylib"
      "${_libdir}/mlx.metallib")
    if(NOT EXISTS "${_artifact}")
      message(FATAL_ERROR "installed MLX artifact missing: ${_artifact}")
    endif()
  endforeach()

  if(NOT "${EDGELLM_MLX_LIBRARY_SHA256}" STREQUAL "")
    file(SHA256 "${_libdir}/libmlx.dylib" _installed_library_sha)
    if(NOT _installed_library_sha STREQUAL "${EDGELLM_MLX_LIBRARY_SHA256}")
      message(FATAL_ERROR
        "installed libmlx.dylib sha256 ${_installed_library_sha} does not "
        "match the tested ${EDGELLM_MLX_LIBRARY_SHA256}")
    endif()
  endif()
  if(NOT "${EDGELLM_MLX_METALLIB_SHA256}" STREQUAL "")
    file(SHA256 "${_libdir}/mlx.metallib" _installed_metallib_sha)
    if(NOT _installed_metallib_sha STREQUAL "${EDGELLM_MLX_METALLIB_SHA256}")
      message(FATAL_ERROR
        "installed mlx.metallib sha256 ${_installed_metallib_sha} does not "
        "match the tested ${EDGELLM_MLX_METALLIB_SHA256}")
    endif()
  endif()

  file(REAL_PATH "${_libdir}/libmlx.dylib" _real_mlx_library)
  string(FIND "${_probe_out}${_probe_err}" "${_libdir}/libmlx.dylib"
    _loaded_pos)
  if(_loaded_pos EQUAL -1)
    string(FIND "${_probe_out}${_probe_err}" "${_real_mlx_library}"
      _loaded_real_pos)
  else()
    set(_loaded_real_pos 0)
  endif()
  if(_loaded_pos EQUAL -1 AND _loaded_real_pos EQUAL -1)
    string(REPLACE "\n" ";" _dyld_lines "${_probe_err}")
    list(FILTER _dyld_lines INCLUDE REGEX "libmlx\\.dylib")
    string(REPLACE ";" "\n" _dyld_mlx "${_dyld_lines}")
    message(FATAL_ERROR
      "installed M0.02 probe did not load ${_libdir}/libmlx.dylib\n"
      "libmlx lines from DYLD_PRINT_LIBRARIES:\n${_dyld_mlx}\n"
      "stdout:\n${_probe_out}")
  endif()

  # Negative control: the installed probe performs a float matmul, which uses
  # MLX's built-in kernels from the metallib colocated with libmlx.dylib.
  # Removing the installed metallib must make the probe fail.
  set(_installed_metallib "${_libdir}/mlx.metallib")
  set(_stashed_metallib "${_installed_metallib}.negative-control")
  file(RENAME "${_installed_metallib}" "${_stashed_metallib}")
  execute_process(
    COMMAND ${_env} "${_probe}"
    WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
    RESULT_VARIABLE _negative_rc
    OUTPUT_VARIABLE _negative_out
    ERROR_VARIABLE _negative_err)
  file(RENAME "${_stashed_metallib}" "${_installed_metallib}")
  if("${_negative_rc}" STREQUAL "0")
    message(FATAL_ERROR
      "metallib negative control failed: the M0.02 probe succeeded after "
      "removing ${_installed_metallib}, so a passing run does not prove the "
      "installed metallib was used\nstdout:\n${_negative_out}")
  endif()
  string(TOLOWER "${_negative_err}" _negative_err_lower)
  string(FIND "${_negative_err_lower}" "metallib" _negative_metallib_pos)
  if(_negative_metallib_pos EQUAL -1)
    message(FATAL_ERROR
      "metallib negative control failed for an unexpected reason; expected a "
      "metallib load error (exit ${_negative_rc})\n"
      "stderr:\n${_negative_err}")
  endif()
  message(STATUS "metallib negative control passed (exit ${_negative_rc})")
endif()

if(APPLE)
  execute_process(
    COMMAND /usr/bin/otool -L "${_probe}"
    RESULT_VARIABLE _link_rc
    OUTPUT_VARIABLE _links
    ERROR_VARIABLE _link_err)
else()
  execute_process(
    COMMAND ldd "${_probe}"
    RESULT_VARIABLE _link_rc
    OUTPUT_VARIABLE _links
    ERROR_VARIABLE _link_err)
endif()
if(NOT _link_rc EQUAL 0)
  message(FATAL_ERROR "cannot inspect ${_probe}: ${_link_err}")
endif()
if(_links MATCHES "[Pp]ython")
  message(FATAL_ERROR "installed M0.02 probe links a Python library:\n${_links}")
endif()
if(EDGELLM_BUNDLE_MLX AND NOT _links MATCHES "@rpath/libmlx\\.dylib")
  message(FATAL_ERROR
    "installed M0.02 probe does not use @rpath/libmlx.dylib:\n${_links}")
endif()
string(FIND "${_links}" "${EDGELLM_BUILD_DIR}" _build_tree_pos)
if(NOT _build_tree_pos EQUAL -1)
  message(FATAL_ERROR
    "installed M0.02 probe references the build tree:\n${_links}")
endif()

message(STATUS
  "T-M0-02 installed probe passed (prefix=${EDGELLM_PREFIX_DIR}, "
  "bundle=${EDGELLM_BUNDLE_MLX})")
