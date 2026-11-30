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

# T-M0-01 installed smoke.
#
# Installs the already-built tree into an empty temporary prefix outside the
# build tree, runs the installed program from an unrelated working directory
# with Python and loader overrides cleared, and verifies the materialized
# result. When MLX is enabled, it also proves that the installed program loads
# the bundled libmlx.dylib and that the installed metallib is the tested one.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_MLX_ENABLED
    EDGELLM_BUNDLE_MLX)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "installed_smoke: ${_var} must be defined")
  endif()
endforeach()

set(_cli "${EDGELLM_PREFIX_DIR}/bin/edgellm")
set(_mlx_smoke "${EDGELLM_PREFIX_DIR}/bin/edgellm-mlx-smoke")
set(_libdir "${EDGELLM_PREFIX_DIR}/lib")
set(_env
  "${EDGELLM_CMAKE}" -E env
  --unset=PYTHONPATH
  --unset=PYTHONHOME
  --unset=VIRTUAL_ENV
  --unset=DYLD_LIBRARY_PATH
  --unset=DYLD_FRAMEWORK_PATH
  --unset=LD_LIBRARY_PATH
  --unset=CMAKE_PREFIX_PATH)

# Start from an empty prefix every run: a stale install must never make a
# broken install pass.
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
if(NOT EXISTS "${_cli}")
  message(FATAL_ERROR
    "installed CLI missing after install: ${_cli}\n"
    "install output:\n${_install_out}")
endif()

execute_process(
  COMMAND ${_env} "${_cli}" --self-test
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _cli_rc
  OUTPUT_VARIABLE _cli_out
  ERROR_VARIABLE _cli_err)
if(NOT _cli_rc EQUAL 0)
  message(FATAL_ERROR
    "portable smoke failed (${_cli_rc}) from ${EDGELLM_WORK_DIR}\n"
    "stdout:\n${_cli_out}\nstderr:\n${_cli_err}")
endif()
foreach(_needle IN ITEMS
    "backend=mock"
    "materialized: 2 + 3 == 5"
    "result=5")
  string(FIND "${_cli_out}" "${_needle}" _pos)
  if(_pos EQUAL -1)
    message(FATAL_ERROR
      "portable smoke output missing '${_needle}'\nstdout:\n${_cli_out}")
  endif()
endforeach()

function(_linkage name executable)
  if(APPLE)
    execute_process(
      COMMAND /usr/bin/otool -L "${executable}"
      RESULT_VARIABLE _rc
      OUTPUT_VARIABLE _links
      ERROR_VARIABLE _err)
  else()
    execute_process(
      COMMAND ldd "${executable}"
      RESULT_VARIABLE _rc
      OUTPUT_VARIABLE _links
      ERROR_VARIABLE _err)
  endif()
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "cannot inspect linkage of ${executable}: ${_err}")
  endif()
  if(_links MATCHES "[Pp]ython")
    message(FATAL_ERROR
      "${name} links a Python library:\n${_links}")
  endif()
  set(${name}_LINKS "${_links}" PARENT_SCOPE)
endfunction()

_linkage(cli "${_cli}")
if(cli_LINKS MATCHES "libmlx")
  message(FATAL_ERROR "portable CLI links libmlx:\n${cli_LINKS}")
endif()

if(EDGELLM_MLX_ENABLED)
  if(NOT EXISTS "${_mlx_smoke}")
    message(FATAL_ERROR "installed MLX smoke missing: ${_mlx_smoke}")
  endif()

  if(EDGELLM_BUNDLE_MLX)
    foreach(_artifact IN ITEMS
        "${_libdir}/libmlx.dylib"
        "${_libdir}/mlx.metallib")
      if(NOT EXISTS "${_artifact}")
        message(FATAL_ERROR "installed MLX artifact missing: ${_artifact}")
      endif()
    endforeach()

    if(DEFINED EDGELLM_MLX_METALLIB_SHA256
        AND NOT "${EDGELLM_MLX_METALLIB_SHA256}" STREQUAL "")
      file(SHA256 "${_libdir}/mlx.metallib" _installed_metallib_sha)
      if(NOT _installed_metallib_sha STREQUAL
          "${EDGELLM_MLX_METALLIB_SHA256}")
        message(FATAL_ERROR
          "installed mlx.metallib sha256 ${_installed_metallib_sha} "
          "does not match the tested ${EDGELLM_MLX_METALLIB_SHA256}")
      endif()
    endif()
  endif()

  execute_process(
    COMMAND ${EDGELLM_CMAKE} -E env
      --unset=PYTHONPATH
      --unset=PYTHONHOME
      --unset=VIRTUAL_ENV
      --unset=DYLD_LIBRARY_PATH
      --unset=DYLD_FRAMEWORK_PATH
      --unset=LD_LIBRARY_PATH
      --unset=CMAKE_PREFIX_PATH
      DYLD_PRINT_LIBRARIES=1
      "${_mlx_smoke}"
    WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
    RESULT_VARIABLE _mlx_rc
    OUTPUT_VARIABLE _mlx_out
    ERROR_VARIABLE _mlx_err)
  if(NOT _mlx_rc EQUAL 0)
    message(FATAL_ERROR
      "installed MLX smoke failed (${_mlx_rc}) from ${EDGELLM_WORK_DIR}\n"
      "stdout:\n${_mlx_out}\nstderr:\n${_mlx_err}")
  endif()
  foreach(_needle IN ITEMS
      "backend=mlx"
      "device=gpu"
      "materialized: 2 + 3 == 5"
      "result=5")
    string(FIND "${_mlx_out}" "${_needle}" _pos)
    if(_pos EQUAL -1)
      message(FATAL_ERROR
        "installed MLX smoke output missing '${_needle}'\n"
        "stdout:\n${_mlx_out}\nstderr:\n${_mlx_err}")
    endif()
  endforeach()

  if(EDGELLM_BUNDLE_MLX)
    file(REAL_PATH "${_libdir}/libmlx.dylib" _real_mlx_library)
    set(_loaded_real_pos -1)
    string(FIND "${_mlx_out}${_mlx_err}" "${_libdir}/libmlx.dylib" _loaded_pos)
    if(_loaded_pos EQUAL -1)
      string(FIND "${_mlx_out}${_mlx_err}" "${_real_mlx_library}"
        _loaded_real_pos)
    endif()
    if(_loaded_pos EQUAL -1 AND _loaded_real_pos EQUAL -1)
      string(REPLACE "\n" ";" _dyld_lines "${_mlx_err}")
      list(FILTER _dyld_lines INCLUDE REGEX "libmlx\\.dylib")
      string(REPLACE ";" "\n" _dyld_mlx "${_dyld_lines}")
      message(FATAL_ERROR
        "installed MLX smoke did not load ${_libdir}/libmlx.dylib\n"
        "libmlx lines from DYLD_PRINT_LIBRARIES:\n${_dyld_mlx}\n"
        "stdout:\n${_mlx_out}")
    endif()
  endif()

  _linkage(mlx "${_mlx_smoke}")
  if(EDGELLM_BUNDLE_MLX
      AND NOT mlx_LINKS MATCHES "@rpath/libmlx\\.dylib")
    message(FATAL_ERROR
      "installed MLX smoke does not use @rpath/libmlx.dylib:\n${mlx_LINKS}")
  endif()
  if(mlx_LINKS MATCHES "${EDGELLM_BUILD_DIR}")
    message(FATAL_ERROR
      "installed MLX smoke references the build tree:\n${mlx_LINKS}")
  endif()
endif()

message(STATUS
  "T-M0-01 installed smoke passed (prefix=${EDGELLM_PREFIX_DIR}, "
  "mlx=${EDGELLM_MLX_ENABLED})")
