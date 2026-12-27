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

# T-M1-06 installed generate gate.
#
# Installs the CLI into an empty prefix, relocates it, stages the checked-in
# tiny fixture in an unrelated working directory, and runs the token-ID and text
# paths with Python absent and PATH pointing at an empty directory.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_SOURCE_DIR
    EDGELLM_MLX_ENABLED)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "installed_generate: ${_var} must be defined")
  endif()
endforeach()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "installed_generate: refusing to remove an empty or root dir "
    "(prefix=${EDGELLM_PREFIX_DIR}, work=${EDGELLM_WORK_DIR})")
endif()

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

# Relocate the prefix to a second path; the CLI must not depend on its
# install-time location.
set(_relocated "${EDGELLM_PREFIX_DIR}-relocated")
file(REMOVE_RECURSE "${_relocated}")
file(RENAME "${EDGELLM_PREFIX_DIR}" "${_relocated}")
set(_cli "${_relocated}/bin/edgellm")
if(NOT EXISTS "${_cli}")
  message(FATAL_ERROR "installed CLI missing after relocation: ${_cli}")
endif()

# Stage the checked-in fixture in the unrelated working directory.
set(_fixture "${EDGELLM_WORK_DIR}/tiny-gqa")
file(MAKE_DIRECTORY "${_fixture}/weights")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/manifest.json"
  DESTINATION "${_fixture}")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/tokenizer.json"
  DESTINATION "${_fixture}")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/weights/index.json"
  DESTINATION "${_fixture}/weights")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/weights/tensors.bin"
  DESTINATION "${_fixture}/weights")

set(_empty_path "${EDGELLM_WORK_DIR}/empty-path")
file(MAKE_DIRECTORY "${_empty_path}")

set(_env
  "${EDGELLM_CMAKE}" -E env
  "PATH=${_empty_path}"
  --unset=PYTHONPATH
  --unset=PYTHONHOME
  --unset=VIRTUAL_ENV
  --unset=DYLD_LIBRARY_PATH
  --unset=DYLD_FRAMEWORK_PATH
  --unset=DYLD_FALLBACK_LIBRARY_PATH
  --unset=DYLD_INSERT_LIBRARIES
  --unset=LD_LIBRARY_PATH
  --unset=CMAKE_PREFIX_PATH)

# Python must not resolve from the cleared PATH.
foreach(_python IN ITEMS python python3)
  execute_process(
    COMMAND ${_env} "${_python}" --version
    RESULT_VARIABLE _python_rc)
  if(_python_rc EQUAL 0)
    message(FATAL_ERROR "${_python} resolved despite a cleared PATH")
  endif()
endforeach()

if(APPLE)
  set(_linkage_cmd /usr/bin/otool -L)
else()
  set(_linkage_cmd ldd)
endif()
execute_process(
  COMMAND ${_linkage_cmd} "${_cli}"
  RESULT_VARIABLE _link_rc
  OUTPUT_VARIABLE _links
  ERROR_VARIABLE _link_err)
if(NOT _link_rc EQUAL 0)
  message(FATAL_ERROR "cannot inspect linkage of ${_cli}: ${_link_err}")
endif()
if(_links MATCHES "[Pp]ython")
  message(FATAL_ERROR "portable CLI links Python:\n${_links}")
endif()
if(EDGELLM_MLX_ENABLED)
  if(NOT _links MATCHES "@rpath/libmlx\\.dylib")
    message(FATAL_ERROR
      "MLX-enabled CLI does not use @rpath/libmlx.dylib:\n${_links}")
  endif()
  execute_process(
    COMMAND /usr/bin/otool -l "${_cli}"
    RESULT_VARIABLE _rpath_rc
    OUTPUT_VARIABLE _rpath_out
    ERROR_VARIABLE _rpath_err)
  if(NOT _rpath_rc EQUAL 0)
    message(FATAL_ERROR "cannot inspect rpath of ${_cli}: ${_rpath_err}")
  endif()
  string(FIND "${_rpath_out}" "@loader_path/../lib" _rpath_pos)
  if(_rpath_pos EQUAL -1)
    message(FATAL_ERROR "MLX-enabled CLI lacks @loader_path/../lib rpath")
  endif()
else()
  if(_links MATCHES "libmlx")
    message(FATAL_ERROR "MLX-off CLI links libmlx:\n${_links}")
  endif()
endif()

# Token-ID path.
execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-gqa --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _tokens_rc
  OUTPUT_VARIABLE _tokens_out
  ERROR_VARIABLE _tokens_err)
if(NOT _tokens_rc EQUAL 0)
  message(FATAL_ERROR
    "installed token-ID generation failed (${_tokens_rc})\n"
    "stdout:\n${_tokens_out}\nstderr:\n${_tokens_err}")
endif()
if(NOT _tokens_out STREQUAL "153\n237\n")
  message(FATAL_ERROR
    "unexpected token-ID stdout: [${_tokens_out}]")
endif()
string(FIND "${_tokens_err}" "emitted=2 forward_calls=2 status=max_tokens"
  _tokens_pos)
if(_tokens_pos EQUAL -1)
  message(FATAL_ERROR "token-ID stats missing: ${_tokens_err}")
endif()

# Text path: one deterministic rendered byte.
execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-gqa --prompt ok
    --temperature 1000 --seed 4 --max-new-tokens 1 --text
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _text_rc
  OUTPUT_VARIABLE _text_out
  ERROR_VARIABLE _text_err)
if(NOT _text_rc EQUAL 0)
  message(FATAL_ERROR
    "installed text generation failed (${_text_rc})\n"
    "stdout:\n${_text_out}\nstderr:\n${_text_err}")
endif()
if(NOT _text_out STREQUAL "D")
  message(FATAL_ERROR "unexpected text stdout: [${_text_out}]")
endif()

# Negative control: a missing model directory is a typed I/O error.
execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./missing --tokens "[1]"
    --max-new-tokens 1 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _missing_rc)
if(NOT _missing_rc EQUAL 5)
  message(FATAL_ERROR
    "missing model directory returned ${_missing_rc}, expected 5")
endif()

message(STATUS "T-M1-06 installed generate passed (prefix=${_relocated})")
