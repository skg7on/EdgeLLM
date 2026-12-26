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

# T-M1-09 installed Qwen2.5 CLI gate.
#
# Installs the Apple build into a fresh prefix, relocates it, and runs the
# accepted Qwen2.5 chat command from an unrelated empty directory with only the
# moved bin directory on PATH.  The original read-only checkpoint supplies
# weights and tokenizer files; no Python, helper, checkout, build product or
# loader override is supplied to the child.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_SOURCE_DIR
    QWEN25_MODEL_ROOT
    QWEN25_CASES
    QWEN25_LOCK)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "installed_qwen: ${_var} must be defined")
  endif()
endforeach()

foreach(_required IN ITEMS QWEN25_MODEL_ROOT QWEN25_CASES QWEN25_LOCK)
  if("${${_required}}" STREQUAL "" OR NOT EXISTS "${${_required}}")
    message(FATAL_ERROR
      "installed_qwen: ${_required} must name an existing path "
      "(got '${${_required}}')")
  endif()
endforeach()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "installed_qwen: refusing to remove an empty or root dir "
    "(prefix=${EDGELLM_PREFIX_DIR}, work=${EDGELLM_WORK_DIR})")
endif()

if(NOT EXISTS "${EDGELLM_BUILD_DIR}")
  message(FATAL_ERROR "build directory missing: ${EDGELLM_BUILD_DIR}")
endif()

file(REMOVE_RECURSE "${EDGELLM_PREFIX_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_PREFIX_DIR}")
file(REMOVE_RECURSE "${EDGELLM_WORK_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}")

function(_edgellm_install_qwen prefix)
  set(_install_cmd
    "${EDGELLM_CMAKE}" --install "${EDGELLM_BUILD_DIR}"
    --prefix "${prefix}")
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
endfunction()

_edgellm_install_qwen("${EDGELLM_PREFIX_DIR}")

# Relocate the prefix; the installed CLI must not depend on its build or
# original install location.
set(_moved "${EDGELLM_PREFIX_DIR}-relocated")
file(REMOVE_RECURSE "${_moved}")
file(RENAME "${EDGELLM_PREFIX_DIR}" "${_moved}")
set(_cli "${_moved}/bin/edgellm")
if(NOT EXISTS "${_cli}")
  message(FATAL_ERROR "installed CLI missing after relocation: ${_cli}")
endif()

set(_empty "${EDGELLM_WORK_DIR}/empty")
set(_scratch_tmp "${EDGELLM_WORK_DIR}/tmp")
file(MAKE_DIRECTORY "${_empty}")
file(MAKE_DIRECTORY "${_scratch_tmp}")

# Only the moved bin directory is on PATH and the environment is cleared.
set(_env
  /usr/bin/env -i
  "PATH=${_moved}/bin"
  "HOME=${_empty}"
  "TMPDIR=${_scratch_tmp}")

# Python must not resolve from the cleared PATH.
foreach(_python IN ITEMS python python3)
  execute_process(
    COMMAND ${_env} "${_python}" --version
    RESULT_VARIABLE _python_rc
    OUTPUT_QUIET ERROR_QUIET)
  if(_python_rc EQUAL 0)
    message(FATAL_ERROR "${_python} resolved despite a cleared PATH")
  endif()
endforeach()

get_filename_component(_model_root "${QWEN25_MODEL_ROOT}" REALPATH)

function(_edgellm_check_root root lock_path label)
  file(READ "${lock_path}" _lock_json)
  string(JSON _file_count LENGTH "${_lock_json}" "files")
  math(EXPR _last "${_file_count} - 1")
  foreach(_index RANGE 0 ${_last})
    string(JSON _path GET "${_lock_json}" "files" ${_index} "path")
    string(JSON _expected_sha GET "${_lock_json}" "files" ${_index} "sha256")
    string(JSON _expected_bytes GET "${_lock_json}" "files" ${_index} "bytes")
    set(_target "${root}/${_path}")
    if(NOT EXISTS "${_target}")
      message(FATAL_ERROR "${label}: missing checkpoint file ${_path}")
    endif()
    file(SIZE "${_target}" _actual_bytes)
    if(NOT _actual_bytes EQUAL _expected_bytes)
      message(FATAL_ERROR
        "${label}: ${_path} size ${_actual_bytes} != ${_expected_bytes}")
    endif()
    file(SHA256 "${_target}" _actual_sha)
    if(NOT "sha256:${_actual_sha}" STREQUAL _expected_sha)
      message(FATAL_ERROR "${label}: ${_path} digest changed")
    endif()
  endforeach()
endfunction()

_edgellm_check_root("${_model_root}" "${QWEN25_LOCK}" "checkpoint before run")

set(_receipt_path "${QWEN25_CASES}/acceptance/cli.json")
set(_prompt_ids_path "${QWEN25_CASES}/acceptance/prompt-ids.json")
if(NOT EXISTS "${_receipt_path}" OR NOT EXISTS "${_prompt_ids_path}")
  message(FATAL_ERROR
    "installed_qwen: frozen reference receipt missing under ${QWEN25_CASES}/acceptance")
endif()
file(READ "${_receipt_path}" _receipt_json)
string(JSON _decoded_sha GET "${_receipt_json}" "field_hashes" "decoded_utf8_sha256")
string(JSON _input_sha GET "${_receipt_json}" "field_hashes" "input_ids_sha256")
string(JSON _generated_sha GET "${_receipt_json}" "field_hashes" "generated_ids_sha256")
string(JSON _output_count GET "${_receipt_json}" "output_count")
string(JSON _output_bytes GET "${_receipt_json}" "output_byte_count")
string(JSON _finish_reason GET "${_receipt_json}" "finish_reason")
string(JSON _forward_calls GET "${_receipt_json}" "forward_calls")
string(JSON _decoded_hex GET "${_receipt_json}" "decoded_utf8_hex")
string(JSON _input_count LENGTH "${_receipt_json}" "input_ids")

# The accepted chat command with the original directory and a trailing slash.
set(_out_file "${EDGELLM_WORK_DIR}/acceptance.out")
set(_err_file "${EDGELLM_WORK_DIR}/acceptance.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN25_MODEL_ROOT}/"
    --prompt "explain how kv cache works"
    --max-new-tokens 256 --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _rc
  OUTPUT_FILE "${_out_file}"
  ERROR_FILE "${_err_file}")
file(READ "${_out_file}" _out_hex HEX)
file(READ "${_err_file}" _err_text)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen chat command failed (${_rc})\nstdout hex:\n${_out_hex}\n"
    "stderr:\n${_err_text}")
endif()
if(NOT _out_hex STREQUAL _decoded_hex)
  message(FATAL_ERROR
    "installed Qwen chat stdout differs from the reference "
    "(expected ${_output_bytes} bytes, got ${_out_hex} vs ${_decoded_hex})")
endif()
if(NOT _input_count EQUAL 34)
  message(FATAL_ERROR "expected 34 prompt IDs in receipt, found ${_input_count}")
endif()
if(NOT _out_hex STREQUAL "")
  string(LENGTH "${_out_hex}" _hex_len)
  math(EXPR _actual_bytes "${_hex_len} / 2")
  if(NOT _actual_bytes EQUAL _output_bytes)
    message(FATAL_ERROR
      "installed output byte count ${_actual_bytes} != ${_output_bytes}")
  endif()
endif()
set(_expected_stats
  "stats: prompt_tokens=34 emitted=${_output_count} forward_calls=${_forward_calls} status=${_finish_reason}")
string(FIND "${_err_text}" "${_expected_stats}" _stats_pos)
if(_stats_pos EQUAL -1)
  message(FATAL_ERROR
    "installed Qwen stats mismatch; expected '${_expected_stats}'\nstderr:\n${_err_text}")
endif()

# A directory containing only the lock staged as manifest.json is invalid even
# after local Qwen resolution exists: it must fail before any forward call.
set(_bad_root "${EDGELLM_WORK_DIR}/manifest-only")
file(MAKE_DIRECTORY "${_bad_root}")
file(COPY "${QWEN25_LOCK}" DESTINATION "${_bad_root}")
file(RENAME "${_bad_root}/qwen2.5-1.5b-instruct.json" "${_bad_root}/manifest.json")
set(_bad_out "${EDGELLM_WORK_DIR}/bad.out")
set(_bad_err "${EDGELLM_WORK_DIR}/bad.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate --model "${_bad_root}"
    --prompt "explain how kv cache works" --max-new-tokens 4 --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _bad_rc
  OUTPUT_FILE "${_bad_out}"
  ERROR_FILE "${_bad_err}")
file(READ "${_bad_out}" _bad_out_hex HEX)
file(READ "${_bad_err}" _bad_err_text)
if(_bad_rc EQUAL 0)
  message(FATAL_ERROR "manifest-only invalid root was accepted")
endif()
if(NOT _bad_out_hex STREQUAL "")
  message(FATAL_ERROR "manifest-only invalid root wrote stdout: ${_bad_out_hex}")
endif()
string(FIND "${_bad_err_text}" "stats:" _bad_stats)
if(NOT _bad_stats EQUAL -1)
  message(FATAL_ERROR
    "manifest-only invalid root reached generation:\n${_bad_err_text}")
endif()

_edgellm_check_root("${_model_root}" "${QWEN25_LOCK}" "checkpoint after run")

message(STATUS
  "T-M1-09 installed Qwen2.5 CLI passed (prefix=${_moved}, "
  "output_bytes=${_output_bytes}, emitted=${_output_count})")
