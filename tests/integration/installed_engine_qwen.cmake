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

# T-M2-06.qwen25 / T-M2-06.qwen3 installed engine-backed Qwen CLI gate.
#
# Installs and relocates the Apple CLI, then runs the documented offline
# acceptance command against the unchanged read-only snapshot from an unrelated
# directory with an empty PATH and cleared Python/loader variables. The run is
# repeated without the execution receipt and stdout bytes must be identical.
# The receipt must bind the actual loaded lock, negotiated MLX backend, KV
# dtype, per-layer K/V dtype counts, fenced/committed/materialized counters,
# prompt and generated LE-u32 digests, the single terminal and zero live
# handles to the run. Prompt/generated counts, UTF-8 bytes and terminal reason
# are compared against the locked oracle receipt when the case inputs exist.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_SOURCE_DIR
    QWEN_MODEL_ROOT
    QWEN_CASES
    EXPECTED_LOCK
    EXPECTED_KV
    EXPECTED_LAYERS
    EXPECTED_PROMPT_IDS
    EXPECTED_GENERATED
    EXPECTED_UTF8
    ORACLE_SUBDIR
    CASE_NAME)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "installed_engine_qwen: ${_var} must be defined")
  endif()
endforeach()

if("${QWEN_MODEL_ROOT}" STREQUAL "" OR "${QWEN_CASES}" STREQUAL ""
    OR NOT IS_DIRECTORY "${QWEN_MODEL_ROOT}"
    OR NOT IS_DIRECTORY "${QWEN_CASES}")
  message(STATUS
    "T-M2-06.${CASE_NAME}: NOT_RUN (no verified read-only Qwen snapshot env)")
  cmake_language(EXIT 77)
endif()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "installed_engine_qwen: refusing to remove an empty or root dir")
endif()

function(hash_tree root out_var)
  file(GLOB_RECURSE _files LIST_DIRECTORIES false RELATIVE "${root}"
    "${root}/*")
  list(SORT _files)
  set(_acc "")
  foreach(_file IN LISTS _files)
    file(SHA256 "${root}/${_file}" _hash)
    string(APPEND _acc "${_file}:${_hash}\n")
  endforeach()
  set(${out_var} "${_acc}" PARENT_SCOPE)
endfunction()

function(require_receipt receipt label)
  foreach(_needle IN LISTS ARGN)
    string(FIND "${receipt}" "${_needle}" _pos)
    if(_pos EQUAL -1)
      message(FATAL_ERROR
        "${label}: receipt missing '${_needle}'\nreceipt:\n${receipt}")
    endif()
  endforeach()
endfunction()

hash_tree("${QWEN_MODEL_ROOT}" _root_before)

file(REMOVE_RECURSE "${EDGELLM_PREFIX_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_PREFIX_DIR}")
file(REMOVE_RECURSE "${EDGELLM_WORK_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/empty-path")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}/run")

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

set(_relocated "${EDGELLM_PREFIX_DIR}-relocated")
file(REMOVE_RECURSE "${_relocated}")
file(RENAME "${EDGELLM_PREFIX_DIR}" "${_relocated}")
set(_cli "${_relocated}/bin/edgellm")
if(NOT EXISTS "${_cli}")
  message(FATAL_ERROR "installed CLI missing after relocation: ${_cli}")
endif()

set(_clean_env
  "${EDGELLM_CMAKE}" -E env
  "PATH=${EDGELLM_WORK_DIR}/empty-path"
  --unset=PYTHONPATH
  --unset=PYTHONHOME
  --unset=VIRTUAL_ENV
  --unset=DYLD_LIBRARY_PATH
  --unset=DYLD_FRAMEWORK_PATH
  --unset=DYLD_FALLBACK_LIBRARY_PATH
  --unset=DYLD_INSERT_LIBRARIES
  --unset=LD_LIBRARY_PATH
  --unset=CMAKE_PREFIX_PATH
  --unset=EDGELLM_EXECUTION_RECEIPT)

# Normal run with the receipt enabled.
execute_process(
  COMMAND ${_clean_env} EDGELLM_EXECUTION_RECEIPT=1
    "${_cli}" generate --model "${QWEN_MODEL_ROOT}"
    --prompt "explain how kv cache works" --max-new-tokens 256 --text
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}/run"
  RESULT_VARIABLE _rc
  OUTPUT_FILE "${EDGELLM_WORK_DIR}/receipt.out"
  ERROR_FILE "${EDGELLM_WORK_DIR}/receipt.err")
if(NOT _rc EQUAL 0)
  file(READ "${EDGELLM_WORK_DIR}/receipt.err" _err_text)
  message(FATAL_ERROR
    "engine-backed Qwen run failed (${_rc})\n${_err_text}")
endif()

# Ordinary invocation without the receipt: stdout bytes must be identical.
execute_process(
  COMMAND ${_clean_env}
    "${_cli}" generate --model "${QWEN_MODEL_ROOT}"
    --prompt "explain how kv cache works" --max-new-tokens 256 --text
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}/run"
  RESULT_VARIABLE _plain_rc
  OUTPUT_FILE "${EDGELLM_WORK_DIR}/plain.out"
  ERROR_FILE "${EDGELLM_WORK_DIR}/plain.err")
if(NOT _plain_rc EQUAL 0)
  message(FATAL_ERROR "plain Qwen run failed (${_plain_rc})")
endif()
file(SHA256 "${EDGELLM_WORK_DIR}/receipt.out" _receipt_out_sha)
file(SHA256 "${EDGELLM_WORK_DIR}/plain.out" _plain_out_sha)
if(NOT _receipt_out_sha STREQUAL _plain_out_sha)
  message(FATAL_ERROR "execution receipt changed stdout bytes")
endif()
file(SIZE "${EDGELLM_WORK_DIR}/plain.out" _utf8_bytes)
if(NOT _utf8_bytes EQUAL EXPECTED_UTF8)
  message(FATAL_ERROR
    "expected ${EXPECTED_UTF8} rendered UTF-8 bytes, observed ${_utf8_bytes}")
endif()

file(READ "${EDGELLM_WORK_DIR}/receipt.err" _receipt_err)
string(FIND "${_receipt_err}"
  "stats: prompt_tokens=${EXPECTED_PROMPT_IDS} emitted=${EXPECTED_GENERATED} forward_calls=${EXPECTED_GENERATED} status=max_tokens"
  _stats_pos)
if(_stats_pos EQUAL -1)
  message(FATAL_ERROR "stats line mismatch:\n${_receipt_err}")
endif()

file(STRINGS "${EDGELLM_WORK_DIR}/receipt.err" _receipt_lines
  REGEX "^execution_receipt: ")
list(LENGTH _receipt_lines _receipt_count)
if(NOT _receipt_count EQUAL 1)
  message(FATAL_ERROR
    "expected exactly one execution receipt, observed ${_receipt_count}")
endif()
list(GET _receipt_lines 0 _receipt_line)
string(REPLACE "execution_receipt: " "" _receipt "${_receipt_line}")

require_receipt("${_receipt}" "${CASE_NAME}"
  "\"engine\":\"edgellm\""
  "\"backend\":\"mlx\""
  "\"lock\":\"${EXPECTED_LOCK}\""
  "\"kv\":\"${EXPECTED_KV}\""
  "\"layers\":${EXPECTED_LAYERS}"
  "\"prompt_tokens\":${EXPECTED_PROMPT_IDS}"
  "\"generated_tokens\":${EXPECTED_GENERATED}"
  "\"terminal_reason\":\"max_tokens\""
  "\"terminal_count\":1"
  "\"dispatches_while_unacknowledged\":0"
  "\"live_handles\":0")

string(JSON _engine GET "${_receipt}" engine)
string(JSON _backend GET "${_receipt}" backend)
string(JSON _lock GET "${_receipt}" lock)
string(JSON _kv GET "${_receipt}" kv)
string(JSON _layers GET "${_receipt}" layers)
string(JSON _prompt_digest GET "${_receipt}" prompt_digest)
string(JSON _generated_digest GET "${_receipt}" generated_digest)
string(JSON _fenced GET "${_receipt}" fenced_epochs)
string(JSON _committed GET "${_receipt}" committed_epochs)
string(JSON _materializations GET "${_receipt}" materializations)
string(JSON _terminal_count GET "${_receipt}" terminal_count)
string(JSON _live_handles GET "${_receipt}" live_handles)
string(LENGTH "${_prompt_digest}" _prompt_digest_len)
string(LENGTH "${_generated_digest}" _generated_digest_len)
if(NOT _prompt_digest_len EQUAL 64 OR NOT _generated_digest_len EQUAL 64)
  message(FATAL_ERROR "receipt token digests are not 64-hex SHA-256")
endif()
if(NOT _fenced EQUAL EXPECTED_GENERATED
    OR NOT _committed EQUAL EXPECTED_GENERATED
    OR NOT _materializations EQUAL EXPECTED_GENERATED
    OR NOT _fenced GREATER 0)
  message(FATAL_ERROR
    "receipt counters drifted: fenced=${_fenced} committed=${_committed} materializations=${_materializations}")
endif()
if(NOT _live_handles EQUAL 0 OR NOT _terminal_count EQUAL 1)
  message(FATAL_ERROR "receipt terminal/live-handle evidence invalid")
endif()
if(EXPECTED_KV STREQUAL "fp16")
  require_receipt("${_receipt}" "${CASE_NAME}"
    "\"k_dtype_counts\":{\"float16\":${EXPECTED_LAYERS}}"
    "\"v_dtype_counts\":{\"float16\":${EXPECTED_LAYERS}}")
else()
  require_receipt("${_receipt}" "${CASE_NAME}"
    "\"k_dtype_counts\":{\"bfloat16\":${EXPECTED_LAYERS}}"
    "\"v_dtype_counts\":{\"bfloat16\":${EXPECTED_LAYERS}}")
endif()

# Compare counts and terminal against the locked oracle receipt.
set(_oracle_dir "${QWEN_CASES}/${ORACLE_SUBDIR}")
set(_oracle_receipt "${_oracle_dir}/cli.json")
set(_oracle_prompt_ids "${_oracle_dir}/prompt-ids.json")
if(NOT EXISTS "${_oracle_receipt}" OR NOT EXISTS "${_oracle_prompt_ids}")
  message(FATAL_ERROR
    "T-M2-06.${CASE_NAME}: oracle inputs missing under ${_oracle_dir}")
endif()
file(READ "${_oracle_receipt}" _oracle_json)
string(JSON _output_count GET "${_oracle_json}" "output_count")
string(JSON _output_bytes GET "${_oracle_json}" "output_byte_count")
string(JSON _finish_reason GET "${_oracle_json}" "finish_reason")
file(READ "${_oracle_prompt_ids}" _prompt_ids_text)
string(JSON _prompt_count LENGTH "${_prompt_ids_text}")
if(NOT _output_count EQUAL EXPECTED_GENERATED
    OR NOT _output_bytes EQUAL EXPECTED_UTF8
    OR NOT _prompt_count EQUAL EXPECTED_PROMPT_IDS)
  message(FATAL_ERROR
    "T-M2-06.${CASE_NAME}: frozen oracle counts disagree with the plan table")
endif()
if(NOT _finish_reason STREQUAL "max_tokens"
    AND NOT _finish_reason STREQUAL "length")
  message(FATAL_ERROR
    "T-M2-06.${CASE_NAME}: unexpected oracle finish_reason ${_finish_reason}")
endif()

hash_tree("${QWEN_MODEL_ROOT}" _root_after)
if(NOT _root_before STREQUAL _root_after)
  message(FATAL_ERROR "read-only Qwen model root changed during the run")
endif()

message(STATUS
  "T-M2-06.${CASE_NAME}: engine-backed installed Qwen acceptance passed")
