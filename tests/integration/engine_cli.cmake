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

# T-M2-06.tiny_cli installed engine-backed tiny CLI gate.
#
# Installs and relocates the CLI, stages the tiny fixture in an unrelated
# working directory, and runs the documented tiny commands with the execution
# receipt enabled. The receipt must prove the engine path with real owner
# commit and worker fence counters, remain separate from the ordinary stats,
# and be absent unless EDGELLM_EXECUTION_RECEIPT=1. The direct CPU route that
# produced matching output without an engine dispatch fails this check.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS
    EDGELLM_BUILD_DIR
    EDGELLM_CMAKE
    EDGELLM_PREFIX_DIR
    EDGELLM_WORK_DIR
    EDGELLM_CONFIG
    EDGELLM_SOURCE_DIR)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "engine_cli: ${_var} must be defined")
  endif()
endforeach()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "engine_cli: refusing to remove an empty or root dir "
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

set(_relocated "${EDGELLM_PREFIX_DIR}-relocated")
file(REMOVE_RECURSE "${_relocated}")
file(RENAME "${EDGELLM_PREFIX_DIR}" "${_relocated}")
set(_cli "${_relocated}/bin/edgellm")
if(NOT EXISTS "${_cli}")
  message(FATAL_ERROR "installed CLI missing after relocation: ${_cli}")
endif()

set(_fixture "${EDGELLM_WORK_DIR}/tiny-gqa")
file(MAKE_DIRECTORY "${_fixture}/weights")
foreach(_file IN ITEMS manifest.json tokenizer.json)
  file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/${_file}"
    DESTINATION "${_fixture}")
endforeach()
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/weights/index.json"
  DESTINATION "${_fixture}/weights")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/tiny-gqa/weights/tensors.bin"
  DESTINATION "${_fixture}/weights")

# A copy without tokenizer.json proves bare token IDs bypass tokenizer I/O
# while text or prompt paths fail closed.
set(_no_tokenizer "${EDGELLM_WORK_DIR}/tiny-notok")
file(MAKE_DIRECTORY "${_no_tokenizer}/weights")
file(COPY "${_fixture}/manifest.json" DESTINATION "${_no_tokenizer}")
file(COPY "${_fixture}/weights/index.json"
  DESTINATION "${_no_tokenizer}/weights")
file(COPY "${_fixture}/weights/tensors.bin"
  DESTINATION "${_no_tokenizer}/weights")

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
  --unset=CMAKE_PREFIX_PATH
  --unset=EDGELLM_EXECUTION_RECEIPT)

function(engine_cli_needles output label)
  foreach(_needle IN LISTS ARGN)
    string(FIND "${output}" "${_needle}" _pos)
    if(_pos EQUAL -1)
      message(FATAL_ERROR
        "${label}: output missing '${_needle}'\noutput:\n${output}")
    endif()
  endforeach()
endfunction()

function(engine_cli_rejects output label needle)
  string(FIND "${output}" "${needle}" _pos)
  if(NOT _pos EQUAL -1)
    message(FATAL_ERROR
      "${label}: output unexpectedly contains '${needle}'\noutput:\n${output}")
  endif()
endfunction()

# Validator for a structured engine receipt. A direct-route run that produces
# matching tokens and stats but no execution receipt must be rejected: the
# negative control below feeds the plain run's stderr through this same check.
function(engine_cli_receipt_ok output out_var)
  set(_ok TRUE)
  foreach(_needle IN ITEMS
      "execution_receipt: {"
      "\"backend\":\"cpu_ref\""
      "\"lock\":\"tiny-gqa\""
      "\"dispatches\":2"
      "\"fenced_epochs\":2"
      "\"committed_epochs\":2"
      "\"terminal_reason\":\"max_tokens\""
      "\"terminal_count\":1"
      "\"dispatches_while_unacknowledged\":0"
      "\"live_handles\":0")
    string(FIND "${output}" "${_needle}" _pos)
    if(_pos EQUAL -1)
      set(_ok FALSE)
    endif()
  endforeach()
  set(${out_var} ${_ok} PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# 1. Bare token IDs without receipt: fixed M1 bytes and stats only.
# ---------------------------------------------------------------------------
execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-gqa --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _plain_rc
  OUTPUT_VARIABLE _plain_out
  ERROR_VARIABLE _plain_err)
if(NOT _plain_rc EQUAL 0)
  message(FATAL_ERROR
    "plain token-ID generation failed (${_plain_rc})\n"
    "stdout:\n${_plain_out}\nstderr:\n${_plain_err}")
endif()
if(NOT _plain_out STREQUAL "153\n237\n")
  message(FATAL_ERROR "unexpected plain token-ID stdout: [${_plain_out}]")
endif()
engine_cli_needles("${_plain_err}" "plain stats"
  "stats: prompt_tokens=3 emitted=2 forward_calls=2 status=max_tokens")
engine_cli_rejects("${_plain_err}" "plain run" "execution_receipt:")
engine_cli_receipt_ok("${_plain_err}" _plain_receipt_ok)
if(_plain_receipt_ok)
  message(FATAL_ERROR
    "negative control: matching output without an engine receipt was accepted")
endif()

# ---------------------------------------------------------------------------
# 2. Same command with the receipt enabled: identical stdout and stats, plus a
#    structured receipt bound to real engine commit and fence counters.
# ---------------------------------------------------------------------------
execute_process(
  COMMAND ${_env} EDGELLM_EXECUTION_RECEIPT=1
    "${_cli}" generate --model ./tiny-gqa --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _receipt_rc
  OUTPUT_VARIABLE _receipt_out
  ERROR_VARIABLE _receipt_err)
if(NOT _receipt_rc EQUAL 0)
  message(FATAL_ERROR
    "receipt token-ID generation failed (${_receipt_rc})\n"
    "stdout:\n${_receipt_out}\nstderr:\n${_receipt_err}")
endif()
if(NOT _receipt_out STREQUAL _plain_out)
  message(FATAL_ERROR
    "receipt changed stdout bytes: [${_receipt_out}] vs [${_plain_out}]")
endif()
engine_cli_needles("${_receipt_err}" "receipt stats"
  "stats: prompt_tokens=3 emitted=2 forward_calls=2 status=max_tokens")
engine_cli_needles("${_receipt_err}" "execution receipt"
  "\"kv\":\"fp32\""
  "\"prompt_tokens\":3"
  "\"generated_tokens\":2")
engine_cli_receipt_ok("${_receipt_err}" _receipt_ok)
if(NOT _receipt_ok)
  message(FATAL_ERROR
    "engine receipt failed validation\nstderr:\n${_receipt_err}")
endif()

# ---------------------------------------------------------------------------
# 3. Prompt/text path: the fixed M1 deterministic byte through the engine.
# ---------------------------------------------------------------------------
execute_process(
  COMMAND ${_env} EDGELLM_EXECUTION_RECEIPT=1
    "${_cli}" generate --model ./tiny-gqa --prompt ok
    --temperature 1000 --seed 4 --max-new-tokens 1 --text
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _text_rc
  OUTPUT_VARIABLE _text_out
  ERROR_VARIABLE _text_err)
if(NOT _text_rc EQUAL 0)
  message(FATAL_ERROR
    "text generation failed (${_text_rc})\n"
    "stdout:\n${_text_out}\nstderr:\n${_text_err}")
endif()
if(NOT _text_out STREQUAL "D")
  message(FATAL_ERROR "unexpected text stdout: [${_text_out}]")
endif()
engine_cli_needles("${_text_err}" "text stats"
  "stats: prompt_tokens=5 emitted=1 forward_calls=1 status=max_tokens"
  "\"terminal_count\":1"
  "\"dispatches\":1"
  "\"live_handles\":0")

# ---------------------------------------------------------------------------
# 4. Tokenizer bypass is limited to bare token IDs without text or stops.
# ---------------------------------------------------------------------------
execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-notok --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _bypass_rc
  OUTPUT_VARIABLE _bypass_out
  ERROR_VARIABLE _bypass_err)
if(NOT _bypass_rc EQUAL 0 OR NOT _bypass_out STREQUAL "153\n237\n")
  message(FATAL_ERROR
    "bare token-ID bypass failed (${_bypass_rc})\n"
    "stdout:\n${_bypass_out}\nstderr:\n${_bypass_err}")
endif()

execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-notok --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy --text
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _need_tok_rc
  OUTPUT_VARIABLE _need_tok_out
  ERROR_VARIABLE _need_tok_err)
if(_need_tok_rc EQUAL 0 OR NOT _need_tok_out STREQUAL "")
  message(FATAL_ERROR
    "text path without tokenizer unexpectedly succeeded (${_need_tok_rc})\n"
    "stdout:\n${_need_tok_out}\nstderr:\n${_need_tok_err}")
endif()

execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-notok --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy --stop "x"
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _need_stop_rc
  OUTPUT_VARIABLE _need_stop_out
  ERROR_VARIABLE _need_stop_err)
if(_need_stop_rc EQUAL 0 OR NOT _need_stop_out STREQUAL "")
  message(FATAL_ERROR
    "stop-string path without tokenizer unexpectedly succeeded "
    "(${_need_stop_rc})\nstdout:\n${_need_stop_out}\nstderr:\n${_need_stop_err}")
endif()

# ---------------------------------------------------------------------------
# 5. Zero output: one max_tokens terminal and zero forwards.
# ---------------------------------------------------------------------------
execute_process(
  COMMAND ${_env} EDGELLM_EXECUTION_RECEIPT=1
    "${_cli}" generate --model ./tiny-gqa --tokens "[1,2,3]"
    --max-new-tokens 0 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _zero_rc
  OUTPUT_VARIABLE _zero_out
  ERROR_VARIABLE _zero_err)
if(NOT _zero_rc EQUAL 0 OR NOT _zero_out STREQUAL "")
  message(FATAL_ERROR
    "zero-output generation failed (${_zero_rc})\n"
    "stdout:\n${_zero_out}\nstderr:\n${_zero_err}")
endif()
engine_cli_needles("${_zero_err}" "zero-output stats"
  "stats: prompt_tokens=3 emitted=0 forward_calls=0 status=max_tokens"
  "\"dispatches\":0"
  "\"terminal_reason\":\"max_tokens\""
  "\"terminal_count\":1"
  "\"live_handles\":0")

message(STATUS "T-M2-06.tiny_cli engine-backed tiny CLI passed")
