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
# moved bin directory on PATH. The original read-only checkpoint supplies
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
    QWEN25_LOCK
    EDGELLM_STREAM_PROBE
    EDGELLM_BUNDLE_MLX
    EDGELLM_MLX_LIBRARY_SHA256
    EDGELLM_MLX_METALLIB_SHA256)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "installed_qwen: ${_var} must be defined")
  endif()
endforeach()

foreach(_required IN ITEMS QWEN25_MODEL_ROOT QWEN25_CASES QWEN25_LOCK
    EDGELLM_STREAM_PROBE)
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
set(_libmlx "${_moved}/lib/libmlx.dylib")
set(_metallib "${_moved}/lib/mlx.metallib")
foreach(_artifact IN ITEMS "${_libmlx}" "${_metallib}")
  if(NOT EXISTS "${_artifact}")
    message(FATAL_ERROR "installed MLX artifact missing: ${_artifact}")
  endif()
endforeach()
if(NOT "${EDGELLM_MLX_LIBRARY_SHA256}" STREQUAL "")
  file(SHA256 "${_libmlx}" _actual_libmlx_sha)
  if(NOT _actual_libmlx_sha STREQUAL "${EDGELLM_MLX_LIBRARY_SHA256}")
    message(FATAL_ERROR "installed libmlx.dylib digest mismatch")
  endif()
endif()
if(NOT "${EDGELLM_MLX_METALLIB_SHA256}" STREQUAL "")
  file(SHA256 "${_metallib}" _actual_metallib_sha)
  if(NOT _actual_metallib_sha STREQUAL "${EDGELLM_MLX_METALLIB_SHA256}")
    message(FATAL_ERROR "installed mlx.metallib digest mismatch")
  endif()
endif()

set(_unicode_notice "${_moved}/share/licenses/edgellm/LICENSE.UNICODE-3.0.txt")
if(NOT EXISTS "${_unicode_notice}")
  message(FATAL_ERROR "installed Unicode license notice missing: ${_unicode_notice}")
endif()
file(READ "${_unicode_notice}" _unicode_notice_text)
string(FIND "${_unicode_notice_text}" "UNICODE LICENSE V3" _unicode_notice_pos)
if(_unicode_notice_pos EQUAL -1)
  message(FATAL_ERROR "installed Unicode license notice is incomplete")
endif()

# The installed package must not contain the test-only native helper.
file(GLOB _installed_bins "${_moved}/bin/*")
foreach(_entry IN LISTS _installed_bins)
  get_filename_component(_entry_name "${_entry}" NAME)
  if(_entry_name MATCHES "native|helper|stream-probe")
    message(FATAL_ERROR
      "installed package contains a test-only helper: ${_entry_name}")
  endif()
endforeach()

execute_process(
  COMMAND /usr/bin/otool -L "${_cli}"
  RESULT_VARIABLE _link_rc
  OUTPUT_VARIABLE _cli_links
  ERROR_VARIABLE _link_err)
if(NOT _link_rc EQUAL 0)
  message(FATAL_ERROR "cannot inspect installed CLI linkage: ${_link_err}")
endif()
if(NOT _cli_links MATCHES "@rpath/libmlx\\.dylib")
  message(FATAL_ERROR "installed CLI does not use @rpath/libmlx.dylib")
endif()
if(_cli_links MATCHES "[Pp]ython")
  message(FATAL_ERROR "installed CLI links a Python runtime")
endif()
string(FIND "${_cli_links}" "${EDGELLM_BUILD_DIR}" _cli_build_pos)
if(NOT _cli_build_pos EQUAL -1)
  message(FATAL_ERROR "installed CLI references the build tree")
endif()
execute_process(
  COMMAND /usr/bin/otool -l "${_cli}"
  RESULT_VARIABLE _rpath_rc
  OUTPUT_VARIABLE _rpath_out
  ERROR_VARIABLE _rpath_err)
if(NOT _rpath_rc EQUAL 0)
  message(FATAL_ERROR "cannot inspect installed CLI rpath: ${_rpath_err}")
endif()
string(FIND "${_rpath_out}" "@loader_path/../lib" _rpath_pos)
if(_rpath_pos EQUAL -1)
  message(FATAL_ERROR "installed CLI lacks @loader_path/../lib rpath")
endif()
string(FIND "${_rpath_out}" "${EDGELLM_BUILD_DIR}" _rpath_build_pos)
if(NOT _rpath_build_pos EQUAL -1)
  message(FATAL_ERROR "installed CLI rpath references the build tree")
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
string(JSON _input_count LENGTH "${_receipt_json}" "input_ids")
file(READ "${_prompt_ids_path}" _prompt_ids_text)
string(JSON _prompt_ids_count LENGTH "${_prompt_ids_text}")
if(NOT _input_count EQUAL 34 OR NOT _prompt_ids_count EQUAL 34)
  message(FATAL_ERROR "expected 34 prompt IDs in the frozen receipt")
endif()
string(JSON _generated_count LENGTH "${_receipt_json}" "generated_ids")
if(NOT _generated_count EQUAL _output_count)
  message(FATAL_ERROR "receipt generated_ids count != output_count")
endif()

set(_expected_stats
  "stats: prompt_tokens=34 emitted=${_output_count} forward_calls=${_forward_calls} status=${_finish_reason}")
set(_expected_id_text "")
math(EXPR _generated_last "${_generated_count} - 1")
foreach(_index RANGE 0 ${_generated_last})
  string(JSON _token GET "${_receipt_json}" "generated_ids" ${_index})
  string(APPEND _expected_id_text "${_token}\n")
endforeach()

function(_edgellm_verify_text label out_file err_file expected_sha
    expected_bytes expected_stats)
  file(SHA256 "${out_file}" _actual_sha)
  file(SIZE "${out_file}" _actual_bytes)
  if(NOT _actual_bytes EQUAL expected_bytes)
    message(FATAL_ERROR
      "${label}: stdout bytes ${_actual_bytes} != ${expected_bytes}")
  endif()
  if(NOT _actual_sha STREQUAL expected_sha)
    message(FATAL_ERROR
      "${label}: stdout digest ${_actual_sha} != ${expected_sha}")
  endif()
  file(READ "${err_file}" _err_text)
  string(STRIP "${_err_text}" _err_trimmed)
  if(NOT _err_trimmed STREQUAL expected_stats)
    message(FATAL_ERROR
      "${label}: stderr stats mismatch; expected '${expected_stats}'\n"
      "stderr:\n${_err_text}")
  endif()
endfunction()

function(_edgellm_verify_ids label out_file err_file expected_text
    expected_stats)
  file(READ "${out_file}" _actual_text)
  if(NOT _actual_text STREQUAL expected_text)
    string(SHA256 _expected_hash "${expected_text}")
    file(SHA256 "${out_file}" _actual_hash)
    file(SIZE "${out_file}" _actual_size)
    message(FATAL_ERROR
      "${label}: token-ID stdout differs (sha256 ${_actual_hash} vs "
      "${_expected_hash}, bytes ${_actual_size})")
  endif()
  file(READ "${err_file}" _err_text)
  string(STRIP "${_err_text}" _err_trimmed)
  if(NOT _err_trimmed STREQUAL expected_stats)
    message(FATAL_ERROR
      "${label}: stderr stats mismatch; expected '${expected_stats}'\n"
      "stderr:\n${_err_text}")
  endif()
endfunction()

# Streamed delivery: the first byte of the accepted command arrives while the
# CLI process is still emitting the remaining tokens.
set(_acceptance_out "${EDGELLM_WORK_DIR}/acceptance.out")
set(_acceptance_err "${EDGELLM_WORK_DIR}/acceptance.err")
execute_process(
  COMMAND "${EDGELLM_STREAM_PROBE}"
    "${_cli}" "${_moved}/bin" "${_empty}" "${_scratch_tmp}"
    "${_acceptance_out}" "${_acceptance_err}" --
    generate --model "${QWEN25_MODEL_ROOT}/"
    --prompt "explain how kv cache works"
    --max-new-tokens 256 --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _probe_rc
  OUTPUT_VARIABLE _probe_out
  ERROR_VARIABLE _probe_err)
if(NOT _probe_rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen chat stream probe failed (${_probe_rc}) "
    "marker='${_probe_out}' error='${_probe_err}'")
endif()
string(STRIP "${_probe_out}" _probe_trimmed)
if(NOT _probe_trimmed STREQUAL "first_byte_alive=1 child_exit=0")
  message(FATAL_ERROR
    "installed Qwen chat did not stream before exit: ${_probe_out}")
endif()
_edgellm_verify_text("installed acceptance"
  "${_acceptance_out}" "${_acceptance_err}"
  "${_decoded_sha}" "${_output_bytes}" "${_expected_stats}")

# Explicit --greedy matches the implicit default byte for byte.
set(_greedy_out "${EDGELLM_WORK_DIR}/greedy.out")
set(_greedy_err "${EDGELLM_WORK_DIR}/greedy.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN25_MODEL_ROOT}"
    --prompt "explain how kv cache works"
    --max-new-tokens 256 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _greedy_rc
  OUTPUT_FILE "${_greedy_out}"
  ERROR_FILE "${_greedy_err}")
if(NOT _greedy_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen --greedy command failed (${_greedy_rc})")
endif()
_edgellm_verify_text("installed explicit greedy"
  "${_greedy_out}" "${_greedy_err}"
  "${_decoded_sha}" "${_output_bytes}" "${_expected_stats}")

# Original --prompt without --text must emit the exact 256-ID sequence.
set(_prompt_ids_out "${EDGELLM_WORK_DIR}/prompt-ids-mode.out")
set(_prompt_ids_err "${EDGELLM_WORK_DIR}/prompt-ids-mode.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN25_MODEL_ROOT}"
    --prompt "explain how kv cache works"
    --max-new-tokens 256
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _prompt_ids_rc
  OUTPUT_FILE "${_prompt_ids_out}"
  ERROR_FILE "${_prompt_ids_err}")
if(NOT _prompt_ids_rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen --prompt without --text failed (${_prompt_ids_rc})")
endif()
_edgellm_verify_ids("installed prompt without text"
  "${_prompt_ids_out}" "${_prompt_ids_err}" "${_expected_id_text}"
  "${_expected_stats}")

# Exact incomplete-token finalization reproduction through the relocated CLI.
foreach(_token_text_mode IN ITEMS OFF ON)
  set(_token235_out "${EDGELLM_WORK_DIR}/token235-${_token_text_mode}.out")
  set(_token235_err "${EDGELLM_WORK_DIR}/token235-${_token_text_mode}.err")
  set(_token235_args
    generate --model "${QWEN25_MODEL_ROOT}"
    --tokens "[100,100,100,100,100]" --max-new-tokens 1)
  if(_token_text_mode STREQUAL "ON")
    list(APPEND _token235_args --text)
  endif()
  execute_process(
    COMMAND ${_env} "${_cli}" ${_token235_args}
    WORKING_DIRECTORY "${_empty}"
    RESULT_VARIABLE _token235_rc
    OUTPUT_FILE "${_token235_out}"
    ERROR_FILE "${_token235_err}")
  if(NOT _token235_rc EQUAL 0)
    message(FATAL_ERROR
      "installed Qwen token-235 reproduction failed (${_token235_rc})")
  endif()
  file(READ "${_token235_out}" _token235_hex HEX)
  file(READ "${_token235_err}" _token235_err_text)
  if(_token_text_mode STREQUAL "ON")
    if(NOT _token235_hex STREQUAL "efbfbd")
      message(FATAL_ERROR
        "installed Qwen token-235 --text expected efbfbd, got ${_token235_hex}")
    endif()
  else()
    if(NOT _token235_hex STREQUAL "3233350a")
      message(FATAL_ERROR
        "installed Qwen token-235 ID mode expected 235 newline, got ${_token235_hex}")
    endif()
  endif()
  string(FIND "${_token235_err_text}"
    "stats: prompt_tokens=5 emitted=1 forward_calls=1 status=max_tokens"
    _token235_stats_pos)
  if(_token235_stats_pos EQUAL -1)
    message(FATAL_ERROR
      "installed Qwen token-235 stats mismatch: ${_token235_err_text}")
  endif()
endforeach()

# Stop strings completed by a standalone space token, a multi-token stop
# ending in whitespace, and finalization bytes must end on the completing
# token, hide stop bytes and win over the output cap.
string(ASCII 239 191 189 _fffd_stop)
function(_edgellm_run_qwen_stop_case label expected_stdout_hex
    expected_stats)
  set(_out "${EDGELLM_WORK_DIR}/${label}.out")
  set(_err "${EDGELLM_WORK_DIR}/${label}.err")
  execute_process(
    COMMAND ${_env} "${_cli}" generate
      --model "${QWEN25_MODEL_ROOT}" ${ARGN}
    WORKING_DIRECTORY "${_empty}"
    RESULT_VARIABLE _rc
    OUTPUT_FILE "${_out}"
    ERROR_FILE "${_err}")
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR
      "installed Qwen ${label} failed (${_rc})")
  endif()
  file(READ "${_out}" _hex HEX)
  if(NOT "${_hex}" STREQUAL "${expected_stdout_hex}")
    message(FATAL_ERROR
      "installed Qwen ${label} stdout hex '${_hex}' != "
      "'${expected_stdout_hex}'")
  endif()
  file(READ "${_err}" _err_text)
  string(STRIP "${_err_text}" _err_trimmed)
  if(NOT "${_err_trimmed}" STREQUAL "${expected_stats}")
    message(FATAL_ERROR
      "installed Qwen ${label} stats mismatch; expected '${expected_stats}'\n"
      "stderr:\n${_err_text}")
  endif()
endfunction()

set(_five_token_ids_hex "3233350a3139380a33320a31330a3232300a")
set(_stop_text_hex "efbfbd0a412e")
set(_multi_stop_text_hex "efbfbd0a41")
_edgellm_run_qwen_stop_case("stop-space-cap8-id"
  "${_five_token_ids_hex}"
  "stats: prompt_tokens=5 emitted=5 forward_calls=5 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 8 --stop " ")
_edgellm_run_qwen_stop_case("stop-space-cap8-text"
  "${_stop_text_hex}"
  "stats: prompt_tokens=5 emitted=5 forward_calls=5 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 8 --stop " " --text)
_edgellm_run_qwen_stop_case("stop-space-cap5-id"
  "${_five_token_ids_hex}"
  "stats: prompt_tokens=5 emitted=5 forward_calls=5 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 5 --stop " ")
_edgellm_run_qwen_stop_case("stop-space-cap5-text"
  "${_stop_text_hex}"
  "stats: prompt_tokens=5 emitted=5 forward_calls=5 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 5 --stop " " --text)
_edgellm_run_qwen_stop_case("stop-multi-whitespace-id"
  "${_five_token_ids_hex}"
  "stats: prompt_tokens=5 emitted=5 forward_calls=5 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 8 --stop ". ")
_edgellm_run_qwen_stop_case("stop-multi-whitespace-text"
  "${_multi_stop_text_hex}"
  "stats: prompt_tokens=5 emitted=5 forward_calls=5 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 8 --stop ". " --text)
_edgellm_run_qwen_stop_case("stop-finalized-replacement-id"
  "3233350a"
  "stats: prompt_tokens=5 emitted=1 forward_calls=1 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 1
  --stop "${_fffd_stop}")
_edgellm_run_qwen_stop_case("stop-finalized-replacement-text"
  ""
  "stats: prompt_tokens=5 emitted=1 forward_calls=1 status=stop"
  --tokens "[100,100,100,100,100]" --max-new-tokens 1
  --stop "${_fffd_stop}" --text)

# Token-ID replay from prompt-ids.json, without and with --text.
set(_ids_out "${EDGELLM_WORK_DIR}/ids.out")
set(_ids_err "${EDGELLM_WORK_DIR}/ids.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN25_MODEL_ROOT}"
    --tokens "${_prompt_ids_text}"
    --max-new-tokens 256 --greedy
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _ids_rc
  OUTPUT_FILE "${_ids_out}"
  ERROR_FILE "${_ids_err}")
if(NOT _ids_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen token-ID replay failed (${_ids_rc})")
endif()
_edgellm_verify_ids("installed token-ID replay"
  "${_ids_out}" "${_ids_err}" "${_expected_id_text}" "${_expected_stats}")

set(_ids_text_out "${EDGELLM_WORK_DIR}/ids-text.out")
set(_ids_text_err "${EDGELLM_WORK_DIR}/ids-text.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN25_MODEL_ROOT}"
    --tokens "${_prompt_ids_text}"
    --max-new-tokens 256 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _ids_text_rc
  OUTPUT_FILE "${_ids_text_out}"
  ERROR_FILE "${_ids_text_err}")
if(NOT _ids_text_rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen token-ID --text replay failed (${_ids_text_rc})")
endif()
_edgellm_verify_text("installed token-ID text replay"
  "${_ids_text_out}" "${_ids_text_err}"
  "${_decoded_sha}" "${_output_bytes}" "${_expected_stats}")

# Loaded library diagnostic: the installed CLI must load its bundled libmlx.
execute_process(
  COMMAND ${_env} DYLD_PRINT_LIBRARIES=1 "${_cli}" --version
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _version_rc
  OUTPUT_VARIABLE _version_out
  ERROR_VARIABLE _version_err)
if(NOT _version_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen CLI --version failed (${_version_rc})")
endif()
file(REAL_PATH "${_libmlx}" _real_libmlx)
string(FIND "${_version_err}" "${_libmlx}" _loaded_pos)
if(_loaded_pos EQUAL -1)
  string(FIND "${_version_err}" "${_real_libmlx}" _loaded_pos)
endif()
if(_loaded_pos EQUAL -1)
  message(FATAL_ERROR
    "installed Qwen CLI did not load ${_libmlx} from the relocated prefix")
endif()

# Withhold required resources in disposable prefixes and require failure,
# restoring each resource for the successful rerun.
set(_disposable "${EDGELLM_WORK_DIR}/disposable-prefix")
file(MAKE_DIRECTORY "${_disposable}")
file(COPY "${_moved}/" DESTINATION "${_disposable}/")
set(_disposable_cli "${_disposable}/bin/edgellm")
set(_disposable_env
  /usr/bin/env -i
  "PATH=${_disposable}/bin"
  "HOME=${_empty}"
  "TMPDIR=${_scratch_tmp}")

set(_disposable_lib "${_disposable}/lib/libmlx.dylib")
file(RENAME "${_disposable_lib}" "${_disposable_lib}.held")
execute_process(
  COMMAND ${_disposable_env} "${_disposable_cli}" --version
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _no_lib_rc
  OUTPUT_QUIET ERROR_QUIET)
file(RENAME "${_disposable_lib}.held" "${_disposable_lib}")
if("${_no_lib_rc}" STREQUAL "0")
  message(FATAL_ERROR
    "libmlx negative control failed: CLI succeeded without libmlx.dylib")
endif()
execute_process(
  COMMAND ${_disposable_env} "${_disposable_cli}" --version
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _restored_lib_rc
  OUTPUT_QUIET ERROR_QUIET)
if(NOT _restored_lib_rc EQUAL 0)
  message(FATAL_ERROR "CLI failed after restoring bundled libmlx.dylib")
endif()

set(_disposable_metallib "${_disposable}/lib/mlx.metallib")
file(RENAME "${_disposable_metallib}" "${_disposable_metallib}.held")
set(_no_metal_out "${EDGELLM_WORK_DIR}/no-metallib.out")
set(_no_metal_err "${EDGELLM_WORK_DIR}/no-metallib.err")
execute_process(
  COMMAND ${_disposable_env} "${_disposable_cli}" generate
    --model "${QWEN25_MODEL_ROOT}"
    --tokens "[100]" --max-new-tokens 1 --greedy
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _no_metal_rc
  OUTPUT_FILE "${_no_metal_out}"
  ERROR_FILE "${_no_metal_err}")
file(RENAME "${_disposable_metallib}.held" "${_disposable_metallib}")
if("${_no_metal_rc}" STREQUAL "0")
  message(FATAL_ERROR
    "metallib negative control failed: generation succeeded without "
    "mlx.metallib")
endif()
set(_restored_out "${EDGELLM_WORK_DIR}/restored.out")
set(_restored_err "${EDGELLM_WORK_DIR}/restored.err")
execute_process(
  COMMAND ${_disposable_env} "${_disposable_cli}" generate
    --model "${QWEN25_MODEL_ROOT}"
    --tokens "[100]" --max-new-tokens 1 --greedy
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _restored_metal_rc
  OUTPUT_FILE "${_restored_out}"
  ERROR_FILE "${_restored_err}")
if(NOT _restored_metal_rc EQUAL 0)
  message(FATAL_ERROR
    "generation failed after restoring bundled mlx.metallib (${_restored_metal_rc})")
endif()
file(SIZE "${_restored_out}" _restored_size)
if(_restored_size LESS 2)
  message(FATAL_ERROR "restored generation wrote no token ID")
endif()

# A disposable model view missing tokenizer resources fails before forward;
# restoring the six locked text files lets the text command succeed.
set(_view "${EDGELLM_WORK_DIR}/tokenizer-view")
file(MAKE_DIRECTORY "${_view}")
foreach(_name IN ITEMS config.json model.safetensors
    model.safetensors.index.json)
  execute_process(
    COMMAND /bin/ln -s "${_model_root}/${_name}" "${_view}/${_name}"
    RESULT_VARIABLE _ln_rc)
  if(NOT _ln_rc EQUAL 0)
    message(FATAL_ERROR "cannot create model view symlink for ${_name}")
  endif()
endforeach()
set(_no_tok_out "${EDGELLM_WORK_DIR}/no-tokenizer.out")
set(_no_tok_err "${EDGELLM_WORK_DIR}/no-tokenizer.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate --model "${_view}"
    --prompt "hi" --max-new-tokens 1 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _no_tok_rc
  OUTPUT_FILE "${_no_tok_out}"
  ERROR_FILE "${_no_tok_err}")
file(SIZE "${_no_tok_out}" _no_tok_size)
if(_no_tok_rc EQUAL 0 OR NOT _no_tok_size EQUAL 0)
  message(FATAL_ERROR "missing tokenizer resources were accepted")
endif()
file(READ "${_no_tok_err}" _no_tok_err_text)
string(FIND "${_no_tok_err_text}" "stats:" _no_tok_stats_pos)
if(NOT _no_tok_stats_pos EQUAL -1)
  message(FATAL_ERROR "missing tokenizer resources reached generation")
endif()
foreach(_name IN ITEMS added_tokens.json merges.txt
    special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json)
  execute_process(
    COMMAND /bin/ln -s "${_model_root}/${_name}" "${_view}/${_name}"
    RESULT_VARIABLE _ln_rc)
  if(NOT _ln_rc EQUAL 0)
    message(FATAL_ERROR "cannot create tokenizer view symlink for ${_name}")
  endif()
endforeach()
set(_tok_out "${EDGELLM_WORK_DIR}/tokenizer-restored.out")
set(_tok_err "${EDGELLM_WORK_DIR}/tokenizer-restored.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate --model "${_view}"
    --prompt "hi" --max-new-tokens 1 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _tok_rc
  OUTPUT_FILE "${_tok_out}"
  ERROR_FILE "${_tok_err}")
if(NOT _tok_rc EQUAL 0)
  message(FATAL_ERROR
    "text generation failed after restoring tokenizer resources (${_tok_rc})")
endif()
file(READ "${_tok_err}" _tok_err_text)
string(FIND "${_tok_err_text}" "prompt_tokens=30 emitted=1 forward_calls=1"
  _tok_stats_pos)
if(_tok_stats_pos EQUAL -1)
  message(FATAL_ERROR
    "restored tokenizer generation stats mismatch:\n${_tok_err_text}")
endif()

# A directory containing only the lock staged as manifest.json is invalid: it
# must fail before any forward call.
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
  message(FATAL_ERROR "manifest-only invalid root wrote stdout")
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
