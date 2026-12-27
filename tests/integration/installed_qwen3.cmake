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

# T-M1-10 installed Qwen3-4B CLI gate.
#
# Installs the Apple build into a fresh prefix, relocates it, and runs the
# accepted Qwen3 chat command from an unrelated empty directory with only the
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
    QWEN3_MODEL_ROOT
    QWEN3_CASES
    QWEN3_LOCK
    EDGELLM_STREAM_PROBE
    EDGELLM_BUNDLE_MLX
    EDGELLM_MLX_LIBRARY_SHA256
    EDGELLM_MLX_METALLIB_SHA256)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "installed_qwen3: ${_var} must be defined")
  endif()
endforeach()

foreach(_required IN ITEMS QWEN3_MODEL_ROOT QWEN3_CASES QWEN3_LOCK
    EDGELLM_STREAM_PROBE)
  if("${${_required}}" STREQUAL "" OR NOT EXISTS "${${_required}}")
    message(FATAL_ERROR
      "installed_qwen3: ${_required} must name an existing path "
      "(got '${${_required}}')")
  endif()
endforeach()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "installed_qwen3: refusing to remove an empty or root dir "
    "(prefix=${EDGELLM_PREFIX_DIR}, work=${EDGELLM_WORK_DIR})")
endif()

if(NOT EXISTS "${EDGELLM_BUILD_DIR}")
  message(FATAL_ERROR "build directory missing: ${EDGELLM_BUILD_DIR}")
endif()

file(REMOVE_RECURSE "${EDGELLM_PREFIX_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_PREFIX_DIR}")
file(REMOVE_RECURSE "${EDGELLM_WORK_DIR}")
file(MAKE_DIRECTORY "${EDGELLM_WORK_DIR}")

function(_edgellm_install_qwen3 prefix)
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

_edgellm_install_qwen3("${EDGELLM_PREFIX_DIR}")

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
set(_env
  /usr/bin/env -i
  "PATH=${_moved}/bin"
  "HOME=${_empty}"
  "TMPDIR=${_scratch_tmp}")
foreach(_python IN ITEMS python python3)
  execute_process(
    COMMAND ${_env} "${_python}" --version
    RESULT_VARIABLE _python_rc
    OUTPUT_QUIET ERROR_QUIET)
  if(_python_rc EQUAL 0)
    message(FATAL_ERROR "${_python} resolved despite a cleared PATH")
  endif()
endforeach()

get_filename_component(_model_root "${QWEN3_MODEL_ROOT}" REALPATH)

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

_edgellm_check_root("${_model_root}" "${QWEN3_LOCK}" "checkpoint before run")

file(SHA256 "${QWEN3_LOCK}" _lock_file_sha)
file(READ "${QWEN3_LOCK}" _lock_json)
string(JSON _lock_id GET "${_lock_json}" "id")
string(JSON _lock_revision GET "${_lock_json}" "revision" "resolved_commit")
string(JSON _lock_template_sha GET "${_lock_json}" "tokenizer" "template" "sha256")
string(JSON _lock_config_sha GET "${_lock_json}" "digests" "config_sha256")
if(NOT _lock_id STREQUAL "qwen3-4b-4bit")
  message(FATAL_ERROR "installed_qwen3: lock is not the Qwen3-4B recipe")
endif()
if(NOT _lock_revision STREQUAL "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25")
  message(FATAL_ERROR "installed_qwen3: unexpected Qwen3 model revision")
endif()

function(_edgellm_receipt_identity_ok receipt_json lock_sha lock_revision
    lock_template_sha lock_config_sha out_var)
  string(JSON _profile GET "${receipt_json}" "profile")
  string(JSON _receipt_lock GET "${receipt_json}" "identities" "lock_sha256")
  string(JSON _receipt_revision GET "${receipt_json}" "model_revision")
  string(JSON _receipt_template GET "${receipt_json}" "identities" "template_sha256")
  string(JSON _receipt_config GET "${receipt_json}" "identities" "config_sha256")
  if(_profile STREQUAL "qwen3-4b-4bit"
      AND _receipt_lock STREQUAL lock_sha
      AND _receipt_revision STREQUAL lock_revision
      AND _receipt_template STREQUAL lock_template_sha
      AND _receipt_config STREQUAL lock_config_sha)
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

set(_receipt_path "${QWEN3_CASES}/false/cli.json")
set(_prompt_ids_path "${QWEN3_CASES}/false/prompt-ids.json")
if(NOT EXISTS "${_receipt_path}" OR NOT EXISTS "${_prompt_ids_path}")
  message(FATAL_ERROR
    "installed_qwen3: frozen Qwen3 reference receipt missing under ${QWEN3_CASES}/false")
endif()
file(READ "${_receipt_path}" _receipt_json)
_edgellm_receipt_identity_ok("${_receipt_json}" "${_lock_file_sha}"
  "${_lock_revision}" "${_lock_template_sha}" "${_lock_config_sha}"
  _receipt_ok)
if(NOT _receipt_ok)
  message(FATAL_ERROR
    "installed_qwen3: reference receipt identity does not match the Qwen3 lock")
endif()
if(DEFINED QWEN25_CASES AND NOT "${QWEN25_CASES}" STREQUAL ""
    AND EXISTS "${QWEN25_CASES}/acceptance/cli.json")
  file(READ "${QWEN25_CASES}/acceptance/cli.json" _foreign_receipt)
  _edgellm_receipt_identity_ok("${_foreign_receipt}" "${_lock_file_sha}"
    "${_lock_revision}" "${_lock_template_sha}" "${_lock_config_sha}"
    _foreign_ok)
  if(_foreign_ok)
    message(FATAL_ERROR
      "installed_qwen3: Qwen2.5 receipt unexpectedly matched the Qwen3 identity")
  endif()
endif()
string(JSON _decoded_sha GET "${_receipt_json}" "field_hashes" "decoded_utf8_sha256")
string(JSON _input_sha GET "${_receipt_json}" "field_hashes" "input_ids_sha256")
string(JSON _rendered_sha GET "${_receipt_json}" "field_hashes" "rendered_utf8_sha256")
string(JSON _output_count GET "${_receipt_json}" "output_count")
string(JSON _output_bytes GET "${_receipt_json}" "output_byte_count")
string(JSON _finish_reason GET "${_receipt_json}" "finish_reason")
string(JSON _forward_calls GET "${_receipt_json}" "forward_calls")
string(JSON _input_count LENGTH "${_receipt_json}" "input_ids")
file(READ "${_prompt_ids_path}" _prompt_ids_text)
string(JSON _prompt_ids_count LENGTH "${_prompt_ids_text}")
if(NOT _input_count EQUAL 17 OR NOT _prompt_ids_count EQUAL 17)
  message(FATAL_ERROR "expected 17 prompt IDs in the frozen Qwen3 receipt")
endif()
if(NOT _input_sha STREQUAL "13183deb4e5fdad6bd50635026520b5bec253f248f0891b3650d4bf2a6252dcd")
  message(FATAL_ERROR "Qwen3 default input ID digest mismatch")
endif()
if(NOT _rendered_sha STREQUAL "8c7fe493fae706553f415628cf03ce52322f7435024cde60ee5329ddf84f0353")
  message(FATAL_ERROR "Qwen3 default rendered UTF-8 digest mismatch")
endif()
string(JSON _generated_count LENGTH "${_receipt_json}" "generated_ids")
if(NOT _generated_count EQUAL _output_count)
  message(FATAL_ERROR "receipt generated_ids count != output_count")
endif()

# Thinking-on template receipt is independently validated without changing the
# public CLI (it has no thinking flag).
set(_thinking_receipt_path "${QWEN3_CASES}/true/cli.json")
if(NOT EXISTS "${_thinking_receipt_path}")
  message(FATAL_ERROR "installed_qwen3: thinking-on reference receipt missing")
endif()
file(READ "${_thinking_receipt_path}" _thinking_json)
_edgellm_receipt_identity_ok("${_thinking_json}" "${_lock_file_sha}"
  "${_lock_revision}" "${_lock_template_sha}" "${_lock_config_sha}"
  _thinking_ok)
if(NOT _thinking_ok)
  message(FATAL_ERROR "thinking-on receipt identity mismatch")
endif()
string(JSON _thinking_input_sha GET "${_thinking_json}" "field_hashes" "input_ids_sha256")
string(JSON _thinking_rendered_sha GET "${_thinking_json}" "field_hashes" "rendered_utf8_sha256")
string(JSON _thinking_input_count LENGTH "${_thinking_json}" "input_ids")
if(NOT _thinking_input_count EQUAL 13 OR
    NOT _thinking_input_sha STREQUAL "55dfe4d96a26290852d039292349d8bb88ffd744586565d12b99b5c49281f748" OR
    NOT _thinking_rendered_sha STREQUAL "9deee8d9181836ed15337314f641ad79367d8505730ddd41aa0d473705a2ff6f")
  message(FATAL_ERROR "thinking-on receipt input/rendered identity mismatch")
endif()

set(_expected_stats
  "stats: prompt_tokens=17 emitted=${_output_count} forward_calls=${_forward_calls} status=${_finish_reason}")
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

# Streamed acceptance command against the relocated, offline installation.
set(_acceptance_out "${EDGELLM_WORK_DIR}/acceptance.out")
set(_acceptance_err "${EDGELLM_WORK_DIR}/acceptance.err")
execute_process(
  COMMAND "${EDGELLM_STREAM_PROBE}"
    "${_cli}" "${_moved}/bin" "${_empty}" "${_scratch_tmp}"
    "${_acceptance_out}" "${_acceptance_err}" --
    generate --model "${QWEN3_MODEL_ROOT}/"
    --prompt "explain how kv cache works"
    --max-new-tokens 256 --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _probe_rc
  OUTPUT_VARIABLE _probe_out
  ERROR_VARIABLE _probe_err)
if(NOT _probe_rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen3 chat stream probe failed (${_probe_rc}) "
    "marker='${_probe_out}' error='${_probe_err}'")
endif()
string(STRIP "${_probe_out}" _probe_trimmed)
if(NOT _probe_trimmed STREQUAL "first_byte_alive=1 child_exit=0")
  message(FATAL_ERROR
    "installed Qwen3 chat did not stream before exit: ${_probe_out}")
endif()
_edgellm_verify_text("installed Qwen3 acceptance"
  "${_acceptance_out}" "${_acceptance_err}"
  "${_decoded_sha}" "${_output_bytes}" "${_expected_stats}")

set(_greedy_out "${EDGELLM_WORK_DIR}/greedy.out")
set(_greedy_err "${EDGELLM_WORK_DIR}/greedy.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --prompt "explain how kv cache works"
    --max-new-tokens 256 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _greedy_rc
  OUTPUT_FILE "${_greedy_out}"
  ERROR_FILE "${_greedy_err}")
if(NOT _greedy_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen3 --greedy command failed (${_greedy_rc})")
endif()
_edgellm_verify_text("installed Qwen3 explicit greedy"
  "${_greedy_out}" "${_greedy_err}"
  "${_decoded_sha}" "${_output_bytes}" "${_expected_stats}")

set(_prompt_ids_out "${EDGELLM_WORK_DIR}/prompt-ids-mode.out")
set(_prompt_ids_err "${EDGELLM_WORK_DIR}/prompt-ids-mode.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --prompt "explain how kv cache works"
    --max-new-tokens 256
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _prompt_ids_rc
  OUTPUT_FILE "${_prompt_ids_out}"
  ERROR_FILE "${_prompt_ids_err}")
if(NOT _prompt_ids_rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen3 --prompt without --text failed (${_prompt_ids_rc})")
endif()
_edgellm_verify_ids("installed Qwen3 prompt without text"
  "${_prompt_ids_out}" "${_prompt_ids_err}" "${_expected_id_text}"
  "${_expected_stats}")

set(_ids_out "${EDGELLM_WORK_DIR}/ids.out")
set(_ids_err "${EDGELLM_WORK_DIR}/ids.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --tokens "${_prompt_ids_text}"
    --max-new-tokens 256 --greedy
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _ids_rc
  OUTPUT_FILE "${_ids_out}"
  ERROR_FILE "${_ids_err}")
if(NOT _ids_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen3 token-ID replay failed (${_ids_rc})")
endif()
_edgellm_verify_ids("installed Qwen3 token-ID replay"
  "${_ids_out}" "${_ids_err}" "${_expected_id_text}" "${_expected_stats}")

set(_ids_text_out "${EDGELLM_WORK_DIR}/ids-text.out")
set(_ids_text_err "${EDGELLM_WORK_DIR}/ids-text.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --tokens "${_prompt_ids_text}"
    --max-new-tokens 256 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _ids_text_rc
  OUTPUT_FILE "${_ids_text_out}"
  ERROR_FILE "${_ids_text_err}")
if(NOT _ids_text_rc EQUAL 0)
  message(FATAL_ERROR
    "installed Qwen3 token-ID --text replay failed (${_ids_text_rc})")
endif()
_edgellm_verify_text("installed Qwen3 token-ID text replay"
  "${_ids_text_out}" "${_ids_text_err}"
  "${_decoded_sha}" "${_output_bytes}" "${_expected_stats}")

# Token replay of the 16 repeated IDs used by the M1.07 historical case. The
# installed CLI performs a full 16-token prefill (the supported serving
# schedule); the historical 15+1 split-prefill tie is frozen in T-M1-10.bf16.
set(_near_tie_out "${EDGELLM_WORK_DIR}/near-tie.out")
set(_near_tie_err "${EDGELLM_WORK_DIR}/near-tie.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --tokens "[100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100]"
    --max-new-tokens 4 --greedy
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _near_tie_rc
  OUTPUT_FILE "${_near_tie_out}"
  ERROR_FILE "${_near_tie_err}")
if(NOT _near_tie_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen3 near-tie token replay failed (${_near_tie_rc})")
endif()
_edgellm_verify_ids("installed Qwen3 near-tie input full prefill"
  "${_near_tie_out}" "${_near_tie_err}" "804\n198\n220\n220\n"
  "stats: prompt_tokens=16 emitted=4 forward_calls=4 status=max_tokens")

# EOS terminal ID is retained once and hidden from rendered text; Unicode
# bytes are preserved.
set(_eos_out "${EDGELLM_WORK_DIR}/eos.out")
set(_eos_err "${EDGELLM_WORK_DIR}/eos.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --prompt "hi" --max-new-tokens 32 --greedy --text
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _eos_rc
  OUTPUT_FILE "${_eos_out}"
  ERROR_FILE "${_eos_err}")
if(NOT _eos_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen3 EOS command failed (${_eos_rc})")
endif()
_edgellm_verify_text("installed Qwen3 EOS text"
  "${_eos_out}" "${_eos_err}"
  "f878bc27bef5262a4e3c8e42d58af3f0669809dfef4a09be9e313aa87cbe25b5"
  "36"
  "stats: prompt_tokens=13 emitted=12 forward_calls=12 status=eos")

# Stop on the final token wins over the output cap.
set(_stop_out "${EDGELLM_WORK_DIR}/stop.out")
set(_stop_err "${EDGELLM_WORK_DIR}/stop.err")
execute_process(
  COMMAND ${_env} "${_cli}" generate
    --model "${QWEN3_MODEL_ROOT}"
    --tokens "${_prompt_ids_text}"
    --max-new-tokens 2 --text --stop " Cache"
  WORKING_DIRECTORY "${_empty}"
  RESULT_VARIABLE _stop_rc
  OUTPUT_FILE "${_stop_out}"
  ERROR_FILE "${_stop_err}")
if(NOT _stop_rc EQUAL 0)
  message(FATAL_ERROR "installed Qwen3 stop command failed (${_stop_rc})")
endif()
file(READ "${_stop_out}" _stop_hex HEX)
if(NOT _stop_hex STREQUAL "4b56")
  message(FATAL_ERROR "installed Qwen3 stop stdout hex '${_stop_hex}' != '4b56'")
endif()
file(READ "${_stop_err}" _stop_err_text)
string(STRIP "${_stop_err_text}" _stop_trimmed)
if(NOT _stop_trimmed STREQUAL
    "stats: prompt_tokens=17 emitted=2 forward_calls=2 status=stop")
  message(FATAL_ERROR "installed Qwen3 stop stats mismatch: ${_stop_err_text}")
endif()

# Mismatched recipe/root negative controls: a manifest-only directory and a
# view with a Qwen2.5 config must fail before generation.
set(_bad_root "${EDGELLM_WORK_DIR}/manifest-only")
file(MAKE_DIRECTORY "${_bad_root}")
file(COPY "${QWEN3_LOCK}" DESTINATION "${_bad_root}")
file(RENAME "${_bad_root}/qwen3-4b.json" "${_bad_root}/manifest.json")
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
if(_bad_rc EQUAL 0 OR NOT _bad_out_hex STREQUAL "")
  message(FATAL_ERROR "manifest-only invalid root was accepted or wrote stdout")
endif()
string(FIND "${_bad_err_text}" "stats:" _bad_stats)
if(NOT _bad_stats EQUAL -1)
  message(FATAL_ERROR "manifest-only invalid root reached generation")
endif()

if(DEFINED QWEN25_MODEL_ROOT AND NOT "${QWEN25_MODEL_ROOT}" STREQUAL "")
  set(_wrong_view "${EDGELLM_WORK_DIR}/qwen25-view")
  file(MAKE_DIRECTORY "${_wrong_view}")
  file(CREATE_LINK "${QWEN25_MODEL_ROOT}/config.json"
    "${_wrong_view}/config.json" SYMBOLIC)
  execute_process(
    COMMAND ${_env} "${_cli}" generate --model "${_wrong_view}"
      --prompt "hi" --max-new-tokens 1 --text
    WORKING_DIRECTORY "${_empty}"
    RESULT_VARIABLE _wrong_rc
    OUTPUT_VARIABLE _wrong_out
    ERROR_VARIABLE _wrong_err)
  if(_wrong_rc EQUAL 0 OR NOT _wrong_out STREQUAL "")
    message(FATAL_ERROR "Qwen2.5 config view was accepted by Qwen3 CLI")
  endif()
  string(FIND "${_wrong_err}" "stats:" _wrong_stats)
  if(NOT _wrong_stats EQUAL -1)
    message(FATAL_ERROR "Qwen2.5 config view reached generation")
  endif()
endif()

_edgellm_check_root("${_model_root}" "${QWEN3_LOCK}" "checkpoint after run")

message(STATUS
  "T-M1-10 installed Qwen3 CLI passed (prefix=${_moved}, "
  "output_bytes=${_output_bytes}, emitted=${_output_count})")
