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

# T-M2-06.probe installed capability probe gate.
#
# Installs and relocates the CLI, then verifies the JSON probe output for the
# built-in backend IDs, actual device rows, and the negotiated verified-model
# capabilities. Device-only probes perform no checkpoint load. Forced unknown
# backends, unsupported precision and unsupported model/backend tuples fail
# closed with unsupported_capability (exit 4) and empty stdout with no dispatch.
# The model root must remain byte-identical after every probe or generate run.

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
    message(FATAL_ERROR "probe: ${_var} must be defined")
  endif()
endforeach()

if("${EDGELLM_PREFIX_DIR}" STREQUAL ""
    OR "${EDGELLM_WORK_DIR}" STREQUAL ""
    OR "${EDGELLM_PREFIX_DIR}" STREQUAL "/"
    OR "${EDGELLM_WORK_DIR}" STREQUAL "/")
  message(FATAL_ERROR
    "probe: refusing to remove an empty or root dir "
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

# A synthetic Qwen recipe fixture (not a full real checkpoint) exercises the
# unsupported model/backend tuple without touching any private snapshot.
set(_qwen_fixture "${EDGELLM_WORK_DIR}/qwen3-fixture")
file(MAKE_DIRECTORY "${_qwen_fixture}/weights")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/qwen3/manifest.json"
  DESTINATION "${_qwen_fixture}")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/qwen3/weights/index.json"
  DESTINATION "${_qwen_fixture}/weights")
file(COPY "${EDGELLM_SOURCE_DIR}/fixtures/qwen3/weights/tensors.bin"
  DESTINATION "${_qwen_fixture}/weights")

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

function(run_probe label out_var err_var rc_var)
  execute_process(
    COMMAND ${_env} "${_cli}" probe ${ARGN}
    WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err)
  set(${out_var} "${_out}" PARENT_SCOPE)
  set(${err_var} "${_err}" PARENT_SCOPE)
  set(${rc_var} "${_rc}" PARENT_SCOPE)
endfunction()

function(json_get json key out_var)
  string(JSON _value GET "${json}" ${ARGN})
  set(${out_var} "${_value}" PARENT_SCOPE)
endfunction()

function(array_contains json path out_var needle)
  string(JSON _len LENGTH "${json}" ${path})
  set(_found OFF)
  if(_len GREATER 0)
    math(EXPR _last "${_len} - 1")
    foreach(_index RANGE ${_last})
      string(JSON _item GET "${json}" ${path} ${_index})
      if(_item STREQUAL needle)
        set(_found ON)
      endif()
    endforeach()
  endif()
  set(${out_var} ${_found} PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# 1. Device-only probe: built-in IDs and probed device rows, no model.
# ---------------------------------------------------------------------------
run_probe("device probe" _out _err _rc)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "probe failed (${_rc})\nstderr:\n${_err}")
endif()
array_contains("${_out}" builtins _has_mock "mock")
array_contains("${_out}" builtins _has_cpu "cpu_ref")
array_contains("${_out}" builtins _has_mlx "mlx")
if(NOT _has_mock OR NOT _has_cpu)
  message(FATAL_ERROR "probe builtins missing mock/cpu_ref:\n${_out}")
endif()
if(EDGELLM_MLX_ENABLED)
  if(NOT _has_mlx)
    message(FATAL_ERROR "MLX build probe lacks the mlx builtin:\n${_out}")
  endif()
else()
  if(_has_mlx)
    message(FATAL_ERROR "portable probe unexpectedly lists mlx:\n${_out}")
  endif()
endif()
string(JSON _backend_count LENGTH "${_out}" backends)
if(_backend_count LESS 2)
  message(FATAL_ERROR "probe returned too few backends:\n${_out}")
endif()
set(_saw_mock_rows OFF)
set(_saw_cpu_rows OFF)
math(EXPR _backend_last "${_backend_count} - 1")
foreach(_index RANGE ${_backend_last})
  string(JSON _id GET "${_out}" backends ${_index} id)
  string(JSON _row_context GET "${_out}" backends ${_index} rows 0 max_context)
  string(JSON _row_dtype GET "${_out}" backends ${_index} rows 0 dtype)
  string(JSON _row_batch GET "${_out}" backends ${_index} rows 0 max_batch)
  if(_id STREQUAL "mock" OR _id STREQUAL "cpu_ref")
    if(NOT _row_context EQUAL 64 OR NOT _row_dtype STREQUAL "fp32"
        OR NOT _row_batch EQUAL 1)
      message(FATAL_ERROR "unexpected ${_id} device row:\n${_out}")
    endif()
    if(_id STREQUAL "mock")
      set(_saw_mock_rows ON)
    else()
      set(_saw_cpu_rows ON)
    endif()
  endif()
endforeach()
if(NOT _saw_mock_rows OR NOT _saw_cpu_rows)
  message(FATAL_ERROR "probe did not report mock/cpu_ref device rows:\n${_out}")
endif()

if(EDGELLM_MLX_ENABLED)
  run_probe("mlx device probe" _mlx_out _mlx_err _mlx_rc --backend mlx)
  if(NOT _mlx_rc EQUAL 0)
    message(FATAL_ERROR "mlx probe failed (${_mlx_rc}): ${_mlx_err}")
  endif()
  string(JSON _mlx_rows LENGTH "${_mlx_out}" backends 0 rows)
  string(JSON _mlx_context GET "${_mlx_out}" backends 0 rows 0 max_context)
  string(JSON _mlx_dtype0 GET "${_mlx_out}" backends 0 rows 0 dtype)
  string(JSON _mlx_dtype1 GET "${_mlx_out}" backends 0 rows 1 dtype)
  string(JSON _mlx_dtype2 GET "${_mlx_out}" backends 0 rows 2 dtype)
  if(NOT _mlx_rows EQUAL 3 OR NOT _mlx_context EQUAL 16384
      OR NOT _mlx_dtype0 STREQUAL "fp32" OR NOT _mlx_dtype1 STREQUAL "fp16"
      OR NOT _mlx_dtype2 STREQUAL "bf16")
    message(FATAL_ERROR "unexpected MLX device rows:\n${_mlx_out}")
  endif()
else()
  run_probe("forced mlx on portable" _out _err _rc --backend mlx)
  if(_rc EQUAL 0 OR NOT _out STREQUAL "")
    message(FATAL_ERROR "forced mlx probe unexpectedly succeeded on portable")
  endif()
  if(NOT _rc EQUAL 4)
    message(FATAL_ERROR "forced mlx probe returned ${_rc}, expected 4")
  endif()
endif()

# ---------------------------------------------------------------------------
# 2. Verified tiny model details and unchanged model root.
# ---------------------------------------------------------------------------
hash_tree("${_fixture}" _tiny_before)
foreach(_backend IN ITEMS cpu_ref mock)
  run_probe("tiny probe ${_backend}" _out _err _rc
    --backend ${_backend} --model ./tiny-gqa --kv-dtype fp32)
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "tiny probe ${_backend} failed (${_rc}): ${_err}")
  endif()
  string(JSON _lock GET "${_out}" model lock)
  string(JSON _resolved GET "${_out}" model resolved)
  string(JSON _arch GET "${_out}" model architecture)
  string(JSON _model_backend GET "${_out}" model backend)
  string(JSON _kv GET "${_out}" model kv)
  string(JSON _batch GET "${_out}" model batch)
  string(JSON _context GET "${_out}" model context)
  string(JSON _query GET "${_out}" model query)
  string(JSON _tokenizer GET "${_out}" model tokenizer_verified)
  string(JSON _template GET "${_out}" model template_verified)
  string(JSON _text GET "${_out}" model text_available)
  if(NOT _lock STREQUAL "tiny-gqa" OR NOT _resolved STREQUAL "ON"
      OR NOT _arch STREQUAL "tiny-gqa" OR NOT _model_backend STREQUAL "${_backend}"
      OR NOT _kv STREQUAL "fp32" OR NOT _batch EQUAL 1
      OR NOT _context EQUAL 64 OR NOT _query EQUAL 64
      OR NOT _tokenizer STREQUAL "ON" OR NOT _template STREQUAL "ON"
      OR NOT _text STREQUAL "ON")
    message(FATAL_ERROR "unexpected tiny probe details (${_backend}):\n${_out}")
  endif()
endforeach()
hash_tree("${_fixture}" _tiny_after)
if(NOT _tiny_before STREQUAL _tiny_after)
  message(FATAL_ERROR "tiny model root changed during probe runs")
endif()

# Default backend selection for the tiny recipe is cpu_ref.
run_probe("tiny default" _out _err _rc --model ./tiny-gqa)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "default tiny probe failed (${_rc}): ${_err}")
endif()
string(JSON _default_backend GET "${_out}" model backend)
if(NOT _default_backend STREQUAL "cpu_ref")
  message(FATAL_ERROR "default tiny backend was ${_default_backend}")
endif()

# ---------------------------------------------------------------------------
# 3. Typed rejections: unknown backend and unsupported precision.
# ---------------------------------------------------------------------------
run_probe("unknown backend" _out _err _rc --backend no_such)
if(_rc EQUAL 0 OR NOT _out STREQUAL "" OR NOT _rc EQUAL 4)
  message(FATAL_ERROR "unknown backend gave rc=${_rc} out=[${_out}]")
endif()

run_probe("unsupported precision probe" _out _err _rc
  --backend cpu_ref --model ./tiny-gqa --kv-dtype fp16)
if(_rc EQUAL 0 OR NOT _out STREQUAL "" OR NOT _rc EQUAL 4)
  message(FATAL_ERROR "unsupported precision probe gave rc=${_rc} out=[${_out}]")
endif()

execute_process(
  COMMAND ${_env} EDGELLM_EXECUTION_RECEIPT=1
    "${_cli}" generate --model ./tiny-gqa --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy --kv-dtype fp16
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _gen_rc
  OUTPUT_VARIABLE _gen_out
  ERROR_VARIABLE _gen_err)
if(NOT _gen_rc EQUAL 4 OR NOT _gen_out STREQUAL "")
  message(FATAL_ERROR
    "unsupported-precision generate gave rc=${_gen_rc} out=[${_gen_out}]")
endif()
string(FIND "${_gen_err}" "execution_receipt" _dispatch_pos)
if(NOT _dispatch_pos EQUAL -1)
  message(FATAL_ERROR
    "rejected tuple dispatched through the engine:\n${_gen_err}")
endif()

# ---------------------------------------------------------------------------
# 4. Qwen on CPU/mock fails closed with exit 4, empty stdout, zero dispatch.
# ---------------------------------------------------------------------------
hash_tree("${_qwen_fixture}" _qwen_before)
foreach(_backend IN ITEMS cpu_ref mock)
  run_probe("qwen on ${_backend}" _out _err _rc
    --backend ${_backend} --model ./qwen3-fixture)
  if(_rc EQUAL 0 OR NOT _out STREQUAL "" OR NOT _rc EQUAL 4)
    message(FATAL_ERROR
      "Qwen probe on ${_backend} gave rc=${_rc} out=[${_out}]")
  endif()
  execute_process(
    COMMAND ${_env} EDGELLM_EXECUTION_RECEIPT=1
      "${_cli}" generate --model ./qwen3-fixture --tokens "[1,2,3]"
      --max-new-tokens 2 --greedy --backend ${_backend}
    WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
    RESULT_VARIABLE _qwen_rc
    OUTPUT_VARIABLE _qwen_out
    ERROR_VARIABLE _qwen_err)
  if(NOT _qwen_rc EQUAL 4 OR NOT _qwen_out STREQUAL "")
    message(FATAL_ERROR
      "Qwen generate on ${_backend} gave rc=${_qwen_rc} out=[${_qwen_out}]")
  endif()
  string(FIND "${_qwen_err}" "execution_receipt" _qwen_dispatch)
  if(NOT _qwen_dispatch EQUAL -1)
    message(FATAL_ERROR
      "rejected Qwen tuple dispatched through the engine:\n${_qwen_err}")
  endif()
endforeach()
if(EDGELLM_MLX_ENABLED)
  execute_process(
    COMMAND ${_env} EDGELLM_EXECUTION_RECEIPT=1
      "${_cli}" generate --model ./qwen3-fixture --tokens "[1,2,3]"
      --max-new-tokens 2 --greedy --backend mlx
    WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
    RESULT_VARIABLE _qwen_mlx_rc
    OUTPUT_VARIABLE _qwen_mlx_out
    ERROR_VARIABLE _qwen_mlx_err)
  if(NOT _qwen_mlx_rc EQUAL 4 OR NOT _qwen_mlx_out STREQUAL "")
    message(FATAL_ERROR
      "unverified fixture accepted on mlx: rc=${_qwen_mlx_rc} out=[${_qwen_mlx_out}]")
  endif()
endif()
hash_tree("${_qwen_fixture}" _qwen_after)
if(NOT _qwen_before STREQUAL _qwen_after)
  message(FATAL_ERROR "Qwen fixture root changed during probe runs")
endif()

# ---------------------------------------------------------------------------
# 5. The ordinary tiny generation path still produces the fixed M1 bytes.
# ---------------------------------------------------------------------------
execute_process(
  COMMAND ${_env} "${_cli}" generate --model ./tiny-gqa --tokens "[1,2,3]"
    --max-new-tokens 2 --greedy
  WORKING_DIRECTORY "${EDGELLM_WORK_DIR}"
  RESULT_VARIABLE _tiny_rc
  OUTPUT_VARIABLE _tiny_out
  ERROR_VARIABLE _tiny_err)
if(NOT _tiny_rc EQUAL 0 OR NOT _tiny_out STREQUAL "153\n237\n")
  message(FATAL_ERROR
    "tiny generate after probe gave rc=${_tiny_rc} out=[${_tiny_out}] err=${_tiny_err}")
endif()

message(STATUS "T-M2-06.probe capability probe passed (mlx=${EDGELLM_MLX_ENABLED})")
