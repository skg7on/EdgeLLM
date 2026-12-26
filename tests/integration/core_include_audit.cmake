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

# T-M0-01 / T-M2-02 core include and linkage audit.
#
# The portable core, mock, CPU reference and CLI must not compile against MLX
# or Python headers, and the portable consumer must not link an accelerator or
# Python runtime. Only the MLX target (spikes/mlx and backends/mlx) may see
# MLX. The M2.02 extension also requires the four execution translation units
# to appear in the compile commands and inspects a standalone consumer of the
# public backend headers.
#
# The audit logic is a function so the two negative controls below can prove
# that a forbidden MLX entry and a missing execution translation unit are
# detected before the clean case is accepted.

cmake_minimum_required(VERSION 3.25)

# Sets `_AUDIT_OK`/`_AUDIT_REASON` in the caller's parent scope and returns
# from the enclosing audit function. Used only from `edgellm_core_audit_run`.
macro(_edgellm_audit_fail message)
  set(_AUDIT_OK FALSE PARENT_SCOPE)
  set(_AUDIT_REASON "${message}" PARENT_SCOPE)
  return()
endmacro()

# Scan dependency-list text (the output of `otool -L`, `readelf -d` or `ldd`).
# The scanner is a pure function of its input so the negative controls can feed
# synthetic text through the same code the clean case uses. Sets `_DEP_OK` and
# `_DEP_REASON` in the parent scope.
function(_edgellm_scan_dependencies links label)
  set(_DEP_OK FALSE PARENT_SCOPE)
  set(_DEP_REASON "not inspected" PARENT_SCOPE)
  if("${links}" MATCHES "[Ll]ibmlx|/mlx")
    set(_DEP_REASON "${label} links MLX:\n${links}" PARENT_SCOPE)
    return()
  endif()
  if("${links}" MATCHES "[Mm]etal")
    set(_DEP_REASON "${label} links Metal:\n${links}" PARENT_SCOPE)
    return()
  endif()
  if("${links}" MATCHES "[Aa]ccelerate")
    set(_DEP_REASON "${label} links Accelerate:\n${links}" PARENT_SCOPE)
    return()
  endif()
  if("${links}" MATCHES "[Pp]ython")
    set(_DEP_REASON "${label} links a Python runtime:\n${links}" PARENT_SCOPE)
    return()
  endif()
  set(_DEP_OK TRUE PARENT_SCOPE)
  set(_DEP_REASON "ok" PARENT_SCOPE)
endfunction()

# Scan the dependency list of an MLX-enabled Apple CLI. A direct-route CLI may
# link the locked MLX library and its Metal/Accelerate frameworks, but never a
# Python runtime; when an expected MLX library is supplied it must be linked.
function(_edgellm_scan_mlx_cli_dependencies links label expected_library)
  set(_OK FALSE PARENT_SCOPE)
  set(_REASON "not inspected" PARENT_SCOPE)
  if("${links}" MATCHES "[Pp]ython")
    set(_REASON "${label} links a Python runtime:\n${links}" PARENT_SCOPE)
    return()
  endif()
  if(NOT "${links}" MATCHES "[Ll]ibmlx|/mlx")
    set(_REASON "${label} does not link MLX:\n${links}" PARENT_SCOPE)
    return()
  endif()
  if(NOT "${expected_library}" STREQUAL "")
    string(FIND "${links}" "${expected_library}" _expected_pos)
    if(_expected_pos EQUAL -1)
      set(_REASON
        "${label} does not link the expected MLX library ${expected_library}:\n${links}"
        PARENT_SCOPE)
      return()
    endif()
  endif()
  set(_OK TRUE PARENT_SCOPE)
  set(_REASON "ok" PARENT_SCOPE)
endfunction()

# Scan undefined-symbol text (the output of `nm -u`). Pure for the same reason.
# Sets `_SYM_OK` and `_SYM_REASON` in the parent scope.
function(_edgellm_scan_undefined undefined label)
  set(_SYM_OK FALSE PARENT_SCOPE)
  set(_SYM_REASON "not inspected" PARENT_SCOPE)
  if("${undefined}" MATCHES "mlx|MLX")
    set(_SYM_REASON "${label} has an undefined MLX symbol:\n${undefined}"
      PARENT_SCOPE)
    return()
  endif()
  if("${undefined}" MATCHES "[Mm]etal")
    set(_SYM_REASON "${label} has an undefined Metal symbol:\n${undefined}"
      PARENT_SCOPE)
    return()
  endif()
  if("${undefined}" MATCHES "[Aa]ccelerate|cblas|vDSP|BNNS")
    set(_SYM_REASON
      "${label} has an undefined accelerator symbol:\n${undefined}"
      PARENT_SCOPE)
    return()
  endif()
  if("${undefined}" MATCHES "[Pp]ython|_Py")
    set(_SYM_REASON "${label} has an undefined Python symbol:\n${undefined}"
      PARENT_SCOPE)
    return()
  endif()
  set(_SYM_OK TRUE PARENT_SCOPE)
  set(_SYM_REASON "ok" PARENT_SCOPE)
endfunction()

# Inspect the dynamic dependencies of `binary`. Sets `_DEP_OK` and
# `_DEP_REASON` in the parent scope.
function(_edgellm_check_dependencies binary label)
  set(_DEP_OK FALSE PARENT_SCOPE)
  set(_DEP_REASON "not inspected" PARENT_SCOPE)
  if(NOT EXISTS "${binary}")
    set(_DEP_REASON "${label} is missing at ${binary}" PARENT_SCOPE)
    return()
  endif()

  if(APPLE)
    execute_process(
      COMMAND /usr/bin/otool -L "${binary}"
      RESULT_VARIABLE _link_rc
      OUTPUT_VARIABLE _links
      ERROR_VARIABLE _link_err)
  else()
    find_program(_EDGELLM_READELF NAMES readelf)
    if(_EDGELLM_READELF)
      execute_process(
        COMMAND "${_EDGELLM_READELF}" -d "${binary}"
        RESULT_VARIABLE _link_rc
        OUTPUT_VARIABLE _links
        ERROR_VARIABLE _link_err)
    else()
      execute_process(
        COMMAND ldd "${binary}"
        RESULT_VARIABLE _link_rc
        OUTPUT_VARIABLE _links
        ERROR_VARIABLE _link_err)
    endif()
  endif()
  if(NOT _link_rc EQUAL 0)
    set(_DEP_REASON "cannot inspect ${label}: ${_link_err}" PARENT_SCOPE)
    return()
  endif()

  _edgellm_scan_dependencies("${_links}" "${label}")
  if(NOT _DEP_OK)
    set(_DEP_REASON "${_DEP_REASON}" PARENT_SCOPE)
    return()
  endif()

  execute_process(
    COMMAND nm -u "${binary}"
    RESULT_VARIABLE _nm_rc
    OUTPUT_VARIABLE _undefined
    ERROR_VARIABLE _nm_err)
  if(NOT _nm_rc EQUAL 0)
    set(_DEP_REASON "cannot inspect undefined symbols of ${label}: ${_nm_err}"
      PARENT_SCOPE)
    return()
  endif()

  _edgellm_scan_undefined("${_undefined}" "${label}")
  if(NOT _SYM_OK)
    set(_DEP_REASON "${_SYM_REASON}" PARENT_SCOPE)
    return()
  endif()

  set(_DEP_OK TRUE PARENT_SCOPE)
  set(_DEP_REASON "ok" PARENT_SCOPE)
endfunction()

# Inspect the undefined symbols of a static archive. Static libraries carry no
# dynamic dependency list, so `nm -u` is the only portable evidence that the
# core translation units do not reach an accelerator or Python symbol.
function(_edgellm_check_undefined_symbols archive label)
  set(_SYM_OK FALSE PARENT_SCOPE)
  set(_SYM_REASON "not inspected" PARENT_SCOPE)
  if(NOT EXISTS "${archive}")
    set(_SYM_REASON "${label} is missing at ${archive}" PARENT_SCOPE)
    return()
  endif()
  execute_process(
    COMMAND nm -u "${archive}"
    RESULT_VARIABLE _nm_rc
    OUTPUT_VARIABLE _undefined
    ERROR_VARIABLE _nm_err)
  if(NOT _nm_rc EQUAL 0)
    set(_SYM_REASON "cannot inspect undefined symbols of ${label}: ${_nm_err}"
      PARENT_SCOPE)
    return()
  endif()
  _edgellm_scan_undefined("${_undefined}" "${label}")
  if(NOT _SYM_OK)
    set(_SYM_REASON "${_SYM_REASON}" PARENT_SCOPE)
    return()
  endif()
  set(_SYM_OK TRUE PARENT_SCOPE)
  set(_SYM_REASON "ok" PARENT_SCOPE)
endfunction()

# Runs the audit. On failure, sets `_AUDIT_OK` to FALSE and `_AUDIT_REASON` to
# the decoded reason in the parent scope; on success, `_AUDIT_OK` is TRUE.
function(edgellm_core_audit_run)
  cmake_parse_arguments(A ""
    "COMPILE_COMMANDS;EDGELLM_MLX;EDGELLM_MLX_INCLUDE_DIR;EDGELLM_CLI;EDGELLM_EXPECTED_MLX_LIBRARY;PORTABLE_CONSUMER;PORTABLE_CORE;PORTABLE_CONSUMER_SOURCE;PORTABLE_INCLUDE_DIR"
    "" ${ARGN})

  set(_AUDIT_OK FALSE PARENT_SCOPE)
  set(_AUDIT_REASON "audit did not complete" PARENT_SCOPE)

  foreach(_var IN ITEMS COMPILE_COMMANDS EDGELLM_CLI EDGELLM_MLX)
    if(NOT DEFINED A_${_var} OR "${A_${_var}}" STREQUAL "")
      _edgellm_audit_fail(
        "core_include_audit: ${_var} must be defined and non-empty")
    endif()
  endforeach()

  if(NOT EXISTS "${A_COMPILE_COMMANDS}")
    _edgellm_audit_fail(
      "compile_commands.json missing at ${A_COMPILE_COMMANDS}; configure with "
      "CMAKE_EXPORT_COMPILE_COMMANDS=ON")
  endif()

  set(_core_files
    "src/runtime/version.cpp"
    "apps/cli/main.cpp"
    "backends/mock/registration.cpp"
    "src/execution/registry.cpp"
    "src/execution/cpp_adapter.cpp"
    "src/execution/capabilities.cpp"
    "src/execution/descriptors.cpp"
    "src/execution/completion.cpp"
    "src/execution/device_worker.cpp"
    "src/execution/plan.cpp"
    "src/execution/reservation.cpp"
    "src/state/sequence_state.cpp")
  set(_execution_files
    "src/execution/registry.cpp"
    "src/execution/cpp_adapter.cpp"
    "src/execution/capabilities.cpp"
    "src/execution/descriptors.cpp"
    "src/execution/completion.cpp"
    "src/execution/device_worker.cpp"
    "src/execution/plan.cpp"
    "src/execution/reservation.cpp"
    "src/state/sequence_state.cpp")
  set(_core_seen "")
  set(_mlx_seen FALSE)
  set(_consumer_seen FALSE)

  # Private include directories live beside the portable `include/` directory
  # in the source tree. The consumer must compile through the portable path
  # alone.
  set(_portable_parent "")
  if(DEFINED A_PORTABLE_INCLUDE_DIR AND NOT "${A_PORTABLE_INCLUDE_DIR}" STREQUAL "")
    get_filename_component(_portable_parent "${A_PORTABLE_INCLUDE_DIR}/.." ABSOLUTE)
  endif()

  file(READ "${A_COMPILE_COMMANDS}" _json)
  string(JSON _entry_count LENGTH "${_json}")
  if(_entry_count LESS 1)
    _edgellm_audit_fail("compile_commands.json is empty")
  endif()

  math(EXPR _entry_last "${_entry_count} - 1")
  foreach(_index RANGE ${_entry_last})
    string(JSON _file GET "${_json}" ${_index} "file")
    string(JSON _command GET "${_json}" ${_index} "command")
    string(TOLOWER "${_command}" _command_lower)

    if(_file MATCHES "/(src|apps|backends)/" AND NOT _file MATCHES "/backends/mlx/")
      if(DEFINED A_EDGELLM_MLX_INCLUDE_DIR
          AND NOT "${A_EDGELLM_MLX_INCLUDE_DIR}" STREQUAL "")
        string(FIND "${_command}" "${A_EDGELLM_MLX_INCLUDE_DIR}" _mlx_pos)
        if(NOT _mlx_pos EQUAL -1)
          _edgellm_audit_fail(
            "core translation unit compiles against MLX:\n${_file}\n${_command}")
        endif()
      endif()
      if(_command_lower MATCHES "python")
        _edgellm_audit_fail(
          "core translation unit compiles against Python:\n${_file}\n${_command}")
      endif()
      if(_command_lower MATCHES "-lmlx|libmlx")
        _edgellm_audit_fail(
          "core translation unit links MLX:\n${_file}\n${_command}")
      endif()
      if(_command_lower MATCHES "-framework[ =]*(metal|accelerate)")
        _edgellm_audit_fail(
          "core translation unit links an Apple accelerator framework:\n"
          "${_file}\n${_command}")
      endif()
      foreach(_expected IN LISTS _core_files)
        string(FIND "${_file}" "${_expected}" _file_pos)
        if(NOT _file_pos EQUAL -1)
          list(APPEND _core_seen "${_expected}")
        endif()
      endforeach()
    endif()

    if(_file MATCHES "/(spikes|backends)/mlx/")
      set(_mlx_seen TRUE)
      if(DEFINED A_EDGELLM_MLX_INCLUDE_DIR
          AND NOT "${A_EDGELLM_MLX_INCLUDE_DIR}" STREQUAL "")
        string(FIND "${_command}" "${A_EDGELLM_MLX_INCLUDE_DIR}" _mlx_pos)
        if(_mlx_pos EQUAL -1)
          _edgellm_audit_fail(
            "MLX smoke does not compile against the locked MLX include dir:\n"
            "${_file}\n${_command}")
        endif()
      endif()
    endif()

    if(DEFINED A_PORTABLE_CONSUMER_SOURCE
        AND NOT "${A_PORTABLE_CONSUMER_SOURCE}" STREQUAL "")
      string(FIND "${_file}" "${A_PORTABLE_CONSUMER_SOURCE}" _consumer_pos)
      if(NOT _consumer_pos EQUAL -1)
        set(_consumer_seen TRUE)
        if(NOT "${_portable_parent}" STREQUAL "")
          string(FIND "${_command}" "${A_PORTABLE_INCLUDE_DIR}" _portable_pos)
          if(_portable_pos EQUAL -1)
            _edgellm_audit_fail(
              "backend header consumer does not compile against the portable "
              "include dir:\n${_file}\n${_command}")
          endif()
          foreach(_private IN ITEMS src backends)
            string(FIND "${_command}" "-I${_portable_parent}/${_private}"
              _private_pos)
            if(NOT _private_pos EQUAL -1)
              _edgellm_audit_fail(
                "backend header consumer compiles against a private include "
                "dir (${_private}):\n${_file}\n${_command}")
            endif()
          endforeach()
        endif()
        if(DEFINED A_EDGELLM_MLX_INCLUDE_DIR
            AND NOT "${A_EDGELLM_MLX_INCLUDE_DIR}" STREQUAL "")
          string(FIND "${_command}" "${A_EDGELLM_MLX_INCLUDE_DIR}" _mlx_pos)
          if(NOT _mlx_pos EQUAL -1)
            _edgellm_audit_fail(
              "backend header consumer compiles against MLX:\n"
              "${_file}\n${_command}")
          endif()
        endif()
      endif()
    endif()
  endforeach()

  if(DEFINED A_PORTABLE_CONSUMER_SOURCE
      AND NOT "${A_PORTABLE_CONSUMER_SOURCE}" STREQUAL ""
      AND NOT _consumer_seen)
    _edgellm_audit_fail(
      "compile_commands.json has no entry for the backend header consumer "
      "${A_PORTABLE_CONSUMER_SOURCE}")
  endif()

  foreach(_expected IN LISTS _core_files)
    list(FIND _core_seen "${_expected}" _seen_pos)
    if(_seen_pos EQUAL -1)
      list(FIND _execution_files "${_expected}" _exec_pos)
      if(NOT _exec_pos EQUAL -1)
        _edgellm_audit_fail(
          "missing execution translation units: compile_commands.json has no "
          "entry for ${_expected}")
      endif()
      _edgellm_audit_fail(
        "compile_commands.json has no entry for ${_expected}; the audit matched "
        "no translation unit for a required core file")
    endif()
  endforeach()

  if(A_EDGELLM_MLX AND NOT _mlx_seen)
    _edgellm_audit_fail(
      "EDGELLM_MLX=ON but compile_commands.json has no spikes/mlx entry")
  endif()
  if(NOT A_EDGELLM_MLX AND _mlx_seen)
    _edgellm_audit_fail(
      "EDGELLM_MLX=OFF but compile_commands.json contains an MLX smoke entry")
  endif()

  if(DEFINED A_EDGELLM_EXPECTED_MLX_LIBRARY
      AND NOT "${A_EDGELLM_EXPECTED_MLX_LIBRARY}" STREQUAL "")
    if(NOT EXISTS "${A_EDGELLM_CLI}")
      _edgellm_audit_fail("MLX CLI is missing at ${A_EDGELLM_CLI}")
    endif()
    if(APPLE)
      execute_process(
        COMMAND /usr/bin/otool -L "${A_EDGELLM_CLI}"
        RESULT_VARIABLE _cli_link_rc
        OUTPUT_VARIABLE _cli_links
        ERROR_VARIABLE _cli_link_err)
    else()
      execute_process(
        COMMAND ldd "${A_EDGELLM_CLI}"
        RESULT_VARIABLE _cli_link_rc
        OUTPUT_VARIABLE _cli_links
        ERROR_VARIABLE _cli_link_err)
    endif()
    if(NOT _cli_link_rc EQUAL 0)
      _edgellm_audit_fail("cannot inspect MLX CLI: ${_cli_link_err}")
    endif()
    _edgellm_scan_mlx_cli_dependencies(
      "${_cli_links}" "MLX CLI" "${A_EDGELLM_EXPECTED_MLX_LIBRARY}")
    if(NOT _OK)
      _edgellm_audit_fail("${_REASON}")
    endif()
    execute_process(
      COMMAND nm -u "${A_EDGELLM_CLI}"
      RESULT_VARIABLE _cli_nm_rc
      OUTPUT_VARIABLE _cli_undefined
      ERROR_VARIABLE _cli_nm_err)
    if(NOT _cli_nm_rc EQUAL 0)
      _edgellm_audit_fail("cannot inspect MLX CLI symbols: ${_cli_nm_err}")
    endif()
    if("${_cli_undefined}" MATCHES "[Pp]ython|_Py")
      _edgellm_audit_fail("MLX CLI has an undefined Python symbol")
    endif()
  else()
    _edgellm_check_dependencies("${A_EDGELLM_CLI}" "portable CLI")
    if(NOT _DEP_OK)
      _edgellm_audit_fail("${_DEP_REASON}")
    endif()
  endif()

  if(DEFINED A_PORTABLE_CONSUMER AND NOT "${A_PORTABLE_CONSUMER}" STREQUAL "")
    _edgellm_check_dependencies("${A_PORTABLE_CONSUMER}" "backend header consumer")
    if(NOT _DEP_OK)
      _edgellm_audit_fail("${_DEP_REASON}")
    endif()
  endif()

  if(DEFINED A_PORTABLE_CORE AND NOT "${A_PORTABLE_CORE}" STREQUAL "")
    _edgellm_check_undefined_symbols("${A_PORTABLE_CORE}" "portable core")
    if(NOT _SYM_OK)
      _edgellm_audit_fail("${_SYM_REASON}")
    endif()
  endif()

  set(_AUDIT_OK TRUE PARENT_SCOPE)
  set(_AUDIT_REASON "ok" PARENT_SCOPE)
  if(DEFINED _entry_count)
    message(STATUS
      "core include and linkage audit passed (${_entry_count} compile units)")
  endif()
endfunction()

# Writes a synthetic compile-commands array with every required core file,
# optionally omitting one and injecting extra arguments into one entry.
function(_edgellm_write_synthetic_compile_commands path omit_file poison_file extra)
  set(_files
    src/runtime/version.cpp
    apps/cli/main.cpp
    backends/mock/registration.cpp
    src/execution/registry.cpp
    src/execution/cpp_adapter.cpp
    src/execution/capabilities.cpp
    src/execution/descriptors.cpp
    src/execution/completion.cpp
    src/execution/device_worker.cpp
    src/execution/plan.cpp
    src/execution/reservation.cpp
    src/state/sequence_state.cpp)
  set(_entries "")
  foreach(_rel IN LISTS _files)
    if(NOT "${omit_file}" STREQUAL "" AND _rel STREQUAL omit_file)
      continue()
    endif()
    set(_command "clang++ -c /syn/${_rel}")
    if(NOT "${poison_file}" STREQUAL "" AND _rel STREQUAL poison_file)
      string(APPEND _command " ${extra}")
    endif()
    list(APPEND _entries "  {\"file\": \"/syn/${_rel}\", \"command\": \"${_command}\"}")
  endforeach()
  string(JOIN ",\n" _body ${_entries})
  file(WRITE "${path}" "[\n${_body}\n]\n")
endfunction()

if(NOT DEFINED AUDIT_WORK_DIR OR "${AUDIT_WORK_DIR}" STREQUAL "")
  set(AUDIT_WORK_DIR "${CMAKE_CURRENT_BINARY_DIR}")
endif()
file(MAKE_DIRECTORY "${AUDIT_WORK_DIR}")

# Negative control 1: a core translation unit that includes the MLX headers
# must be rejected. The synthetic input passes every other check.
set(_control_include "${AUDIT_WORK_DIR}/control-mlx-include.json")
_edgellm_write_synthetic_compile_commands(
  "${_control_include}" "" "src/execution/registry.cpp"
  "-I/synthetic/mlx/include")
edgellm_core_audit_run(
  COMPILE_COMMANDS "${_control_include}"
  EDGELLM_CLI "${EDGELLM_CLI}"
  EDGELLM_MLX OFF
  EDGELLM_MLX_INCLUDE_DIR "/synthetic/mlx/include")
if(_AUDIT_OK)
  message(FATAL_ERROR
    "core audit self-test: a synthetic MLX include entry was accepted")
endif()
if(NOT _AUDIT_REASON MATCHES "MLX")
  message(FATAL_ERROR
    "core audit self-test: MLX include control failed for the wrong reason:\n"
    "${_AUDIT_REASON}")
endif()
message(STATUS "core audit self-test: synthetic MLX include entry rejected")

# Negative control 2: a core translation unit that links libmlx must be
# rejected even when no include path is present.
set(_control_link "${AUDIT_WORK_DIR}/control-mlx-link.json")
_edgellm_write_synthetic_compile_commands(
  "${_control_link}" "" "src/execution/cpp_adapter.cpp" "-lmlx")
edgellm_core_audit_run(
  COMPILE_COMMANDS "${_control_link}"
  EDGELLM_CLI "${EDGELLM_CLI}"
  EDGELLM_MLX OFF)
if(_AUDIT_OK)
  message(FATAL_ERROR
    "core audit self-test: a synthetic MLX link entry was accepted")
endif()
if(NOT _AUDIT_REASON MATCHES "links MLX")
  message(FATAL_ERROR
    "core audit self-test: MLX link control failed for the wrong reason:\n"
    "${_AUDIT_REASON}")
endif()
message(STATUS "core audit self-test: synthetic MLX link entry rejected")

# Negative control 3: a compile-commands file missing one execution
# translation unit must be rejected.
set(_control_missing "${AUDIT_WORK_DIR}/control-missing-execution-tu.json")
_edgellm_write_synthetic_compile_commands(
  "${_control_missing}" "src/execution/descriptors.cpp" "" "")
edgellm_core_audit_run(
  COMPILE_COMMANDS "${_control_missing}"
  EDGELLM_CLI "${EDGELLM_CLI}"
  EDGELLM_MLX OFF)
if(_AUDIT_OK)
  message(FATAL_ERROR
    "core audit self-test: a missing execution translation unit was accepted")
endif()
if(NOT _AUDIT_REASON MATCHES "missing execution translation units")
  message(FATAL_ERROR
    "core audit self-test: missing-TU control failed for the wrong reason:\n"
    "${_AUDIT_REASON}")
endif()
message(STATUS "core audit self-test: missing execution translation unit rejected")

# Negative control 4: a dependency list naming libmlx must be rejected. This
# exercises the same scanner the clean case uses for otool -L/readelf -d.
_edgellm_scan_dependencies(
  "  /opt/homebrew/lib/libmlx.dylib (compatibility version 0.0.0)"
  "synthetic dependency list")
if(_DEP_OK)
  message(FATAL_ERROR
    "core audit self-test: a synthetic libmlx dependency list was accepted")
endif()
if(NOT _DEP_REASON MATCHES "links MLX")
  message(FATAL_ERROR
    "core audit self-test: libmlx dependency control failed for the wrong "
    "reason:\n${_DEP_REASON}")
endif()
message(STATUS "core audit self-test: synthetic libmlx dependency rejected")

# Negative control 5: a dependency list naming a Python runtime must fail.
_edgellm_scan_dependencies(
  "  /usr/lib/libpython3.14.dylib (compatibility version 3.14.0)"
  "synthetic dependency list")
if(_DEP_OK)
  message(FATAL_ERROR
    "core audit self-test: a synthetic Python dependency list was accepted")
endif()
if(NOT _DEP_REASON MATCHES "Python")
  message(FATAL_ERROR
    "core audit self-test: Python dependency control failed for the wrong "
    "reason:\n${_DEP_REASON}")
endif()
message(STATUS "core audit self-test: synthetic Python dependency rejected")

# Negative control 6: an undefined accelerator symbol must fail. This exercises
# the `nm -u` scanner used for the consumer, CLI and core archive.
_edgellm_scan_undefined(
  "                 U _cblas_sgemm\n                 U _vDSP_vadd"
  "synthetic undefined symbols")
if(_SYM_OK)
  message(FATAL_ERROR
    "core audit self-test: a synthetic accelerator symbol was accepted")
endif()
if(NOT _SYM_REASON MATCHES "accelerator")
  message(FATAL_ERROR
    "core audit self-test: accelerator-symbol control failed for the wrong "
    "reason:\n${_SYM_REASON}")
endif()
message(STATUS "core audit self-test: synthetic accelerator symbol rejected")

# Negative control 7: the MLX-enabled CLI scanner accepts the expected MLX
# library, but rejects a Python dependency or a missing expected library.
_edgellm_scan_mlx_cli_dependencies(
  "  @rpath/libmlx.dylib (compatibility version 0.0.0)\n  /System/Library/Frameworks/Metal.framework/Metal"
  "synthetic MLX CLI" "@rpath/libmlx.dylib")
if(NOT _OK)
  message(FATAL_ERROR
    "core audit self-test: a valid MLX CLI dependency list was rejected:\n${_REASON}")
endif()
_edgellm_scan_mlx_cli_dependencies(
  "  @rpath/libmlx.dylib (compatibility version 0.0.0)\n  /usr/lib/libpython3.14.dylib"
  "synthetic MLX CLI" "@rpath/libmlx.dylib")
if(_OK OR NOT _REASON MATCHES "Python")
  message(FATAL_ERROR
    "core audit self-test: an MLX CLI with Python was not rejected for Python")
endif()
_edgellm_scan_mlx_cli_dependencies(
  "  /opt/other/libmlx.dylib (compatibility version 0.0.0)"
  "synthetic MLX CLI" "@rpath/libmlx.dylib")
if(_OK)
  message(FATAL_ERROR
    "core audit self-test: an MLX CLI missing the expected library was accepted")
endif()
message(STATUS "core audit self-test: MLX CLI positive and negative controls rejected invalid cases")

# Clean case: only runs after every negative control failed as expected.
set(_audit_args
  COMPILE_COMMANDS "${COMPILE_COMMANDS}"
  EDGELLM_MLX "${EDGELLM_MLX}")
if(DEFINED EDGELLM_MLX_INCLUDE_DIR AND NOT "${EDGELLM_MLX_INCLUDE_DIR}" STREQUAL "")
  list(APPEND _audit_args EDGELLM_MLX_INCLUDE_DIR "${EDGELLM_MLX_INCLUDE_DIR}")
endif()
if(DEFINED EDGELLM_CLI AND NOT "${EDGELLM_CLI}" STREQUAL "")
  list(APPEND _audit_args EDGELLM_CLI "${EDGELLM_CLI}")
endif()
if(DEFINED EDGELLM_EXPECTED_MLX_LIBRARY
    AND NOT "${EDGELLM_EXPECTED_MLX_LIBRARY}" STREQUAL "")
  list(APPEND _audit_args EDGELLM_EXPECTED_MLX_LIBRARY
    "${EDGELLM_EXPECTED_MLX_LIBRARY}")
endif()
if(DEFINED PORTABLE_CONSUMER AND NOT "${PORTABLE_CONSUMER}" STREQUAL "")
  list(APPEND _audit_args PORTABLE_CONSUMER "${PORTABLE_CONSUMER}")
endif()
if(DEFINED PORTABLE_CORE AND NOT "${PORTABLE_CORE}" STREQUAL "")
  list(APPEND _audit_args PORTABLE_CORE "${PORTABLE_CORE}")
endif()
if(DEFINED PORTABLE_CONSUMER_SOURCE
    AND NOT "${PORTABLE_CONSUMER_SOURCE}" STREQUAL "")
  list(APPEND _audit_args PORTABLE_CONSUMER_SOURCE "${PORTABLE_CONSUMER_SOURCE}")
endif()
if(DEFINED PORTABLE_INCLUDE_DIR AND NOT "${PORTABLE_INCLUDE_DIR}" STREQUAL "")
  list(APPEND _audit_args PORTABLE_INCLUDE_DIR "${PORTABLE_INCLUDE_DIR}")
endif()

edgellm_core_audit_run(${_audit_args})
if(NOT _AUDIT_OK)
  message(FATAL_ERROR "core include and linkage audit failed:\n${_AUDIT_REASON}")
endif()
