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

# T-M0-01 core include and linkage audit.
#
# The portable core, mock, and CLI must not compile against MLX or Python
# headers, and the CLI must not link an accelerator or Python runtime. Only the
# MLX target (spikes/mlx and backends/mlx) may see MLX.

cmake_minimum_required(VERSION 3.25)

foreach(_var IN ITEMS COMPILE_COMMANDS EDGELLM_CLI EDGELLM_MLX)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "core_include_audit: ${_var} must be defined")
  endif()
endforeach()

if(NOT EXISTS "${COMPILE_COMMANDS}")
  message(FATAL_ERROR
    "compile_commands.json missing at ${COMPILE_COMMANDS}; configure with "
    "CMAKE_EXPORT_COMPILE_COMMANDS=ON")
endif()

set(_core_files
  "src/runtime/version.cpp"
  "apps/cli/main.cpp"
  "backends/mock/registration.cpp")
set(_core_seen "")
set(_mlx_seen FALSE)

file(READ "${COMPILE_COMMANDS}" _json)
string(JSON _entry_count LENGTH "${_json}")
if(_entry_count LESS 1)
  message(FATAL_ERROR "compile_commands.json is empty")
endif()

math(EXPR _entry_last "${_entry_count} - 1")
foreach(_index RANGE ${_entry_last})
  string(JSON _file GET "${_json}" ${_index} "file")
  string(JSON _command GET "${_json}" ${_index} "command")
  string(TOLOWER "${_command}" _command_lower)

  if(_file MATCHES "/(src|apps|backends)/" AND NOT _file MATCHES "/backends/mlx/")
    if(DEFINED EDGELLM_MLX_INCLUDE_DIR
        AND NOT "${EDGELLM_MLX_INCLUDE_DIR}" STREQUAL "")
      string(FIND "${_command}" "${EDGELLM_MLX_INCLUDE_DIR}" _mlx_pos)
      if(NOT _mlx_pos EQUAL -1)
        message(FATAL_ERROR
          "core translation unit compiles against MLX:\n${_file}\n${_command}")
      endif()
    endif()
    if(_command_lower MATCHES "python")
      message(FATAL_ERROR
        "core translation unit compiles against Python:\n${_file}\n${_command}")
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
    if(DEFINED EDGELLM_MLX_INCLUDE_DIR
        AND NOT "${EDGELLM_MLX_INCLUDE_DIR}" STREQUAL "")
      string(FIND "${_command}" "${EDGELLM_MLX_INCLUDE_DIR}" _mlx_pos)
      if(_mlx_pos EQUAL -1)
        message(FATAL_ERROR
          "MLX smoke does not compile against the locked MLX include dir:\n"
          "${_file}\n${_command}")
      endif()
    endif()
  endif()
endforeach()

foreach(_expected IN LISTS _core_files)
  list(FIND _core_seen "${_expected}" _seen_pos)
  if(_seen_pos EQUAL -1)
    message(FATAL_ERROR
      "compile_commands.json has no entry for ${_expected}; the audit matched "
      "no translation unit for a required core file")
  endif()
endforeach()

if(EDGELLM_MLX AND NOT _mlx_seen)
  message(FATAL_ERROR
    "EDGELLM_MLX=ON but compile_commands.json has no spikes/mlx entry")
endif()
if(NOT EDGELLM_MLX AND _mlx_seen)
  message(FATAL_ERROR
    "EDGELLM_MLX=OFF but compile_commands.json contains an MLX smoke entry")
endif()

if(APPLE)
  execute_process(
    COMMAND /usr/bin/otool -L "${EDGELLM_CLI}"
    RESULT_VARIABLE _link_rc
    OUTPUT_VARIABLE _links
    ERROR_VARIABLE _link_err)
else()
  execute_process(
    COMMAND ldd "${EDGELLM_CLI}"
    RESULT_VARIABLE _link_rc
    OUTPUT_VARIABLE _links
    ERROR_VARIABLE _link_err)
endif()
if(NOT _link_rc EQUAL 0)
  message(FATAL_ERROR "cannot inspect ${EDGELLM_CLI}: ${_link_err}")
endif()
if(_links MATCHES "libmlx")
  message(FATAL_ERROR "portable CLI links libmlx:\n${_links}")
endif()
if(_links MATCHES "[Pp]ython")
  message(FATAL_ERROR "portable CLI links a Python runtime:\n${_links}")
endif()

message(STATUS
  "core include and linkage audit passed (${_entry_count} compile units)")
