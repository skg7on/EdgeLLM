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

# T-M0-01 format check. The test is registered only when clang-format exists;
# a missing formatter is reported by the configure step rather than silently
# passing here.

cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED CLANG_FORMAT OR NOT DEFINED SOURCE_DIR)
  message(FATAL_ERROR "format_check: CLANG_FORMAT and SOURCE_DIR are required")
endif()
if(NOT EXISTS "${CLANG_FORMAT}")
  message(FATAL_ERROR "format_check: ${CLANG_FORMAT} does not exist")
endif()

file(GLOB_RECURSE _sources
  "${SOURCE_DIR}/include/*.h"
  "${SOURCE_DIR}/include/*.hpp"
  "${SOURCE_DIR}/src/*.cpp"
  "${SOURCE_DIR}/src/*.h"
  "${SOURCE_DIR}/src/*.hpp"
  "${SOURCE_DIR}/apps/*.cpp"
  "${SOURCE_DIR}/backends/*.cpp"
  "${SOURCE_DIR}/spikes/*.cpp"
  "${SOURCE_DIR}/spikes/*.hpp"
  "${SOURCE_DIR}/tests/conformance/*.c"
  "${SOURCE_DIR}/tests/golden/*.cpp"
  "${SOURCE_DIR}/tests/integration/*.cpp"
  "${SOURCE_DIR}/tests/unit/*.cpp"
  "${SOURCE_DIR}/tests/unit/*.hpp")
list(FILTER _sources EXCLUDE REGEX "/third_party/")

if(NOT _sources)
  message(FATAL_ERROR "format_check: no source files matched")
endif()

foreach(_source IN LISTS _sources)
  execute_process(
    COMMAND "${CLANG_FORMAT}" --dry-run --Werror "${_source}"
    RESULT_VARIABLE _format_rc
    OUTPUT_VARIABLE _format_out
    ERROR_VARIABLE _format_err)
  if(NOT _format_rc EQUAL 0)
    message(FATAL_ERROR
      "clang-format would reformat ${_source}\n"
      "${_format_out}\n${_format_err}")
  endif()
endforeach()

list(LENGTH _sources _source_count)
message(STATUS "format check passed (${_source_count} files)")
