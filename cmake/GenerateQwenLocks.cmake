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

# Generates immutable C++ data embedding the two checked-in Qwen acquisition
# locks. The generated translation unit is a build output with declared
# dependencies on both lock files and this script; it records no build paths.

function(edgellm_generate_qwen_locks out_var)
  if(NOT DEFINED EDGELLM_QWEN_LOCK_DIR OR "${EDGELLM_QWEN_LOCK_DIR}" STREQUAL "")
    message(FATAL_ERROR "EDGELLM_QWEN_LOCK_DIR must name the checked-in lock directory")
  endif()
  set(_lock_qwen25 "${EDGELLM_QWEN_LOCK_DIR}/qwen2.5-1.5b-instruct.json")
  set(_lock_qwen3 "${EDGELLM_QWEN_LOCK_DIR}/qwen3-4b.json")
  foreach(_lock IN ITEMS "${_lock_qwen25}" "${_lock_qwen3}")
    if(NOT EXISTS "${_lock}")
      message(FATAL_ERROR "missing Qwen recipe lock: ${_lock}")
    endif()
  endforeach()
  set(_generated "${CMAKE_CURRENT_BINARY_DIR}/generated/qwen_locks.cpp")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  add_custom_command(
    OUTPUT "${_generated}"
    COMMAND "${CMAKE_COMMAND}"
      "-DLOCK_QWEN25=${_lock_qwen25}"
      "-DLOCK_QWEN3=${_lock_qwen3}"
      "-DOUTPUT=${_generated}"
      -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/GenerateQwenLocks.cmake"
    DEPENDS
      "${_lock_qwen25}"
      "${_lock_qwen3}"
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/GenerateQwenLocks.cmake"
    COMMENT "Generating embedded Qwen recipe locks"
    VERBATIM)
  set(${out_var} "${_generated}" PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
  foreach(_var IN ITEMS LOCK_QWEN25 LOCK_QWEN3 OUTPUT)
    if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
      message(FATAL_ERROR "GenerateQwenLocks: ${_var} is required in script mode")
    endif()
  endforeach()
  file(READ "${LOCK_QWEN25}" _qwen25)
  file(READ "${LOCK_QWEN3}" _qwen3)
  string(FIND "${_qwen25}" ")Q25" _qwen25_bad)
  string(FIND "${_qwen3}" ")Q3" _qwen3_bad)
  if(NOT _qwen25_bad EQUAL -1 OR NOT _qwen3_bad EQUAL -1)
    message(FATAL_ERROR "GenerateQwenLocks: lock content contains the raw-string delimiter")
  endif()
  set(_generated "// Generated from the checked-in Qwen locks; do not edit.\n")
  string(APPEND _generated
    "#include <cstddef>\n"
    "#include <string>\n"
    "#include \"model/local_recipe.hpp\"\n\n"
    "namespace edgellm {\n"
    "namespace {\n")
  function(_edgellm_emit_lock out_var prefix content)
    string(LENGTH "${content}" _length)
    string(APPEND ${out_var} "const std::string ${prefix}Text = []() {\n")
    string(APPEND ${out_var} "  std::string text;\n")
    string(APPEND ${out_var} "  text.reserve(${_length});\n")
    set(_offset 0)
    set(_index 0)
    while(_offset LESS _length)
      math(EXPR _remaining "${_length} - ${_offset}")
      if(_remaining GREATER 8192)
        set(_take 8192)
      else()
        set(_take ${_remaining})
      endif()
      string(SUBSTRING "${content}" ${_offset} ${_take} _chunk)
      string(APPEND ${out_var} "  const char ${prefix}Chunk${_index}[] = R\"Q(${_chunk})Q\";\n")
      math(EXPR _offset "${_offset} + ${_take}")
      math(EXPR _index "${_index} + 1")
    endwhile()
    set(_index 0)
    set(_offset 0)
    while(_offset LESS _length)
      math(EXPR _remaining "${_length} - ${_offset}")
      if(_remaining GREATER 8192)
        set(_take 8192)
      else()
        set(_take ${_remaining})
      endif()
      string(APPEND ${out_var} "  text.append(${prefix}Chunk${_index}, sizeof(${prefix}Chunk${_index}) - 1);\n")
      math(EXPR _offset "${_offset} + ${_take}")
      math(EXPR _index "${_index} + 1")
    endwhile()
    string(APPEND ${out_var} "  return text;\n}();\n")
    set(${out_var} "${${out_var}}" PARENT_SCOPE)
  endfunction()
  _edgellm_emit_lock(_generated "kEmbeddedQwen25" "${_qwen25}")
  _edgellm_emit_lock(_generated "kEmbeddedQwen3" "${_qwen3}")
  string(APPEND _generated
    "} // namespace\n"
    "extern const EmbeddedLockView kEmbeddedQwenLocks[] = {\n"
    "    {\"qwen2.5-1.5b-instruct\", kEmbeddedQwen25Text},\n"
    "    {\"qwen3-4b\", kEmbeddedQwen3Text},\n"
    "};\n"
    "extern const std::size_t kEmbeddedQwenLockCount =\n"
    "    sizeof(kEmbeddedQwenLocks) / sizeof(kEmbeddedQwenLocks[0]);\n"
    "} // namespace edgellm\n")
  file(WRITE "${OUTPUT}" "${_generated}")
endif()
