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

# Dependency resolution for the native build.
#
# MLX is detected directly rather than through its exported CMake package:
# the Homebrew MLXConfig.cmake generated for the pinned build hardcodes
# /Applications/Xcode.app SDK framework paths, while the nominated Mac only
# installs Command Line Tools. The version, library hash, metallib hash, and
# install name are checked against cmake/dependencies.lock.json so an
# accidental Homebrew upgrade fails loudly instead of silently changing the
# tested artifact.

function(edgellm_find_mlx)
  if(NOT APPLE)
    message(FATAL_ERROR "EDGELLM_MLX is only supported on Apple platforms")
  endif()

  set(_mlx_hints)
  if(EDGELLM_MLX_ROOT)
    list(APPEND _mlx_hints "${EDGELLM_MLX_ROOT}")
  endif()
  list(APPEND _mlx_hints /opt/homebrew/opt/mlx /usr/local/opt/mlx)

  find_path(EDGELLM_MLX_INCLUDE_DIR mlx/mlx.h
    HINTS ${_mlx_hints}
    PATH_SUFFIXES include)
  find_library(EDGELLM_MLX_LIBRARY mlx
    HINTS ${_mlx_hints}
    PATH_SUFFIXES lib)

  if(NOT EDGELLM_MLX_INCLUDE_DIR OR NOT EDGELLM_MLX_LIBRARY)
    message(FATAL_ERROR
      "EDGELLM_MLX=ON but MLX was not found. Install MLX 0.30.5 or set "
      "EDGELLM_MLX_ROOT to its installation prefix.")
  endif()

  get_filename_component(_mlx_libdir "${EDGELLM_MLX_LIBRARY}" DIRECTORY)
  set(_mlx_metallib "${_mlx_libdir}/mlx.metallib")

  if(EDGELLM_BUNDLE_MLX AND NOT EXISTS "${_mlx_metallib}")
    message(FATAL_ERROR
      "EDGELLM_BUNDLE_MLX=ON but ${_mlx_metallib} is missing; the MLX "
      "installation is incomplete.")
  endif()

  file(READ "${EDGELLM_MLX_INCLUDE_DIR}/mlx/version.h" _mlx_version_header)
  string(REGEX MATCH "MLX_VERSION_MAJOR[ \t]+([0-9]+)"
    _mlx_major_match "${_mlx_version_header}")
  set(_mlx_major "${CMAKE_MATCH_1}")
  string(REGEX MATCH "MLX_VERSION_MINOR[ \t]+([0-9]+)"
    _mlx_minor_match "${_mlx_version_header}")
  set(_mlx_minor "${CMAKE_MATCH_1}")
  string(REGEX MATCH "MLX_VERSION_PATCH[ \t]+([0-9]+)"
    _mlx_patch_match "${_mlx_version_header}")
  set(_mlx_patch "${CMAKE_MATCH_1}")
  if("${_mlx_major}" STREQUAL ""
      OR "${_mlx_minor}" STREQUAL ""
      OR "${_mlx_patch}" STREQUAL "")
    message(FATAL_ERROR
      "cannot parse the MLX version from ${EDGELLM_MLX_INCLUDE_DIR}/mlx/version.h")
  endif()
  set(_mlx_version "${_mlx_major}.${_mlx_minor}.${_mlx_patch}")

  set(_lock_file "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/dependencies.lock.json")
  file(READ "${_lock_file}" _lock_json)
  string(JSON _dep_count LENGTH "${_lock_json}" "dependencies")
  set(_locked_version "")
  set(_locked_library_sha "")
  set(_locked_metallib_sha "")
  if(_dep_count GREATER 0)
    math(EXPR _dep_last "${_dep_count} - 1")
    foreach(_index RANGE ${_dep_last})
      string(JSON _dep_name GET "${_lock_json}" "dependencies" ${_index} "name")
      if(_dep_name STREQUAL "mlx")
        string(JSON _locked_version GET
          "${_lock_json}" "dependencies" ${_index} "version")
        string(JSON _locked_library_sha GET
          "${_lock_json}" "dependencies" ${_index} "library_sha256")
        string(JSON _locked_metallib_sha GET
          "${_lock_json}" "dependencies" ${_index} "metallib_sha256")
      endif()
    endforeach()
  endif()

  if(NOT _mlx_version STREQUAL _locked_version)
    message(FATAL_ERROR
      "installed MLX ${_mlx_version} does not match the locked "
      "${_locked_version} in ${_lock_file}")
  endif()

  file(SHA256 "${EDGELLM_MLX_LIBRARY}" _library_sha)
  if(NOT _library_sha STREQUAL _locked_library_sha)
    message(FATAL_ERROR
      "${EDGELLM_MLX_LIBRARY} sha256 ${_library_sha} does not match the "
      "locked ${_locked_library_sha}")
  endif()

  set(_metallib_sha "")
  if(EXISTS "${_mlx_metallib}")
    file(SHA256 "${_mlx_metallib}" _metallib_sha)
    if(NOT _metallib_sha STREQUAL _locked_metallib_sha)
      message(FATAL_ERROR
        "${_mlx_metallib} sha256 ${_metallib_sha} does not match the locked "
        "${_locked_metallib_sha}")
    endif()
  endif()

  execute_process(
    COMMAND /usr/bin/otool -D "${EDGELLM_MLX_LIBRARY}"
    RESULT_VARIABLE _otool_rc
    OUTPUT_VARIABLE _otool_out
    ERROR_VARIABLE _otool_err)
  if(NOT _otool_rc EQUAL 0)
    message(FATAL_ERROR "otool -D failed for ${EDGELLM_MLX_LIBRARY}: ${_otool_err}")
  endif()
  string(REPLACE "\n" ";" _otool_lines "${_otool_out}")
  list(FILTER _otool_lines EXCLUDE REGEX "^[ \t]*$")
  list(LENGTH _otool_lines _otool_line_count)
  if(_otool_line_count LESS 2)
    message(FATAL_ERROR
      "cannot determine the install name of ${EDGELLM_MLX_LIBRARY}: ${_otool_out}")
  endif()
  list(GET _otool_lines 1 _mlx_install_name)
  string(STRIP "${_mlx_install_name}" _mlx_install_name)

  set(EDGELLM_MLX_INCLUDE_DIR "${EDGELLM_MLX_INCLUDE_DIR}" PARENT_SCOPE)
  set(EDGELLM_MLX_LIBRARY "${EDGELLM_MLX_LIBRARY}" PARENT_SCOPE)
  set(EDGELLM_MLX_LIBRARY_DIR "${_mlx_libdir}" PARENT_SCOPE)
  set(EDGELLM_MLX_METALLIB "${_mlx_metallib}" PARENT_SCOPE)
  set(EDGELLM_MLX_LIBRARY_SHA256 "${_library_sha}" PARENT_SCOPE)
  set(EDGELLM_MLX_METALLIB_SHA256 "${_metallib_sha}" PARENT_SCOPE)
  set(EDGELLM_MLX_INSTALL_NAME "${_mlx_install_name}" PARENT_SCOPE)
  message(STATUS
    "Found MLX ${_mlx_version}: ${EDGELLM_MLX_LIBRARY} "
    "(install name ${_mlx_install_name})")
endfunction()

function(edgellm_verify_vendored_json)
  set(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../third_party/nlohmann_json")
  set(_header "${_root}/nlohmann/json.hpp")
  set(_provenance "${_root}/PROVENANCE.json")
  if(NOT EXISTS "${_header}" OR NOT EXISTS "${_provenance}")
    message(FATAL_ERROR "vendored nlohmann/json files are missing under ${_root}")
  endif()
  file(SHA256 "${_header}" _actual)
  file(READ "${_provenance}" _provenance_json)
  string(JSON _version GET "${_provenance_json}" "version")
  string(JSON _locked GET "${_provenance_json}" "single_header_sha256")
  if(NOT _version STREQUAL "3.12.0")
    message(FATAL_ERROR
      "vendored nlohmann/json version ${_version} does not match 3.12.0")
  endif()
  if(NOT _actual STREQUAL _locked)
    message(FATAL_ERROR
      "vendored nlohmann/json sha256 ${_actual} does not match the pinned "
      "${_locked}")
  endif()
  message(STATUS "Verified vendored nlohmann/json ${_version}")
endfunction()


function(edgellm_verify_vendored_unicode)
  set(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../third_party/unicode_nfc")
  set(_tables "${_root}/unicode_nfc_tables.hpp")
  set(_provenance "${_root}/PROVENANCE.json")
  set(_license "${_root}/LICENSE.txt")
  if(NOT EXISTS "${_tables}" OR NOT EXISTS "${_provenance}" OR
      NOT EXISTS "${_license}")
    message(FATAL_ERROR "vendored Unicode NFC files are missing under ${_root}")
  endif()
  file(SHA256 "${_tables}" _actual)
  file(READ "${_provenance}" _provenance_json)
  string(JSON _version GET "${_provenance_json}" "version")
  string(JSON _license_id GET "${_provenance_json}" "license")
  string(JSON _locked GET "${_provenance_json}" "generated_sha256")
  if(NOT _version STREQUAL "16.0.0" OR NOT _license_id STREQUAL "Unicode-3.0")
    message(FATAL_ERROR
      "vendored Unicode NFC provenance is not Unicode 16.0.0 Unicode-3.0")
  endif()
  if(NOT _actual STREQUAL _locked)
    message(FATAL_ERROR
      "vendored Unicode NFC tables sha256 ${_actual} does not match the "
      "pinned ${_locked}")
  endif()
  message(STATUS "Verified vendored Unicode NFC 16.0.0 tables")
endfunction()

function(edgellm_use_json target)
  target_include_directories(${target} SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
endfunction()
