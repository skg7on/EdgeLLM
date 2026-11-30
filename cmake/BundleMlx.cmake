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

# Install-time helper: point the installed MLX smoke at the bundled
# libmlx.dylib and re-sign the modified executable ad hoc. Invoked by
# install(CODE) from CMakeLists.txt when EDGELLM_BUNDLE_MLX is enabled.

if(NOT DEFINED EXECUTABLE OR NOT DEFINED OLD_INSTALL_NAME)
  message(FATAL_ERROR "BundleMlx: EXECUTABLE and OLD_INSTALL_NAME are required")
endif()
if(NOT EXISTS "${EXECUTABLE}")
  message(FATAL_ERROR "BundleMlx: installed executable missing: ${EXECUTABLE}")
endif()
if(OLD_INSTALL_NAME STREQUAL "")
  message(FATAL_ERROR "BundleMlx: OLD_INSTALL_NAME is empty")
endif()

find_program(EDGELLM_INSTALL_NAME_TOOL install_name_tool REQUIRED)
execute_process(
  COMMAND "${EDGELLM_INSTALL_NAME_TOOL}"
    -change "${OLD_INSTALL_NAME}" "@rpath/libmlx.dylib" "${EXECUTABLE}"
  RESULT_VARIABLE _change_rc
  OUTPUT_VARIABLE _change_out
  ERROR_VARIABLE _change_err)
if(NOT _change_rc EQUAL 0)
  message(FATAL_ERROR
    "install_name_tool failed (${_change_rc})\n${_change_out}\n${_change_err}")
endif()

# Editing the load command invalidates the ad-hoc signature; a missing
# codesign is fatal rather than leaving an unsigned arm64 executable.
find_program(EDGELLM_CODESIGN codesign REQUIRED)
execute_process(
  COMMAND "${EDGELLM_CODESIGN}" --force --sign - "${EXECUTABLE}"
  RESULT_VARIABLE _sign_rc
  OUTPUT_VARIABLE _sign_out
  ERROR_VARIABLE _sign_err)
if(NOT _sign_rc EQUAL 0)
  message(FATAL_ERROR
    "codesign failed (${_sign_rc})\n${_sign_out}\n${_sign_err}")
endif()
