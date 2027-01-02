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

include(CMakePackageConfigHelpers)
set(_edgellm_cmake_install_dir "${CMAKE_INSTALL_LIBDIR}/cmake/EdgeLLM")

# One exported package: the portable core plus the built-in composition it
# resolves through its install link interface. Supporting archives carry
# internal export names so EdgeLLM::core is the one supported link target.
install(TARGETS
    edgellm_core
    edgellm_builtins_portable
    edgellm_mock
    edgellm_cpu_ref
    edgellm_cpu_ref_registration
  EXPORT EdgeLLMTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(TARGETS edgellm_cli
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(EXPORT EdgeLLMTargets
  FILE EdgeLLMTargets.cmake
  NAMESPACE EdgeLLM::
  DESTINATION "${_edgellm_cmake_install_dir}")

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EdgeLLMConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeLLMConfig.cmake"
  INSTALL_DESTINATION "${_edgellm_cmake_install_dir}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeLLMConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeLLMConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/EdgeLLMConfigVersion.cmake"
  DESTINATION "${_edgellm_cmake_install_dir}")

# Only the public embedding API and required ABI header travel with the
# portable package; internal backend headers stay in the source tree.
install(FILES
  include/edgellm/engine.hpp
  include/edgellm/sampling.hpp
  include/edgellm/types.hpp
  include/edgellm/version.hpp
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/edgellm")
install(FILES
  include/edgellm/backend/abi.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/edgellm/backend")
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/edgellm")
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/unicode_nfc/LICENSE.txt"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/edgellm"
  RENAME "LICENSE.UNICODE-3.0.txt")

if(EDGELLM_MLX)
  install(TARGETS edgellm_mlx edgellm_mlx_ops_probe
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  if(EDGELLM_BUNDLE_MLX)
    install(FILES "${EDGELLM_MLX_LIBRARY}" "${EDGELLM_MLX_METALLIB}"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    foreach(_edgellm_mlx_executable IN ITEMS
        edgellm
        edgellm-mlx-smoke
        edgellm-mlx-ops-probe)
      install(CODE "
        set(EXECUTABLE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/${_edgellm_mlx_executable}\")
        set(OLD_INSTALL_NAME \"${EDGELLM_MLX_INSTALL_NAME}\")
        include(\"${CMAKE_CURRENT_LIST_DIR}/BundleMlx.cmake\")
      ")
    endforeach()
  endif()
endif()
