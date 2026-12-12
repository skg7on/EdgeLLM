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

edgellm_add_mlx_executable(edgellm_paged_kv_probe edgellm-paged-kv-probe
  spikes/paged_kv/probe_main.cpp
  spikes/paged_kv/arena.cpp
  spikes/paged_kv/mlx_extension.cpp
  spikes/paged_kv/metal_bridge.cpp)
target_include_directories(edgellm_paged_kv_probe PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv")

set(_edgellm_m005_out "${CMAKE_BINARY_DIR}/m0.05")

function(edgellm_add_paged_case name route scenario)
  add_test(NAME "T-M0-05.${name}"
    COMMAND edgellm_paged_kv_probe
      --route "${route}"
      --case "${scenario}"
      --kernel-dir "${_edgellm_paged_kv_kernel_dir}"
      --out "${_edgellm_m005_out}/${name}")
  set_tests_properties("T-M0-05.${name}" PROPERTIES
    LABELS "integration;mlx"
    SKIP_RETURN_CODE 77
    TIMEOUT 600)
endfunction()

edgellm_add_paged_case(metal_control metal-control direct)
edgellm_add_paged_case(metal_control_lifetime metal-control lifetime)
edgellm_add_paged_case(mlx_extension A direct)
edgellm_add_paged_case(mlx_extension_lifetime A lifetime)
edgellm_add_paged_case(metal_bridge B direct)
edgellm_add_paged_case(metal_bridge_lifetime B lifetime)

add_test(NAME T-M0-05.traffic
  COMMAND edgellm_paged_kv_probe
    --route metal-control
    --case scale
    --kernel-dir "${_edgellm_paged_kv_kernel_dir}"
    --out "${_edgellm_m005_out}/traffic-control")
set_tests_properties(T-M0-05.traffic PROPERTIES
  LABELS "integration;mlx;perf"
  SKIP_RETURN_CODE 77
  TIMEOUT 600)

add_test(NAME T-M0-05.traffic_bridge
  COMMAND edgellm_paged_kv_probe
    --route B
    --case scale
    --kernel-dir "${_edgellm_paged_kv_kernel_dir}"
    --out "${_edgellm_m005_out}/traffic-bridge"
    --trace "${_edgellm_m005_out}/route-b.gputrace")
set_tests_properties(T-M0-05.traffic_bridge PROPERTIES
  LABELS "integration;mlx;perf"
  ENVIRONMENT "MTL_CAPTURE_ENABLED=1"
  SKIP_RETURN_CODE 77
  TIMEOUT 900)
