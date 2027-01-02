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

# Offline fixture tooling is test-only. Python never enters the runtime.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(NOT Python3_Interpreter_FOUND)
  message(STATUS "Python3 interpreter not found. Skipping offline Python tests.")
  return()
endif()

function(edgellm_add_python_test name script labels timeout)
  add_test(NAME ${name}
    COMMAND "${Python3_EXECUTABLE}" -I
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/${script}" ${ARGN})
  set_tests_properties(${name} PROPERTIES LABELS "${labels}" TIMEOUT ${timeout})
endfunction()

edgellm_add_python_test(T-M1-01.dependency conformance/vendored_dependency_contract.py
  "unit;conformance" 60 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_add_python_test(T-M0-04.contract perf/bench_contract.py
  "unit;perf" 60 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_add_python_test(T-M1-07.baseline perf/native_baseline.py
  "unit;perf" 60 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_add_python_test(T-M0-06.catalog conformance/catalog_contract.py
  "unit;conformance" 60)
edgellm_add_python_test(T-M0-06.contract conformance/gate_contract.py
  "unit;conformance" 120)
edgellm_add_python_test(T-M0-05.contract integration/paged_gate_contract.py
  "unit;conformance" 120)

edgellm_add_python_test(T-M0-03.contract golden/fixture_contract.py
  "golden;unit" 300 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
foreach(_case IN ITEMS oracle_export oracle_qualification real_model_lock)
  edgellm_add_python_test(T-M0-03.${_case}_contract golden/${_case}_contract.py
    "golden;unit" 300)
endforeach()

edgellm_add_python_test(T-M0-03.oracle_mlx golden/oracle_mlx_check.py
  "golden;mlx" 300 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")

edgellm_add_python_test(T-M2-05.evidence integration/m205_evidence.py
  "property;unit" 120 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_add_python_test(T-M2-06.evidence integration/m206_evidence.py
  "property;unit" 120 --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(T-M0-03.oracle_mlx PROPERTIES SKIP_RETURN_CODE 77)
