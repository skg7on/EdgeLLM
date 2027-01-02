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

add_executable(edgellm_paged_kv_fixture tests/integration/paged_spike.cpp)
edgellm_configure_cxx(edgellm_paged_kv_fixture PRIVATE)
target_include_directories(edgellm_paged_kv_fixture PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/spikes/paged_kv")
add_test(NAME T-M0-05.fixture COMMAND edgellm_paged_kv_fixture)
set_tests_properties(T-M0-05.fixture PROPERTIES
  LABELS "integration;unit"
  TIMEOUT 60)

function(edgellm_add_c11_test target name source)
  add_executable(${target} ${source})
  target_include_directories(${target} PRIVATE include)
  set_target_properties(${target} PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF)
  target_compile_features(${target} PRIVATE c_std_11)
  edgellm_apply_warnings(${target})
  add_test(NAME ${name} COMMAND ${target})
  set_tests_properties(${name} PROPERTIES LABELS conformance)
endfunction()

edgellm_add_c11_test(edgellm_abi_c11 T-M0-01.abi_c11
  tests/conformance/abi_c11.c)
edgellm_add_c11_test(edgellm_abi_contract_c11 T-M0-06.abi_c11
  tests/conformance/abi_contract_c11.c)

# The same C11 source compiled a second time with the M2 table asserts and
# callbacks; the M0-01 smoke target above stays unchanged.
edgellm_add_c11_test(edgellm_m2_abi_table T-M2-02.abi_c11
  tests/conformance/abi_c11.c)
target_compile_definitions(edgellm_m2_abi_table PRIVATE EDGELLM_M2_ABI_TABLE=1)

add_executable(edgellm_abi_contract_cpp
  tests/conformance/abi_contract_cpp.cpp)
edgellm_configure_cxx(edgellm_abi_contract_cpp PRIVATE)
target_link_libraries(edgellm_abi_contract_cpp PRIVATE edgellm_core)
add_test(NAME T-M0-06.abi_cpp COMMAND edgellm_abi_contract_cpp)
set_tests_properties(T-M0-06.abi_cpp PROPERTIES
  LABELS "conformance;unit")

add_executable(edgellm_mock_events tests/conformance/mock_events.cpp)
edgellm_configure_cxx(edgellm_mock_events PRIVATE)
target_link_libraries(edgellm_mock_events PRIVATE edgellm_core)
add_test(NAME T-M0-06.mock_events COMMAND edgellm_mock_events)
set_tests_properties(T-M0-06.mock_events PROPERTIES
  LABELS "unit;conformance")

function(edgellm_add_fixture_test target name source library labels timeout)
  add_executable(${target} ${source})
  edgellm_configure_cxx(${target} PRIVATE)
  target_link_libraries(${target} PRIVATE ${library})
  target_include_directories(${target} PRIVATE tests/unit)
  target_compile_definitions(${target} PRIVATE
    EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME ${name} COMMAND ${target})
  set_tests_properties(${name} PROPERTIES LABELS "${labels}" TIMEOUT ${timeout})
endfunction()

edgellm_add_fixture_test(edgellm_m1_types T-M1-01.types
  tests/unit/error_context.cpp edgellm_core unit 60)

edgellm_add_fixture_test(edgellm_m1_json T-M1-01.json
  tests/unit/bounded_json.cpp edgellm_core unit 60)
edgellm_use_json(edgellm_m1_json)

edgellm_add_fixture_test(edgellm_m1_digest T-M1-01.digest
  tests/unit/canonical_digest.cpp edgellm_core unit 60)
edgellm_use_json(edgellm_m1_digest)

edgellm_add_fixture_test(edgellm_m1_model_spec T-M1-01.model_spec
  tests/unit/model_spec.cpp edgellm_core unit 60)
edgellm_use_json(edgellm_m1_model_spec)

edgellm_add_fixture_test(edgellm_m1_safetensors T-M1-02.safetensors
  tests/unit/safetensors.cpp edgellm_core unit 60)

edgellm_add_fixture_test(edgellm_m1_local_budget T-M1-02.budget
  tests/unit/local_budget.cpp edgellm_core unit 60)

edgellm_add_fixture_test(edgellm_m1_sequence_cursor T-M1-05.cursor
  tests/unit/sequence_cursor.cpp edgellm_core unit 60)

# The M2.04 reservation ledger admits bytes and logical slots atomically from
# the frozen memory test profile.
edgellm_add_fixture_test(edgellm_m2_04_budget T-M2-04.budget
  tests/unit/budget_governor.cpp edgellm_core "unit;conformance" 60)
edgellm_use_json(edgellm_m2_04_budget)

# The M2.04 allocation identity and reclaim test: backing-storage keying,
# aliases, shared arenas, generation reuse, dense overlap and graph-cache caps.
edgellm_add_fixture_test(edgellm_m2_04_identity T-M2-04.identity
  tests/unit/allocation_ledger.cpp edgellm_core "unit;conformance" 60)

# The M2.04 bounded-cycle qualification: 100 fixed mock cycles across the
# success/failure schedule with independent ledger and backend high-water checks.
add_executable(edgellm_m2_04_cycles tests/integration/memory_cycles.cpp)
edgellm_configure_cxx(edgellm_m2_04_cycles PRIVATE)
target_link_libraries(edgellm_m2_04_cycles PRIVATE edgellm_builtins_portable)
target_include_directories(edgellm_m2_04_cycles PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_04_cycles PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_use_json(edgellm_m2_04_cycles)
add_test(NAME T-M2-04.cycles COMMAND edgellm_m2_04_cycles)
set_tests_properties(T-M2-04.cycles PROPERTIES
  LABELS "integration;unit"
  TIMEOUT 180)

# The M2.04 model-load admission boundary: host baseline, worker quote, owner
# grant before weight payload, load/negotiation failures and shutdown reclaim.
add_executable(edgellm_m2_04_load tests/integration/memory_load.cpp)
edgellm_configure_cxx(edgellm_m2_04_load PRIVATE)
target_link_libraries(edgellm_m2_04_load PRIVATE edgellm_builtins_portable)
target_include_directories(edgellm_m2_04_load PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_04_load PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M2-04.load COMMAND edgellm_m2_04_load)
set_tests_properties(T-M2-04.load PROPERTIES
  LABELS "integration;unit"
  TIMEOUT 120)

# The M2.04 memory-report extension: sized tagged queries through the telemetry
# slot, validated owned facts, bounded change-log preservation and the
# table-backed feature check before model load.
add_executable(edgellm_m2_04_report tests/conformance/memory_report.cpp)
edgellm_configure_cxx(edgellm_m2_04_report PRIVATE)
target_link_libraries(edgellm_m2_04_report PRIVATE edgellm_builtins_portable)
target_include_directories(edgellm_m2_04_report PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_04_report PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M2-04.report COMMAND edgellm_m2_04_report)
set_tests_properties(T-M2-04.report PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 120)

# The immutable plan and private-write reservation run against the portable
# built-ins; the translation unit also compiles the engine, model, cursor and
# descriptor headers together so a name collision fails here.
add_executable(edgellm_m2_execution_plan tests/unit/execution_plan.cpp)
edgellm_configure_cxx(edgellm_m2_execution_plan PRIVATE)
target_link_libraries(edgellm_m2_execution_plan PRIVATE
  edgellm_builtins_portable)
target_include_directories(edgellm_m2_execution_plan PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
target_compile_definitions(edgellm_m2_execution_plan PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M2-03.plan COMMAND edgellm_m2_execution_plan)
set_tests_properties(T-M2-03.plan PROPERTIES
  LABELS "unit;conformance"
  TIMEOUT 60)

# edgellm_mock publicly links edgellm_core, which owns the registry itself.
add_executable(edgellm_m2_registry tests/conformance/registry.cpp)
edgellm_configure_cxx(edgellm_m2_registry PRIVATE)
target_link_libraries(edgellm_m2_registry PRIVATE edgellm_mock)
target_include_directories(edgellm_m2_registry PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
add_test(NAME T-M2-02.registry COMMAND edgellm_m2_registry)
set_tests_properties(T-M2-02.registry PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 60)

add_executable(edgellm_m2_handles tests/conformance/backend_handles.cpp)
edgellm_configure_cxx(edgellm_m2_handles PRIVATE)
target_link_libraries(edgellm_m2_handles PRIVATE edgellm_core)
target_include_directories(edgellm_m2_handles PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
add_test(NAME T-M2-02.handles COMMAND edgellm_m2_handles)
set_tests_properties(T-M2-02.handles PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 60)

add_executable(edgellm_m2_profiles tests/conformance/capabilities.cpp)
edgellm_configure_cxx(edgellm_m2_profiles PRIVATE)
target_link_libraries(edgellm_m2_profiles PRIVATE edgellm_core)
target_include_directories(edgellm_m2_profiles PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
add_test(NAME T-M2-02.profiles COMMAND edgellm_m2_profiles)
set_tests_properties(T-M2-02.profiles PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 60)

add_executable(edgellm_m2_descriptors tests/conformance/backend_descriptors.cpp)
edgellm_configure_cxx(edgellm_m2_descriptors PRIVATE)
target_link_libraries(edgellm_m2_descriptors PRIVATE edgellm_core)
target_include_directories(edgellm_m2_descriptors PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
add_test(NAME T-M2-02.descriptors COMMAND edgellm_m2_descriptors)
set_tests_properties(T-M2-02.descriptors PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 60)

# The shared built-in driver runs the same protocol against cpu_ref and mock
# through the generated portable composition target.
add_executable(edgellm_m2_builtin_execution
  tests/conformance/builtin_execution.cpp)
edgellm_configure_cxx(edgellm_m2_builtin_execution PRIVATE)
target_link_libraries(edgellm_m2_builtin_execution PRIVATE
  edgellm_builtins_portable)
target_include_directories(edgellm_m2_builtin_execution PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_builtin_execution PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME T-M2-02.cpu_ref
  COMMAND edgellm_m2_builtin_execution cpu_ref)
set_tests_properties(T-M2-02.cpu_ref PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 300)

add_test(NAME T-M2-02.mock
  COMMAND edgellm_m2_builtin_execution mock)
set_tests_properties(T-M2-02.mock PROPERTIES
  LABELS "conformance;unit"
  TIMEOUT 60)

edgellm_add_fixture_test(edgellm_m2_lifecycle T-M2-01.lifecycle
  tests/unit/request_lifecycle.cpp edgellm_core unit 60)
edgellm_use_json(edgellm_m2_lifecycle)

edgellm_add_fixture_test(edgellm_m2_queues T-M2-01.queues
  tests/integration/engine_queues.cpp edgellm_core integration 60)

edgellm_add_fixture_test(edgellm_m1_sampler T-M1-06.sampler
  tests/unit/sampler.cpp edgellm_core unit 60)

# The owner-side commit decision: a fenced plan plus a validated result becomes
# one atomic publication, with replay/invalidation policy and no fallible step
# after the reducer accepts the transition.
edgellm_add_fixture_test(edgellm_m2_transaction_commit T-M2-03.commit
  tests/unit/transaction_commit.cpp edgellm_builtins_portable
  "unit;conformance" 120)
# The typed mock-fault capability is minted only from the mock-owned header.
target_include_directories(edgellm_m2_transaction_commit PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")

# The M2.03 completion protocol runs a synchronous one-command transaction
# script: lease retention across pending, timeout and controls, serial
# identity, quarantine and verified teardown.
add_executable(edgellm_m2_completion_protocol
  tests/fault/completion_protocol.cpp)
edgellm_configure_cxx(edgellm_m2_completion_protocol PRIVATE)
target_link_libraries(edgellm_m2_completion_protocol PRIVATE edgellm_core)
add_test(NAME T-M2-03.protocol COMMAND edgellm_m2_completion_protocol)
set_tests_properties(T-M2-03.protocol PROPERTIES
  LABELS "fault;unit"
  TIMEOUT 60)

# The independent trace validator. It runs as a separate case on the same
# binary and proves the checker rejects early release, duplicate terminals,
# lost quarantine charge, missing value roots and dropped observations while
# accepting a fenced abort and a verified teardown.
add_test(NAME T-M2-03.trace COMMAND edgellm_m2_completion_protocol trace)
set_tests_properties(T-M2-03.trace PROPERTIES
  LABELS "fault;unit"
  TIMEOUT 60)

# The private-destination and submit-proof scripts run against both registered
# portable tables. The source must never advance, invalid destinations must be
# rejected before dispatch and only a proven no-work rejection may roll back.
add_executable(edgellm_m2_submission tests/fault/submission.cpp)
edgellm_configure_cxx(edgellm_m2_submission PRIVATE)
target_link_libraries(edgellm_m2_submission PRIVATE edgellm_builtins_portable)
target_include_directories(edgellm_m2_submission PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_submission PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M2-03.submission COMMAND edgellm_m2_submission)
set_tests_properties(T-M2-03.submission PROPERTIES
  LABELS "fault;conformance"
  TIMEOUT 120)

# The fence-backed device worker through the real owner loop. The mock table is
# wrapped with a test-only barrier and fault script; a manual clock and bounded
# condition waits order every pause. The engine and quarantine cases run the
# same binary with separate arguments.
add_executable(edgellm_m2_engine_transaction
  tests/integration/engine_transaction.cpp)
edgellm_configure_cxx(edgellm_m2_engine_transaction PRIVATE)
target_link_libraries(edgellm_m2_engine_transaction PRIVATE
  edgellm_builtins_portable)
target_include_directories(edgellm_m2_engine_transaction PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fault")
target_compile_definitions(edgellm_m2_engine_transaction PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME T-M2-03.engine
  COMMAND edgellm_m2_engine_transaction engine)
set_tests_properties(T-M2-03.engine PROPERTIES
  LABELS "integration;fault"
  TIMEOUT 180)

add_test(NAME T-M2-03.quarantine
  COMMAND edgellm_m2_engine_transaction quarantine)
set_tests_properties(T-M2-03.quarantine PROPERTIES
  LABELS "integration;fault"
  TIMEOUT 180)

add_test(NAME T-M2-04.transaction
  COMMAND edgellm_m2_engine_transaction transaction)
set_tests_properties(T-M2-04.transaction PROPERTIES
  LABELS "integration;fault"
  TIMEOUT 180)

add_test(NAME T-M2-04.pressure
  COMMAND edgellm_m2_engine_transaction pressure)
set_tests_properties(T-M2-04.pressure PROPERTIES
  LABELS "integration;fault"
  TIMEOUT 180)

# M2.05 test-only replay library: the transition stream, the independent
# lifecycle invariant checker and the deterministic mock/replay controls.
add_library(edgellm_replay STATIC
  tools/trace_replay/invariants.cpp
  tools/trace_replay/profile.cpp
  tools/trace_replay/trace.cpp
  tools/trace_replay/runner.cpp
  tools/trace_replay/generator.cpp
  tools/trace_replay/minimize.cpp)
edgellm_configure_cxx(edgellm_replay PUBLIC)
target_include_directories(edgellm_replay PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/tools")
target_include_directories(edgellm_replay PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_replay PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(edgellm_replay PUBLIC edgellm_builtins_portable)
edgellm_use_json(edgellm_replay)

# One driver with a mode per T-M2-05 case. Each mode exits non-zero on any
# failed check, so a missing or skipped case is visible to CTest.
add_executable(edgellm_m2_properties tests/property/lifecycle.cpp)
edgellm_configure_cxx(edgellm_m2_properties PRIVATE)
target_link_libraries(edgellm_m2_properties PRIVATE edgellm_replay)
target_include_directories(edgellm_m2_properties PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_properties PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  EDGELLM_TRACE_REPLAY_BIN="$<TARGET_FILE:edgellm_trace_replay>")
edgellm_use_json(edgellm_m2_properties)

add_test(NAME T-M2-05.invariants
  COMMAND edgellm_m2_properties invariants)
set_tests_properties(T-M2-05.invariants PROPERTIES
  LABELS "property;fault"
  TIMEOUT 60)

add_test(NAME T-M2-05.clock
  COMMAND edgellm_m2_properties clock)
set_tests_properties(T-M2-05.clock PROPERTIES
  LABELS "property;unit"
  TIMEOUT 60)

# The finite mock capacity and scripted transaction-failure boundary test:
# capacity before physical growth, aliases, refused release retry, partial
# failure refund and every scripted fault family through the real table.
add_executable(edgellm_m2_mock_lifecycle tests/fault/mock_lifecycle.cpp)
edgellm_configure_cxx(edgellm_m2_mock_lifecycle PRIVATE)
target_link_libraries(edgellm_m2_mock_lifecycle PRIVATE edgellm_builtins_portable)
target_include_directories(edgellm_m2_mock_lifecycle PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_mock_lifecycle PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_use_json(edgellm_m2_mock_lifecycle)
add_test(NAME T-M2-05.faults COMMAND edgellm_m2_mock_lifecycle)
set_tests_properties(T-M2-05.faults PROPERTIES
  LABELS "property;fault"
  TIMEOUT 120)

add_test(NAME T-M2-05.replay
  COMMAND edgellm_m2_properties replay)
set_tests_properties(T-M2-05.replay PROPERTIES
  LABELS "property;integration"
  TIMEOUT 180)

# Uninstalled trace replay tooling: qualifying campaign, fixture replay and
# offline failure minimization.
add_executable(edgellm_trace_replay tools/trace_replay/main.cpp)
edgellm_configure_cxx(edgellm_trace_replay PRIVATE)
target_link_libraries(edgellm_trace_replay PRIVATE edgellm_replay)
target_include_directories(edgellm_trace_replay PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tools"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_trace_replay PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_use_json(edgellm_trace_replay)

add_test(NAME T-M2-05.minimize
  COMMAND edgellm_m2_properties minimize)
set_tests_properties(T-M2-05.minimize PROPERTIES
  LABELS "property"
  TIMEOUT 300)

add_test(NAME T-M2-05.qualification
  COMMAND edgellm_m2_properties qualification)
set_tests_properties(T-M2-05.qualification PROPERTIES
  LABELS "property"
  TIMEOUT 3600)

# Concurrent producer / reader / cancel / shutdown stress on the CPU and
# controlled delayed mock backends without replay permits.
add_executable(edgellm_m2_lifecycle_stress tests/integration/lifecycle_stress.cpp)
edgellm_configure_cxx(edgellm_m2_lifecycle_stress PRIVATE)
target_link_libraries(edgellm_m2_lifecycle_stress PRIVATE edgellm_replay)
target_include_directories(edgellm_m2_lifecycle_stress PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends")
target_compile_definitions(edgellm_m2_lifecycle_stress PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_use_json(edgellm_m2_lifecycle_stress)
add_test(NAME T-M2-05.stress COMMAND edgellm_m2_lifecycle_stress)
set_tests_properties(T-M2-05.stress PROPERTIES
  LABELS "integration;property;fault"
  TIMEOUT 600)

edgellm_add_fixture_test(edgellm_m1_tokenizer T-M1-06.tokenizer
  tests/golden/tokenizer.cpp edgellm_core "golden;unit" 60)
edgellm_use_json(edgellm_m1_tokenizer)

edgellm_add_fixture_test(edgellm_m1_09_resolve T-M1-09.resolve
  tests/unit/local_recipe.cpp edgellm_core unit 300)
edgellm_use_json(edgellm_m1_09_resolve)

edgellm_add_fixture_test(edgellm_m1_09_tokenizer T-M1-09.tokenizer
  tests/golden/qwen_tokenizer.cpp edgellm_core "golden;unit" 300)
edgellm_use_json(edgellm_m1_09_tokenizer)

edgellm_add_fixture_test(edgellm_m1_10_tokenizer T-M1-10.tokenizer
  tests/golden/qwen_tokenizer.cpp edgellm_core "golden;unit" 300)
edgellm_use_json(edgellm_m1_10_tokenizer)
target_compile_definitions(edgellm_m1_10_tokenizer PRIVATE
  EDGELLM_QWEN3_TOKENIZER_TEST=1)

edgellm_add_fixture_test(edgellm_m1_attention_ref T-M1-03.attention
  tests/unit/attention_reference.cpp edgellm_cpu_ref unit 60)

edgellm_add_fixture_test(edgellm_m1_cpu_decoder T-M1-03.golden
  tests/golden/cpu_decoder.cpp edgellm_cpu_ref "golden;unit" 300)
edgellm_use_json(edgellm_m1_cpu_decoder)

add_executable(edgellm_m1_generation tests/integration/cli_generation.cpp
  apps/cli/generation.cpp
  apps/cli/direct_generation.cpp)
edgellm_configure_cxx(edgellm_m1_generation PRIVATE)
target_link_libraries(edgellm_m1_generation PRIVATE edgellm_core edgellm_cpu_ref)
target_include_directories(edgellm_m1_generation PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/apps/cli"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref")
target_compile_definitions(edgellm_m1_generation PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M1-06.generation COMMAND edgellm_m1_generation)
set_tests_properties(T-M1-06.generation PROPERTIES LABELS integration TIMEOUT 120)

add_executable(edgellm_m1_cli tests/integration/cli.cpp)
edgellm_configure_cxx(edgellm_m1_cli PRIVATE)
target_include_directories(edgellm_m1_cli PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
edgellm_use_json(edgellm_m1_cli)
target_compile_definitions(edgellm_m1_cli PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M1-06.cli COMMAND edgellm_m1_cli $<TARGET_FILE:edgellm_cli>)
set_tests_properties(T-M1-06.cli PROPERTIES LABELS integration TIMEOUT 120)

# GCC 13's -Warray-bounds reports false positives inside libstdc++/nlohmann
# templates instantiated in these test translation units. Keep the warning
# on project code and suppress it only for the nlohmann-consuming tests.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  foreach(_edgellm_nlohmann_test IN ITEMS
      edgellm_m1_json
      edgellm_m1_digest
      edgellm_m1_model_spec
      edgellm_m1_cpu_decoder)
    target_compile_options(${_edgellm_nlohmann_test} PRIVATE
      -Wno-array-bounds)
  endforeach()
endif()

set(_edgellm_audit_args
  "-DCOMPILE_COMMANDS=${CMAKE_BINARY_DIR}/compile_commands.json"
  "-DEDGELLM_CLI=$<TARGET_FILE:edgellm_cli>"
  "-DEDGELLM_MLX=${EDGELLM_MLX}")
if(EDGELLM_MLX)
  list(APPEND _edgellm_audit_args
    "-DEDGELLM_MLX_INCLUDE_DIR=${EDGELLM_MLX_INCLUDE_DIR}"
    "-DEDGELLM_MLX_SMOKE=$<TARGET_FILE:edgellm_mlx>"
    "-DEDGELLM_EXPECTED_MLX_LIBRARY=${EDGELLM_MLX_LIBRARY}")
endif()
add_test(NAME T-M0-01.core_audit
  COMMAND "${CMAKE_COMMAND}" ${_edgellm_audit_args}
    "-DAUDIT_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/m001-audit"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/core_include_audit.cmake")
set_tests_properties(T-M0-01.core_audit PROPERTIES LABELS unit)

# A standalone consumer of the public backend headers. It includes only the
# portable `include/` path and links no first-party library, so the M2.02 audit
# can prove the headers compile and link against the system alone. The audit
# also checks its compile command carries no private include directory.
add_executable(edgellm_m2_backend_headers
  tests/conformance/backend_headers.cpp)
edgellm_configure_cxx(edgellm_m2_backend_headers PRIVATE)
target_include_directories(edgellm_m2_backend_headers PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include")

add_test(NAME T-M2-02.core_audit
  COMMAND "${CMAKE_COMMAND}" ${_edgellm_audit_args}
    "-DPORTABLE_CONSUMER=$<TARGET_FILE:edgellm_m2_backend_headers>"
    "-DPORTABLE_CORE=$<TARGET_FILE:edgellm_core>"
    "-DPORTABLE_CONSUMER_SOURCE=tests/conformance/backend_headers.cpp"
    "-DPORTABLE_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
    "-DAUDIT_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/m202-audit"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/core_include_audit.cmake")
set_tests_properties(T-M2-02.core_audit PROPERTIES
  LABELS "unit;conformance"
  TIMEOUT 120)

# The M2.06 public embedding API: binds one verified model to the existing
# owner, device worker and ledger through the public header only.
add_executable(edgellm_m2_06_api tests/integration/engine_parity.cpp)
edgellm_configure_cxx(edgellm_m2_06_api PRIVATE)
target_link_libraries(edgellm_m2_06_api PRIVATE
  edgellm_builtins_portable
  edgellm_cli_generation)
target_include_directories(edgellm_m2_06_api PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
target_compile_definitions(edgellm_m2_06_api PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME T-M2-06.api COMMAND edgellm_m2_06_api)
set_tests_properties(T-M2-06.api PROPERTIES
  LABELS "integration;unit"
  TIMEOUT 120)

# The engine-backed streaming surface: stop-decision handoff, EOS policies,
# cancellation and a forced preemption/replay with unique positions.
add_test(NAME T-M2-06.stream COMMAND edgellm_m2_06_api stream)
set_tests_properties(T-M2-06.stream PROPERTIES
  LABELS "integration;fault"
  TIMEOUT 120)

# The M2.06 retryable shutdown and bounded mock lifetime qualification. The
# mock table is wrapped with a test-only poll barrier; one binary serves the
# held-fence shutdown case and the 100-cycle lifetime case.
add_executable(edgellm_m2_06_shutdown tests/integration/shutdown.cpp)
edgellm_configure_cxx(edgellm_m2_06_shutdown PRIVATE)
target_link_libraries(edgellm_m2_06_shutdown PRIVATE edgellm_builtins_portable)
target_include_directories(edgellm_m2_06_shutdown PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
target_compile_definitions(edgellm_m2_06_shutdown PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_use_json(edgellm_m2_06_shutdown)

add_test(NAME T-M2-06.shutdown
  COMMAND edgellm_m2_06_shutdown shutdown)
set_tests_properties(T-M2-06.shutdown PROPERTIES
  LABELS "integration;fault"
  TIMEOUT 120)

add_test(NAME T-M2-06.cycles
  COMMAND edgellm_m2_06_shutdown cycles)
set_tests_properties(T-M2-06.cycles PROPERTIES
  LABELS "integration;unit"
  TIMEOUT 180)

find_program(EDGELLM_CLANG_FORMAT NAMES clang-format)
if(EDGELLM_CLANG_FORMAT)
  add_test(NAME T-M0-01.format
    COMMAND "${CMAKE_COMMAND}"
      "-DCLANG_FORMAT=${EDGELLM_CLANG_FORMAT}"
      "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/format_check.cmake")
  set_tests_properties(T-M0-01.format PROPERTIES LABELS unit)
else()
  message(STATUS
    "clang-format not found; T-M0-01.format is not registered")
endif()
