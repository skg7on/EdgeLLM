# M0.06 Contract Lock and M0 Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lock the draft runtime contracts (typed C ABI, C++20 `Result<T>`, mock event protocol), publish the 48-work-package gate catalog, and generate a machine-checked M0 gate from the actual M0.01–M0.05 evidence.

**Architecture:** M0.06 is a contract and validation slice, not a runtime slice. It extends the existing C11 header and adds a portable C++ result type, then builds an offline Python validator that maps every work package to its prerequisites, acceptance IDs, evidence directory and release profiles. The validator evaluates candidate evidence (including a route C / dense-only fixture) and rolls the six M0 package gates into `artifacts/M0/gate.json`. No scheduler, model execution or device state is added.

**Tech Stack:** C11 (ABI header only), C++20, CMake/CTest, Python 3 standard library (offline tooling only), JSON, GitHub Actions `ubuntu-24.04-arm`.

**Spec:**
- [M0.06 work package](../../implementation/detailed/M0-feasibility.md#m006--lock-the-contracts-and-declare-the-first-gate)
- [RFC 0.2 §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design)
- [Execution guide](../../implementation/high-level/00-execution-guide.md)
- [Issue #10](https://github.com/skg7on/EdgeLLM/issues/10)
- [ADR 0002](../adr/0002-mlx-api.md), [ADR 0003](../adr/0003-physical-kv.md)

## Global Constraints

- Every covered source, header, script and build file starts with the verbatim Apache-2.0 header from `.claude/rules/license-headers.md`. Header lines are not reflowed.
- The core is C++20. C11 appears only at the ABI boundary (`include/edgellm/backend/abi.h` and its C consumers).
- Python is offline tooling only. No Python enters the runtime, the installed prefix or the C/C++ targets.
- The ABI remains a draft: `ELLM_ABI_MAJOR=1`, `ELLM_ABI_MINOR=1` after this slice. M2 may add internal fields; M6 freezes the public v1 layout.
- Evidence states are exactly `PASS`, `FAIL`, `NOT_RUN`, `N/A`. A mandatory `NOT_RUN` never qualifies. Missing hardware is `NOT_RUN`.
- Every required gate row must resolve to a real file on the declared target. Do not fabricate a row, log or digest.
- Work in the isolated worktree under `.claude/worktrees/`. The branch must be named `feat/m0-06-contract-lock-gate` (the worktree directory name may keep the Claude-generated `+` form).
- Run with `--no-tests=error`; a CTest filter that matches zero tests is a failure.
- Commit only small logs, JSON and source. Do not commit build trees, installed prefixes, `.gputrace` payloads, Python `__pycache__` or model weights.
- PR title: `feat: [M0.06] lock draft contracts and validate the M0 gate (#10)`. End commit messages with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Current Repository State

- M0.05 is implemented on `feat/m0-05-physical-kv-paging`; route B was selected and ADR 0003 is accepted.
- `include/edgellm/backend/abi.h` is the M0.01 draft ABI. It does not yet have typed handles or operation descriptors.
- `include/edgellm/types.hpp` does not exist.
- `configs/gates/`, `fixtures/gates/`, `tools/gates/validate.py`, `tests/conformance/gate_contract.py` and `tests/conformance/abi_contract_c11.c` do not exist.
- `artifacts/M0/M0.01`, `M0.02`, `M0.03` and `M0.05` contain committed evidence. `artifacts/M0/M0.04` does not exist; M0.04 evidence is the frozen locks under `configs/bench/locks/`.
- `tools/gates/m0_05.py` already validates the M0.05 route package. M0.06 must reuse it, not duplicate it.

## File Structure

| File | Responsibility |
|---|---|
| `include/edgellm/backend/abi.h` | Draft C ABI: status values, handle encoding, header validation, feature bits, state disposition, result selection, operation descriptors, mock script descriptor |
| `include/edgellm/types.hpp` | C++20 `Error`, `StatusCode`, `Result<T>`, `Result<void>`, `Status`, `ok()` / `fail()` helpers, ABI status mapping |
| `include/edgellm/backend/mock_events.hpp` | Deterministic pending → completed success/error event script for M2.05 |
| `tests/conformance/abi_c11.c` | Existing M0.01 ABI layout test; update the version assertion |
| `tests/conformance/abi_contract_c11.c` | `T-M0-06.abi_c11`: new C11 descriptor sizes, offsets, handle encoding and header checks |
| `tests/conformance/abi_contract_cpp.cpp` | `T-M0-06.abi_cpp`: `Result<T>` / `Result<void>` behavior and status mapping |
| `tests/conformance/mock_events.cpp` | `T-M0-06.mock_events`: pending → OK and pending → error scripts, terminal repetition, reset |
| `configs/gates/v0.1.json` | The 48 work packages with owners, prerequisites, acceptance IDs, evidence paths, profiles and targets |
| `tools/gates/validate.py` | Catalog validation, candidate evaluation, M0 rollup and CLI |
| `tests/conformance/catalog_contract.py` | `T-M0-06.catalog`: completeness, uniqueness, evidence-path shape and acyclicity |
| `tests/conformance/gate_contract.py` | `T-M0-06.contract`: duplicate IDs, missing receipts, wrong target, route C behavior, rollup mutations |
| `fixtures/gates/route-c-dense/candidate.json` | Dense candidate with a documented route C paging decision |
| `fixtures/gates/route-c-dense/evidence/M0.0x.json` | One receipt row per M0 package |
| `docs/adr/0004-execution-ownership.md` | Cursor/frontier, handle ownership, lease lifetime, completion, mock event protocol, M2/M6 split |
| `docs/adr/0005-memory-and-capabilities.md` | Ledger arithmetic, shared-arena counting, per-device/per-model negotiation, trust boundaries |
| `docs/adr/0006-benchmark.md` | Matched benchmark protocol, metrics, sample counts, lock policy, rollback rule |
| `artifacts/M0/M0.01/gate.json` … `M0.04/gate.json` | Per-package gate summaries used by the rollup |
| `artifacts/M0/M0.06/` | M0.06 evidence package: README, environment, validator report, logs, red evidence, gate |
| `artifacts/M0/gate.json` | Generated M0 milestone gate |
| `CMakeLists.txt` | Register all `T-M0-06.*` tests |
| `.github/workflows/linux-arm64-ci.yml` | Run `T-M0-06` on Linux ARM64 |

---

## Task 0: Create the isolated M0.06 worktree

**Files:**
- No repository files.

**Interfaces:**
- Produces: branch `feat/m0-06-contract-lock-gate` with M0.05 as its base.

- [ ] **Step 1: Create the worktree from the M0.05 branch**

Run from the repository root:

```sh
git worktree add .claude/worktrees/feat+m0-06-contract-lock-gate \
  -b feat/m0-06-contract-lock-gate feat/m0-05-physical-kv-paging
cd .claude/worktrees/feat+m0-06-contract-lock-gate
git status --short
```

Expected: a clean worktree on `feat/m0-06-contract-lock-gate`.

- [ ] **Step 2: Verify the M0.05 baseline is present**

```sh
test -f artifacts/M0/M0.05/gate.json
test -f docs/adr/0003-physical-kv.md
test -f tools/gates/m0_05.py
python3 -I tools/gates/m0_05.py --package artifacts/M0/M0.05
```

Expected: `M0.05 gate: PASS`.

---

## Task 1: Extend the draft C ABI with typed handles and operation descriptors

**Files:**
- Modify: `include/edgellm/backend/abi.h`
- Modify: `tests/conformance/abi_c11.c`
- Create: `tests/conformance/abi_contract_c11.c`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: existing `ellm_header`, `ellm_status`, `ellm_handle`, `ellm_batch_desc`, `ellm_memory_estimate`, `ellm_completion`.
- Produces:
  - `ELLM_STATUS_BACKPRESSURE = -10`
  - `ELLM_HANDLE_INVALID`, `ELLM_HANDLE_{NONE,DEVICE,MODEL,ARENA,SEQUENCE,RESERVATION,PLAN,EVENT,RESULT}`
  - `ellm_handle_make`, `ellm_handle_kind`, `ellm_handle_owner`, `ellm_handle_generation`, `ellm_handle_index`
  - `ellm_check_header`
  - `ELLM_FEATURE_*`, `ELLM_SELECTION_*`, `ELLM_STATE_*`
  - `ellm_estimate_desc`, `ellm_prepare_desc`, `ellm_submit_desc`, `ellm_poll_desc`, `ellm_result_item`, `ellm_result_desc`, `ellm_release_desc`, `ellm_mock_event_step`, `ellm_mock_event_script`

- [ ] **Step 1: Write the failing C11 contract test**

Create `tests/conformance/abi_contract_c11.c`:

```c
// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// T-M0-06.abi_c11: the M0.06 draft descriptors compile as strict C11 and
// expose fixed, versioned layouts on LP64 ARM64.

#include <stddef.h>
#include <stdint.h>

#include <edgellm/backend/abi.h>

_Static_assert(ELLM_ABI_VERSION == ((uint32_t)0x00010001u),
               "unexpected ABI version");
_Static_assert(ELLM_STATUS_BACKPRESSURE == -10, "backpressure status");
_Static_assert(ELLM_STATUS_OK == 0, "success status");
_Static_assert(ELLM_STATUS_PENDING > 0, "pending is not a failure");
_Static_assert(ELLM_STATUS_ABI_MISMATCH < 0, "ABI mismatch is a failure");

_Static_assert(sizeof(ellm_estimate_desc) == 32, "ellm_estimate_desc layout");
_Static_assert(sizeof(ellm_prepare_desc) == 48, "ellm_prepare_desc layout");
_Static_assert(sizeof(ellm_submit_desc) == 24, "ellm_submit_desc layout");
_Static_assert(sizeof(ellm_poll_desc) == 32, "ellm_poll_desc layout");
_Static_assert(sizeof(ellm_result_item) == 56, "ellm_result_item layout");
_Static_assert(sizeof(ellm_result_desc) == 40, "ellm_result_desc layout");
_Static_assert(sizeof(ellm_release_desc) == 24, "ellm_release_desc layout");
_Static_assert(sizeof(ellm_mock_event_step) == 16,
               "ellm_mock_event_step layout");
_Static_assert(sizeof(ellm_mock_event_script) == 24,
               "ellm_mock_event_script layout");

_Static_assert(offsetof(ellm_estimate_desc, header) == 0,
               "estimate header must be first");
_Static_assert(offsetof(ellm_prepare_desc, header) == 0,
               "prepare header must be first");
_Static_assert(offsetof(ellm_submit_desc, header) == 0,
               "submit header must be first");
_Static_assert(offsetof(ellm_poll_desc, header) == 0,
               "poll header must be first");
_Static_assert(offsetof(ellm_result_desc, header) == 0,
               "result header must be first");
_Static_assert(offsetof(ellm_release_desc, header) == 0,
               "release header must be first");
_Static_assert(offsetof(ellm_mock_event_script, header) == 0,
               "mock script header must be first");

static void init_header(ellm_header *header, uint32_t size) {
  header->abi_version = ELLM_ABI_VERSION;
  header->struct_size = size;
}

int main(void) {
  const ellm_handle model =
      ellm_handle_make(ELLM_HANDLE_MODEL, 3u, 9u, 42u);
  if (model == ELLM_HANDLE_INVALID) {
    return 1;
  }
  if (ellm_handle_kind(model) != ELLM_HANDLE_MODEL) {
    return 2;
  }
  if (ellm_handle_owner(model) != 3u) {
    return 3;
  }
  if (ellm_handle_generation(model) != 9u) {
    return 4;
  }
  if (ellm_handle_index(model) != 42u) {
    return 5;
  }
  if (ellm_handle_make(ELLM_HANDLE_NONE, 0u, 0u, 0u) !=
      ELLM_HANDLE_INVALID) {
    return 6;
  }
  if (ellm_handle_make(16u, 0u, 0u, 0u) != ELLM_HANDLE_INVALID) {
    return 7;
  }
  if (ellm_handle_make(ELLM_HANDLE_MODEL, 256u, 0u, 0u) !=
      ELLM_HANDLE_INVALID) {
    return 8;
  }
  if (ellm_handle_make(ELLM_HANDLE_MODEL, 0u, (1u << 20), 0u) !=
      ELLM_HANDLE_INVALID) {
    return 9;
  }

  ellm_header header;
  init_header(&header, (uint32_t)sizeof(header));
  if (ellm_check_header(&header, (uint32_t)sizeof(header)) !=
      ELLM_STATUS_OK) {
    return 10;
  }
  ellm_header bad = header;
  bad.abi_version = ((uint32_t)2u << 16);
  if (ellm_check_header(&bad, (uint32_t)sizeof(bad)) !=
      ELLM_STATUS_ABI_MISMATCH) {
    return 11;
  }
  bad = header;
  bad.struct_size = 4u;
  if (ellm_check_header(&bad, (uint32_t)sizeof(bad)) !=
      ELLM_STATUS_ABI_MISMATCH) {
    return 12;
  }
  if (ellm_check_header(NULL, (uint32_t)sizeof(header)) !=
      ELLM_STATUS_INVALID_ARGUMENT) {
    return 13;
  }

  ellm_estimate_desc estimate = {0};
  init_header(&estimate.header, (uint32_t)sizeof(estimate));
  if (ellm_check_header(&estimate.header, (uint32_t)sizeof(estimate)) !=
      ELLM_STATUS_OK) {
    return 14;
  }

  ellm_prepare_desc prepare = {0};
  init_header(&prepare.header, (uint32_t)sizeof(prepare));
  if (ellm_check_header(&prepare.header, (uint32_t)sizeof(prepare)) !=
      ELLM_STATUS_OK) {
    return 15;
  }

  ellm_submit_desc submit = {0};
  init_header(&submit.header, (uint32_t)sizeof(submit));
  if (ellm_check_header(&submit.header, (uint32_t)sizeof(submit)) !=
      ELLM_STATUS_OK) {
    return 16;
  }

  ellm_poll_desc poll = {0};
  init_header(&poll.header, (uint32_t)sizeof(poll));
  if (ellm_check_header(&poll.header, (uint32_t)sizeof(poll)) !=
      ELLM_STATUS_OK) {
    return 17;
  }

  ellm_result_desc result = {0};
  init_header(&result.header, (uint32_t)sizeof(result));
  if (ellm_check_header(&result.header, (uint32_t)sizeof(result)) !=
      ELLM_STATUS_OK) {
    return 18;
  }

  ellm_release_desc release = {0};
  init_header(&release.header, (uint32_t)sizeof(release));
  if (ellm_check_header(&release.header, (uint32_t)sizeof(release)) !=
      ELLM_STATUS_OK) {
    return 19;
  }

  ellm_mock_event_script script = {0};
  init_header(&script.header, (uint32_t)sizeof(script));
  if (ellm_check_header(&script.header, (uint32_t)sizeof(script)) !=
      ELLM_STATUS_OK) {
    return 20;
  }

  return 0;
}
```

- [ ] **Step 2: Register the failing test**

In `CMakeLists.txt`, immediately after the existing `T-M0-01.abi_c11` registration (around line 199), add:

```cmake
  add_executable(edgellm_abi_contract_c11
    tests/conformance/abi_contract_c11.c)
  target_include_directories(edgellm_abi_contract_c11 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
  set_target_properties(edgellm_abi_contract_c11 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF)
  target_compile_features(edgellm_abi_contract_c11 PRIVATE c_std_11)
  edgellm_apply_warnings(edgellm_abi_contract_c11)
  add_test(NAME T-M0-06.abi_c11 COMMAND edgellm_abi_contract_c11)
  set_tests_properties(T-M0-06.abi_c11 PROPERTIES
    LABELS "conformance")
```

- [ ] **Step 3: Run the test and confirm it fails for the right reason**

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_c11$'
```

Expected: build failure naming `ellm_estimate_desc` or another missing type. Preserve the first diagnostic for `artifacts/M0/M0.06/red-evidence.md`.

- [ ] **Step 4: Implement the ABI additions**

Edit `include/edgellm/backend/abi.h`:

1. Change the minor version:

```c
#define ELLM_ABI_MAJOR 1u
#define ELLM_ABI_MINOR 1u
```

2. Add `<stddef.h>` next to `<stdint.h>`.

3. Add the backpressure status after `ELLM_STATUS_ABI_MISMATCH`:

```c
  ELLM_STATUS_ABI_MISMATCH = -9,
  ELLM_STATUS_BACKPRESSURE = -10
```

4. Add feature bits after the emission-policy enum:

```c
// Negotiated execution features. Device/SDK capabilities intersect with the
// model-specific execution profile; a required feature that is absent fails
// closed.
enum {
  ELLM_FEATURE_DENSE = 1u << 0,
  ELLM_FEATURE_PAGED = 1u << 1,
  ELLM_FEATURE_OPAQUE = 1u << 2,
  ELLM_FEATURE_RAGGED_BATCH = 1u << 3,
  ELLM_FEATURE_SNAPSHOT = 1u << 4,
  ELLM_FEATURE_DEVICE_SAMPLING = 1u << 5,
  ELLM_FEATURE_PREFIX_SHARING = 1u << 6
};

// Result selection and state disposition. A preserved state is still valid;
// a replaced state has a new committed prefix; an invalid state must replay.
enum {
  ELLM_SELECTION_NONE = 0,
  ELLM_SELECTION_LOGITS = 1,
  ELLM_SELECTION_TOKEN = 2
};

enum {
  ELLM_STATE_PRESERVED = 0,
  ELLM_STATE_REPLACED = 1,
  ELLM_STATE_INVALID = 2
};
```

5. Replace the `typedef uint64_t ellm_handle;` line with:

```c
typedef uint64_t ellm_handle;

#define ELLM_HANDLE_INVALID ((ellm_handle)0)

// Handle kinds. Zero is never a valid handle, so a zeroed descriptor cannot
// name a live object.
enum {
  ELLM_HANDLE_NONE = 0,
  ELLM_HANDLE_DEVICE = 1,
  ELLM_HANDLE_MODEL = 2,
  ELLM_HANDLE_ARENA = 3,
  ELLM_HANDLE_SEQUENCE = 4,
  ELLM_HANDLE_RESERVATION = 5,
  ELLM_HANDLE_PLAN = 6,
  ELLM_HANDLE_EVENT = 7,
  ELLM_HANDLE_RESULT = 8
};

// Layout: [kind:4][owner:8][generation:20][index:32]. The owner scopes the
// handle to one device/model/arena; the generation rejects stale handles.
#define ELLM_HANDLE_KIND_BITS 4u
#define ELLM_HANDLE_OWNER_BITS 8u
#define ELLM_HANDLE_GENERATION_BITS 20u
#define ELLM_HANDLE_INDEX_BITS 32u

static inline ellm_handle ellm_handle_make(uint32_t kind, uint32_t owner,
                                           uint32_t generation,
                                           uint32_t index) {
  if (kind == ELLM_HANDLE_NONE || kind >= (1u << ELLM_HANDLE_KIND_BITS) ||
      owner >= (1u << ELLM_HANDLE_OWNER_BITS) ||
      generation >= (1u << ELLM_HANDLE_GENERATION_BITS)) {
    return ELLM_HANDLE_INVALID;
  }
  return ((ellm_handle)kind << 60) | ((ellm_handle)owner << 52) |
         ((ellm_handle)generation << 32) | (ellm_handle)index;
}

static inline uint32_t ellm_handle_kind(ellm_handle handle) {
  return (uint32_t)((handle >> 60) & 0xfu);
}

static inline uint32_t ellm_handle_owner(ellm_handle handle) {
  return (uint32_t)((handle >> 52) & 0xffu);
}

static inline uint32_t ellm_handle_generation(ellm_handle handle) {
  return (uint32_t)((handle >> 32) & 0xfffffu);
}

static inline uint32_t ellm_handle_index(ellm_handle handle) {
  return (uint32_t)(handle & 0xffffffffu);
}
```

6. After the `ellm_header` typedef, add:

```c
// Validate a versioned descriptor. The caller passes the full size it
// allocated. A newer minor version with a larger structure is accepted; a
// smaller structure or a different major version is an ABI mismatch.
static inline ellm_status ellm_check_header(const ellm_header *header,
                                            uint32_t expected_size) {
  if (header == NULL) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if ((header->abi_version >> 16) != ELLM_ABI_MAJOR) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  if (header->struct_size < expected_size) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  return ELLM_STATUS_OK;
}
```

7. After `ellm_completion`, add the operation descriptors:

```c
// Typed operation descriptors. Every descriptor starts with a header and
// every output pointer is caller-allocated. These are tentative: M2 owns the
// implementation and the complete function table; M6 freezes the public v1
// offsets.
typedef struct ellm_estimate_desc {
  ellm_header header;
  ellm_handle model;
  const ellm_batch_desc *batch;
  ellm_memory_estimate *estimate_out;
} ellm_estimate_desc;

typedef struct ellm_prepare_desc {
  ellm_header header;
  ellm_handle model;
  ellm_handle reservation;
  const ellm_batch_desc *batch;
  uint64_t epoch;
  ellm_handle *plan_out;
} ellm_prepare_desc;

typedef struct ellm_submit_desc {
  ellm_header header;
  ellm_handle plan;
  ellm_handle *event_out;
} ellm_submit_desc;

typedef struct ellm_poll_desc {
  ellm_header header;
  ellm_handle event;
  uint64_t timeout_ns;
  ellm_completion *completion_out;
} ellm_poll_desc;

typedef struct ellm_result_item {
  ellm_request_key request;
  uint64_t epoch;
  uint32_t processed_count;
  uint32_t state_disposition;
  ellm_range selected;
  ellm_handle selected_data;
  uint32_t selected_count;
  uint32_t reserved;
} ellm_result_item;

typedef struct ellm_result_desc {
  ellm_header header;
  ellm_handle model;
  uint32_t selection_mode;
  uint32_t item_capacity;
  ellm_result_item *items;
  uint64_t item_count;
} ellm_result_desc;

typedef struct ellm_release_desc {
  ellm_header header;
  ellm_handle handle;
  uint32_t kind;
  uint32_t flags;
} ellm_release_desc;

// Deterministic mock event script. A pending step is observed first; a
// terminal step is repeated on later polls. The operation status is
// meaningful only when completion_state is COMPLETION_OK or ERROR.
typedef struct ellm_mock_event_step {
  uint32_t completion_state;
  int32_t operation_status;
  uint64_t delay_ns;
} ellm_mock_event_step;

typedef struct ellm_mock_event_script {
  ellm_header header;
  const ellm_mock_event_step *steps;
  uint64_t step_count;
} ellm_mock_event_script;
```

8. Update the existing `tests/conformance/abi_c11.c` version assertion:

```c
_Static_assert(ELLM_ABI_VERSION == ((uint32_t)0x00010001u),
               "unexpected ABI version");
```

- [ ] **Step 5: Run both ABI tests**

```sh
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-(01[.]abi_c11|06[.]abi_c11)$'
```

Expected: both pass. If a size assertion fails, inspect with `pahole` or a temporary `printf` of `sizeof`; do not change the test to match a broken layout without an ADR note.

- [ ] **Step 6: Commit**

```sh
git add include/edgellm/backend/abi.h tests/conformance/abi_c11.c \
  tests/conformance/abi_contract_c11.c CMakeLists.txt
git commit -m "feat: [M0.06] extend the draft ABI with typed descriptors" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 2: Add the C++20 `Result<T>` contract

**Files:**
- Create: `include/edgellm/types.hpp`
- Create: `tests/conformance/abi_contract_cpp.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `ellm_status`, `ellm_status` enum values from `abi.h`.
- Produces:
  - `edgellm::StatusCode`
  - `edgellm::Error`
  - `edgellm::Result<T>`, `edgellm::Result<void>`, `edgellm::Status`
  - `edgellm::to_status_code(ellm_status)`, `edgellm::to_abi_status(StatusCode)`
  - `edgellm::ok(value)`, `edgellm::ok()`, `edgellm::fail<T>(Error)`

- [ ] **Step 1: Write the failing C++ consumer**

Create `tests/conformance/abi_contract_cpp.cpp`:

```cpp
// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// T-M0-06.abi_cpp: the C++ Result contract distinguishes success from
// failure, carries a typed status, supports move-only values and maps every
// ABI status without exceptions.

#include <cstdio>
#include <memory>
#include <string_view>
#include <utility>

#include <edgellm/backend/abi.h>
#include <edgellm/types.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void test_value_result() {
  auto success = edgellm::ok(7);
  CHECK(success.has_value());
  CHECK(static_cast<bool>(success));
  CHECK(success.value() == 7);

  auto failure = edgellm::fail<int>(
      edgellm::Error(edgellm::StatusCode::unsupported_capability,
                     "paged state is not negotiated"));
  CHECK(!failure.has_value());
  CHECK(!static_cast<bool>(failure));
  CHECK(failure.error().code() ==
        edgellm::StatusCode::unsupported_capability);
  CHECK(failure.error().context() == "paged state is not negotiated");
}

void test_void_result() {
  edgellm::Result<void> success;
  CHECK(success.has_value());
  success.value();

  edgellm::Result<void> failure(edgellm::Error(
      edgellm::StatusCode::device_lost, "fence never observed"));
  CHECK(!failure.has_value());
  CHECK(!static_cast<bool>(failure));
  CHECK(failure.error().code() == edgellm::StatusCode::device_lost);
  CHECK(failure.error().context() == "fence never observed");
}

void test_move_only_value() {
  auto result = edgellm::ok(std::make_unique<int>(11));
  CHECK(result.has_value());
  CHECK(*result.value() == 11);

  auto moved = std::move(result);
  CHECK(moved.has_value());
  CHECK(*moved.value() == 11);
}

void test_status_mapping() {
  CHECK(edgellm::to_status_code(ELLM_STATUS_OK) ==
        edgellm::StatusCode::ok);
  CHECK(edgellm::to_status_code(ELLM_STATUS_PENDING) ==
        edgellm::StatusCode::pending);
  CHECK(edgellm::to_status_code(ELLM_STATUS_TIMEOUT) ==
        edgellm::StatusCode::timeout);
  CHECK(edgellm::to_status_code(ELLM_STATUS_BACKPRESSURE) ==
        edgellm::StatusCode::backpressure);
  CHECK(edgellm::to_status_code(ELLM_STATUS_DEVICE_LOST) ==
        edgellm::StatusCode::device_lost);
  CHECK(edgellm::to_status_code(-999) ==
        edgellm::StatusCode::internal_invariant);

  CHECK(edgellm::to_abi_status(edgellm::StatusCode::ok) == ELLM_STATUS_OK);
  CHECK(edgellm::to_abi_status(edgellm::StatusCode::backpressure) ==
        ELLM_STATUS_BACKPRESSURE);
  CHECK(edgellm::to_abi_status(edgellm::StatusCode::abi_mismatch) ==
        ELLM_STATUS_ABI_MISMATCH);
}

void test_error_default() {
  edgellm::Error error;
  CHECK(error.ok());
  CHECK(error.code() == edgellm::StatusCode::ok);
  CHECK(error.context().empty());
}

} // namespace

int main() {
  test_value_result();
  test_void_result();
  test_move_only_value();
  test_status_mapping();
  test_error_default();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
```

- [ ] **Step 2: Register the failing test**

In `CMakeLists.txt`, after the `T-M0-06.abi_c11` block, add:

```cmake
  add_executable(edgellm_abi_contract_cpp
    tests/conformance/abi_contract_cpp.cpp)
  target_compile_features(edgellm_abi_contract_cpp PRIVATE cxx_std_20)
  set_target_properties(edgellm_abi_contract_cpp PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_abi_contract_cpp PRIVATE edgellm_core)
  edgellm_apply_warnings(edgellm_abi_contract_cpp)
  add_test(NAME T-M0-06.abi_cpp COMMAND edgellm_abi_contract_cpp)
  set_tests_properties(T-M0-06.abi_cpp PROPERTIES
    LABELS "conformance;unit")
```

- [ ] **Step 3: Run and confirm the header is missing**

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_cpp$'
```

Expected: `fatal error: 'edgellm/types.hpp' file not found`.

- [ ] **Step 4: Implement `include/edgellm/types.hpp`**

```cpp
// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>
#include <exception>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include <edgellm/backend/abi.h>

namespace edgellm {

// Mirrors the fixed-width values in backend/abi.h. A value that does not
// appear in this enum maps to internal_invariant at the boundary.
enum class StatusCode : std::int32_t {
  ok = ELLM_STATUS_OK,
  pending = ELLM_STATUS_PENDING,
  timeout = ELLM_STATUS_TIMEOUT,
  invalid_argument = ELLM_STATUS_INVALID_ARGUMENT,
  unsupported_capability = ELLM_STATUS_UNSUPPORTED_CAPABILITY,
  resource_exhausted = ELLM_STATUS_RESOURCE_EXHAUSTED,
  cancelled = ELLM_STATUS_CANCELLED,
  deadline_exceeded = ELLM_STATUS_DEADLINE_EXCEEDED,
  device_lost = ELLM_STATUS_DEVICE_LOST,
  internal_invariant = ELLM_STATUS_INTERNAL_INVARIANT,
  io_error = ELLM_STATUS_IO_ERROR,
  abi_mismatch = ELLM_STATUS_ABI_MISMATCH,
  backpressure = ELLM_STATUS_BACKPRESSURE
};

static_assert(static_cast<std::int32_t>(StatusCode::ok) == ELLM_STATUS_OK);
static_assert(static_cast<std::int32_t>(StatusCode::pending) ==
              ELLM_STATUS_PENDING);
static_assert(static_cast<std::int32_t>(StatusCode::backpressure) ==
              ELLM_STATUS_BACKPRESSURE);
static_assert(static_cast<std::int32_t>(StatusCode::abi_mismatch) ==
              ELLM_STATUS_ABI_MISMATCH);

// Error carries a typed code plus a non-owning context string. The context
// must be a string literal or outlive the Error; Result does not own it.
class [[nodiscard]] Error {
public:
  constexpr Error() noexcept = default;
  constexpr explicit Error(StatusCode code) noexcept : code_(code) {}
  constexpr Error(StatusCode code, std::string_view context) noexcept
      : code_(code), context_(context) {}

  [[nodiscard]] constexpr StatusCode code() const noexcept { return code_; }
  [[nodiscard]] constexpr std::string_view context() const noexcept {
    return context_;
  }
  [[nodiscard]] constexpr bool ok() const noexcept {
    return code_ == StatusCode::ok;
  }

private:
  StatusCode code_ = StatusCode::ok;
  std::string_view context_{};
};

constexpr StatusCode to_status_code(ellm_status status) noexcept {
  switch (status) {
  case ELLM_STATUS_OK:
    return StatusCode::ok;
  case ELLM_STATUS_PENDING:
    return StatusCode::pending;
  case ELLM_STATUS_TIMEOUT:
    return StatusCode::timeout;
  case ELLM_STATUS_INVALID_ARGUMENT:
    return StatusCode::invalid_argument;
  case ELLM_STATUS_UNSUPPORTED_CAPABILITY:
    return StatusCode::unsupported_capability;
  case ELLM_STATUS_RESOURCE_EXHAUSTED:
    return StatusCode::resource_exhausted;
  case ELLM_STATUS_CANCELLED:
    return StatusCode::cancelled;
  case ELLM_STATUS_DEADLINE_EXCEEDED:
    return StatusCode::deadline_exceeded;
  case ELLM_STATUS_DEVICE_LOST:
    return StatusCode::device_lost;
  case ELLM_STATUS_INTERNAL_INVARIANT:
    return StatusCode::internal_invariant;
  case ELLM_STATUS_IO_ERROR:
    return StatusCode::io_error;
  case ELLM_STATUS_ABI_MISMATCH:
    return StatusCode::abi_mismatch;
  case ELLM_STATUS_BACKPRESSURE:
    return StatusCode::backpressure;
  default:
    return StatusCode::internal_invariant;
  }
}

constexpr ellm_status to_abi_status(StatusCode code) noexcept {
  return static_cast<ellm_status>(code);
}

// Result<T> is a non-throwing discriminated union. Accessing value() on an
// error or error() on a value is a precondition violation and terminates;
// callers must check has_value() or operator bool first.
template <typename T> class [[nodiscard]] Result {
public:
  using value_type = T;

  Result(T value) : storage_(std::in_place_index<0>, std::move(value)) {}
  Result(Error error) : storage_(std::in_place_index<1>, error) {
    if (error.ok()) {
      std::terminate();
    }
  }

  Result(const Result &) = default;
  Result(Result &&) noexcept = default;
  Result &operator=(const Result &) = default;
  Result &operator=(Result &&) noexcept = default;
  ~Result() = default;

  [[nodiscard]] bool has_value() const noexcept {
    return storage_.index() == 0;
  }
  explicit operator bool() const noexcept { return has_value(); }

  T &value() & { return *require_value(); }
  const T &value() const & { return *require_value(); }
  T &&value() && { return std::move(*require_value()); }

  [[nodiscard]] Error error() const noexcept { return require_error(); }

private:
  T *require_value() noexcept {
    T *value = std::get_if<0>(&storage_);
    if (value == nullptr) {
      std::terminate();
    }
    return value;
  }

  const T *require_value() const noexcept {
    const T *value = std::get_if<0>(&storage_);
    if (value == nullptr) {
      std::terminate();
    }
    return value;
  }

  [[nodiscard]] Error require_error() const noexcept {
    const Error *error = std::get_if<1>(&storage_);
    if (error == nullptr) {
      std::terminate();
    }
    return *error;
  }

  std::variant<T, Error> storage_;
};

template <> class [[nodiscard]] Result<void> {
public:
  Result() noexcept = default;
  Result(Error error) noexcept : error_(error) {
    if (error.ok()) {
      std::terminate();
    }
  }

  [[nodiscard]] bool has_value() const noexcept { return !error_.has_value(); }
  explicit operator bool() const noexcept { return has_value(); }

  void value() const noexcept {
    if (!has_value()) {
      std::terminate();
    }
  }

  [[nodiscard]] Error error() const noexcept {
    if (!error_.has_value()) {
      std::terminate();
    }
    return *error_;
  }

private:
  std::optional<Error> error_;
};

using Status = Result<void>;

template <typename T> [[nodiscard]] Result<std::decay_t<T>> ok(T &&value) {
  return Result<std::decay_t<T>>(std::forward<T>(value));
}

[[nodiscard]] inline Result<void> ok() noexcept { return Result<void>(); }

template <typename T = void> [[nodiscard]] Result<T> fail(Error error) {
  return Result<T>(error);
}

} // namespace edgellm
```

- [ ] **Step 5: Run the C++ contract**

```sh
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_cpp$'
```

Expected: `100% tests passed` with no stderr output.

- [ ] **Step 6: Commit**

```sh
git add include/edgellm/types.hpp tests/conformance/abi_contract_cpp.cpp \
  CMakeLists.txt
git commit -m "feat: [M0.06] add the C++20 Result contract" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 3: Define the deterministic mock event protocol

**Files:**
- Create: `include/edgellm/backend/mock_events.hpp`
- Create: `tests/conformance/mock_events.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `edgellm::StatusCode`, `edgellm::Error`.
- Produces:
  - `edgellm::CompletionState { pending, ok, error }`
  - `edgellm::MockEventStep { state, operation_status, delay_ns }`
  - `edgellm::MockEventPoll { state, operation_status, delay_ns }`
  - `edgellm::MockEventStream(span<const MockEventStep>)`, `poll()`, `reset()`, `exhausted()`

- [ ] **Step 1: Write the failing test**

Create `tests/conformance/mock_events.cpp`:

```cpp
// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// T-M0-06.mock_events: the mock event script reports pending first, then
// exactly one terminal success or error, and repeats the terminal state.

#include <cstdio>
#include <span>

#include <edgellm/backend/mock_events.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void test_pending_then_ok() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 5},
      {edgellm::CompletionState::ok, edgellm::StatusCode::ok, 0},
  };
  edgellm::MockEventStream stream(steps);

  auto first = stream.poll();
  CHECK(first.state == edgellm::CompletionState::pending);
  CHECK(first.operation_status == edgellm::StatusCode::ok);
  CHECK(first.delay_ns == 5);
  CHECK(!stream.exhausted());

  auto second = stream.poll();
  CHECK(second.state == edgellm::CompletionState::ok);
  CHECK(second.delay_ns == 0);
  CHECK(stream.exhausted());

  auto repeated = stream.poll();
  CHECK(repeated.state == edgellm::CompletionState::ok);
}

void test_pending_then_error() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 1},
      {edgellm::CompletionState::error, edgellm::StatusCode::device_lost, 0},
  };
  edgellm::MockEventStream stream(steps);

  CHECK(stream.poll().state == edgellm::CompletionState::pending);
  auto terminal = stream.poll();
  CHECK(terminal.state == edgellm::CompletionState::error);
  CHECK(terminal.operation_status == edgellm::StatusCode::device_lost);
  CHECK(stream.poll().state == edgellm::CompletionState::error);
}

void test_reset_and_empty_script() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 2},
      {edgellm::CompletionState::ok, edgellm::StatusCode::ok, 0},
  };
  edgellm::MockEventStream stream(steps);
  CHECK(stream.poll().state == edgellm::CompletionState::pending);
  stream.reset();
  CHECK(!stream.exhausted());
  CHECK(stream.poll().state == edgellm::CompletionState::pending);

  edgellm::MockEventStream empty(
      std::span<const edgellm::MockEventStep>{});
  auto poll = empty.poll();
  CHECK(poll.state == edgellm::CompletionState::error);
  CHECK(poll.operation_status == edgellm::StatusCode::internal_invariant);
}

} // namespace

int main() {
  test_pending_then_ok();
  test_pending_then_error();
  test_reset_and_empty_script();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
```

- [ ] **Step 2: Register the failing test**

In `CMakeLists.txt`, after the `T-M0-06.abi_cpp` block, add:

```cmake
  add_executable(edgellm_mock_events tests/conformance/mock_events.cpp)
  target_compile_features(edgellm_mock_events PRIVATE cxx_std_20)
  set_target_properties(edgellm_mock_events PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(edgellm_mock_events PRIVATE edgellm_core)
  edgellm_apply_warnings(edgellm_mock_events)
  add_test(NAME T-M0-06.mock_events COMMAND edgellm_mock_events)
  set_tests_properties(T-M0-06.mock_events PROPERTIES
    LABELS "unit;conformance")
```

- [ ] **Step 3: Run and confirm the header is missing**

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]mock_events$'
```

Expected: `fatal error: 'edgellm/backend/mock_events.hpp' file not found`.

- [ ] **Step 4: Implement the header**

Create `include/edgellm/backend/mock_events.hpp`:

```cpp
// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include <edgellm/types.hpp>

namespace edgellm {

// Readiness is not success. A pending step only reports that the mock has not
// reached a terminal state yet.
enum class CompletionState : std::uint8_t { pending = 0, ok = 1, error = 2 };

struct MockEventStep {
  CompletionState state = CompletionState::pending;
  StatusCode operation_status = StatusCode::ok;
  std::uint64_t delay_ns = 0;
};

struct MockEventPoll {
  CompletionState state = CompletionState::pending;
  StatusCode operation_status = StatusCode::ok;
  std::uint64_t delay_ns = 0;
};

// Deterministic script interpreter used by M2.05. The stream owns no steps;
// the caller keeps the step array alive for the stream's lifetime. After the
// last step, poll() repeats the terminal result.
class MockEventStream {
public:
  explicit MockEventStream(std::span<const MockEventStep> steps) noexcept
      : steps_(steps) {}

  [[nodiscard]] MockEventPoll poll() noexcept {
    if (steps_.empty()) {
      return {CompletionState::error, StatusCode::internal_invariant, 0};
    }
    if (index_ >= steps_.size()) {
      return last_;
    }
    const MockEventStep &step = steps_[index_++];
    last_ = {step.state, step.operation_status, step.delay_ns};
    return last_;
  }

  void reset() noexcept {
    index_ = 0;
    last_ = {};
  }

  [[nodiscard]] bool exhausted() const noexcept {
    return index_ >= steps_.size();
  }

private:
  std::span<const MockEventStep> steps_;
  std::size_t index_ = 0;
  MockEventPoll last_{};
};

} // namespace edgellm
```

Note: the shipped implementation hardens this reference. A script that ends in
`pending` fails closed with `internal_invariant` instead of repeating pending
forever, so pending is never treated as success.

- [ ] **Step 5: Run the test**

```sh
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]mock_events$'
```

Expected: pass.

- [ ] **Step 6: Commit**

```sh
git add include/edgellm/backend/mock_events.hpp \
  tests/conformance/mock_events.cpp CMakeLists.txt
git commit -m "feat: [M0.06] define the mock event protocol" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 4: Author the v0.1 work-package catalog

**Files:**
- Create: `configs/gates/v0.1.json`
- Create: `tests/conformance/catalog_contract.py`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces:
  - `profile_sets` and `target_sets` used by `tools/gates/validate.py`.
  - 48 work packages `M0.01`–`M7.06` with `owners`, `requires`, `acceptance`, `evidence`, `profiles`, `targets`, and optional `conditional_requires`.

- [ ] **Step 1: Write the failing catalog contract**

Create `tests/conformance/catalog_contract.py`:

```python
#!/usr/bin/env python3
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

"""T-M0-06.catalog: the v0.1 catalog is complete, unique and acyclic."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = REPO_ROOT / "configs" / "gates" / "v0.1.json"
EXPECTED_IDS = (
    [f"M0.{index:02d}" for index in range(1, 7)]
    + [f"M1.{index:02d}" for index in range(1, 8)]
    + [f"M2.{index:02d}" for index in range(1, 7)]
    + [f"M3.{index:02d}" for index in range(1, 7)]
    + [f"M4.{index:02d}" for index in range(1, 7)]
    + [f"M5.{index:02d}" for index in range(1, 7)]
    + [f"M6.{index:02d}" for index in range(1, 6)]
    + [f"M7.{index:02d}" for index in range(1, 7)]
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    try:
        payload = json.loads(CATALOG.read_text())
    except OSError as error:
        print(f"T-M0-06.catalog: FAIL: cannot read {CATALOG}: {error}",
              file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(f"T-M0-06.catalog: FAIL: {error}", file=sys.stderr)
        return 1

    try:
        require(payload.get("schema") == 1, "catalog schema is not 1")
        profiles = payload.get("release_profiles")
        require(isinstance(profiles, list) and len(profiles) == 5,
                "expected five release profiles")
        profile_sets = payload.get("profile_sets", {})
        target_sets = payload.get("target_sets", {})
        packages = payload.get("work_packages")
        require(isinstance(packages, list), "work_packages is not a list")
        require(len(packages) == 48, f"expected 48 packages, got {len(packages)}")

        ids = [package.get("id") for package in packages]
        require(len(set(ids)) == 48, "duplicate work-package ID")
        require(set(ids) == set(EXPECTED_IDS), "work-package ID set is incomplete")

        acceptance = []
        for package in packages:
            package_id = package["id"]
            require(package.get("title"), f"{package_id} has no title")
            require(isinstance(package.get("owners"), list)
                    and package["owners"], f"{package_id} has no owners")
            require(set(package["owners"]) <= {"A", "B", "C"},
                    f"{package_id} has an unknown owner")
            require(isinstance(package.get("requires"), list),
                    f"{package_id} has no requires list")
            require(package["requires"] != [package_id],
                    f"{package_id} requires itself")
            expected_acceptance = ["T-" + package_id.replace(".", "-")]
            require(package.get("acceptance") == expected_acceptance,
                    f"{package_id} acceptance is not {expected_acceptance}")
            acceptance.extend(package["acceptance"])
            require(package.get("evidence") ==
                    f"artifacts/{package_id.split('.')[0]}/{package_id}/",
                    f"{package_id} evidence path is not canonical")
            require(isinstance(package.get("profiles"), (str, list)),
                    f"{package_id} has no profiles")
            require(isinstance(package.get("targets"), (str, list)),
                    f"{package_id} has no targets")
            for dependency in package["requires"]:
                require(dependency in ids,
                        f"{package_id} requires unknown {dependency}")
            for dependency, reason in package.get("conditional_requires", {}).items():
                require(dependency in ids,
                        f"{package_id} conditionally requires unknown {dependency}")
                require(isinstance(reason, str) and reason.strip(),
                        f"{package_id} conditional requirement has no reason")

        require(len(set(acceptance)) == len(acceptance),
                "duplicate acceptance ID")

        for name in ("all", "dense", "paged", "spec", "vendor"):
            require(name in profile_sets, f"missing profile set {name}")
            require(set(profile_sets[name]) <= set(profiles),
                    f"profile set {name} has an unknown profile")
        for name in ("mac", "portable"):
            require(name in target_sets, f"missing target set {name}")

        graph = {
            package["id"]: set(package["requires"])
            | set(package.get("conditional_requires", {}))
            for package in packages
        }
        state = {}

        def visit(node, stack):
            if state.get(node) == 1:
                raise ValueError(
                    "dependency cycle: " + " -> ".join(stack + [node]))
            if state.get(node) == 2:
                return
            state[node] = 1
            for dependency in sorted(graph[node]):
                visit(dependency, stack + [node])
            state[node] = 2

        for node in sorted(graph):
            visit(node, [])
    except ValueError as error:
        print(f"T-M0-06.catalog: FAIL: {error}", file=sys.stderr)
        return 1

    print("T-M0-06.catalog: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Register the failing test**

Inside the existing `if(Python3_Interpreter_FOUND)` block in `CMakeLists.txt`, add:

```cmake
    add_test(NAME T-M0-06.catalog
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/catalog_contract.py")
    set_tests_properties(T-M0-06.catalog PROPERTIES
      LABELS "unit;conformance"
      TIMEOUT 60)
```

- [ ] **Step 3: Run and confirm the catalog is missing**

```sh
cmake --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]catalog$'
```

Expected: `FAIL: cannot read .../configs/gates/v0.1.json`.

- [ ] **Step 4: Write `configs/gates/v0.1.json`**

Use this exact content:

```json
{
  "schema": 1,
  "catalog": "v0.1",
  "revision": "2026-12-05",
  "release_profiles": [
    "dense-stable",
    "paged-stable",
    "paged-experimental",
    "spec-experimental",
    "vendor-ready"
  ],
  "profile_sets": {
    "all": ["dense-stable", "paged-stable", "paged-experimental", "spec-experimental", "vendor-ready"],
    "dense": ["dense-stable", "paged-stable", "paged-experimental", "spec-experimental"],
    "paged": ["paged-stable", "paged-experimental"],
    "spec": ["spec-experimental"],
    "vendor": ["vendor-ready"]
  },
  "target_sets": {
    "mac": ["apple-m5"],
    "portable": ["apple-m5", "linux-arm64"]
  },
  "work_packages": [
    {"id": "M0.01", "title": "Build the smallest installed native program", "owners": ["A"], "requires": [], "acceptance": ["T-M0-01"], "evidence": "artifacts/M0/M0.01/", "profiles": "all", "targets": "portable"},
    {"id": "M0.02", "title": "Establish native operator, memory and completion behavior", "owners": ["B"], "requires": ["M0.01"], "acceptance": ["T-M0-02"], "evidence": "artifacts/M0/M0.02/", "profiles": "dense", "targets": "mac"},
    {"id": "M0.03", "title": "Lock models and produce numerical and tokenizer fixtures", "owners": ["C", "B"], "requires": ["M0.01"], "acceptance": ["T-M0-03"], "evidence": "artifacts/M0/M0.03/", "profiles": "all", "targets": "portable"},
    {"id": "M0.04", "title": "Freeze the comparison protocol and reference workloads", "owners": ["C"], "requires": ["M0.03"], "acceptance": ["T-M0-04"], "evidence": "artifacts/M0/M0.04/", "profiles": "dense", "targets": "mac"},
    {"id": "M0.05", "title": "Decide whether direct physical paging is feasible", "owners": ["B"], "requires": ["M0.02"], "acceptance": ["T-M0-05"], "evidence": "artifacts/M0/M0.05/", "profiles": "all", "targets": "mac"},
    {"id": "M0.06", "title": "Lock the contracts and declare the first gate", "owners": ["A", "B", "C"], "requires": ["M0.01", "M0.02", "M0.03", "M0.04", "M0.05"], "acceptance": ["T-M0-06"], "evidence": "artifacts/M0/M0.06/", "profiles": "all", "targets": "portable"},

    {"id": "M1.01", "title": "Validate the recipe before allocating weights", "owners": ["A"], "requires": ["M0.01", "M0.03"], "acceptance": ["T-M1-01"], "evidence": "artifacts/M1/M1.01/", "profiles": "dense", "targets": "mac"},
    {"id": "M1.02", "title": "Validate shards and load packed weights transactionally", "owners": ["A", "B"], "requires": ["M1.01"], "acceptance": ["T-M1-02"], "evidence": "artifacts/M1/M1.02/", "profiles": "dense", "targets": "mac"},
    {"id": "M1.03", "title": "Build an independent tiny numerical reference", "owners": ["C"], "requires": ["M1.01"], "acceptance": ["T-M1-03"], "evidence": "artifacts/M1/M1.03/", "profiles": "dense", "targets": "mac"},
    {"id": "M1.04", "title": "Lower the dense Qwen2.5 forward pass to MLX", "owners": ["B"], "requires": ["M1.01", "M1.02"], "acceptance": ["T-M1-04"], "evidence": "artifacts/M1/M1.04/", "profiles": "dense", "targets": "mac"},
    {"id": "M1.05", "title": "Append dense KV and commit the token cursor", "owners": ["B", "A"], "requires": ["M1.04"], "acceptance": ["T-M1-05"], "evidence": "artifacts/M1/M1.05/", "profiles": "dense", "targets": "mac"},
    {"id": "M1.06", "title": "Expose token-ID generation, sampling and streaming", "owners": ["A", "C"], "requires": ["M1.01", "M1.05"], "acceptance": ["T-M1-06"], "evidence": "artifacts/M1/M1.06/", "profiles": "dense", "targets": "mac"},
    {"id": "M1.07", "title": "Qualify Qwen3 and measure the batch-1 gap", "owners": ["B", "C"], "requires": ["M1.04", "M1.05", "M1.06"], "acceptance": ["T-M1-07"], "evidence": "artifacts/M1/M1.07/", "profiles": "dense", "targets": "mac"},

    {"id": "M2.01", "title": "Request table, event loop and ingress", "owners": ["A"], "requires": ["M0.06", "M1.06"], "acceptance": ["T-M2-01"], "evidence": "artifacts/M2/M2.01/", "profiles": "all", "targets": "mac"},
    {"id": "M2.02", "title": "Backend contract and registry", "owners": ["A", "B"], "requires": ["M0.06", "M1.02"], "acceptance": ["T-M2-02"], "evidence": "artifacts/M2/M2.02/", "profiles": "all", "targets": "portable"},
    {"id": "M2.03", "title": "Completion adapter and transactional state", "owners": ["B", "A"], "requires": ["M2.01", "M2.02"], "acceptance": ["T-M2-03"], "evidence": "artifacts/M2/M2.03/", "profiles": "all", "targets": "mac"},
    {"id": "M2.04", "title": "Budget governor and reservation ledger", "owners": ["A", "B"], "requires": ["M2.02", "M2.03"], "acceptance": ["T-M2-04"], "evidence": "artifacts/M2/M2.04/", "profiles": "all", "targets": "mac"},
    {"id": "M2.05", "title": "Mock backend, deterministic trace and property tests", "owners": ["C"], "requires": ["M2.01", "M2.02", "M2.03", "M2.04"], "acceptance": ["T-M2-05"], "evidence": "artifacts/M2/M2.05/", "profiles": "all", "targets": "portable"},
    {"id": "M2.06", "title": "ARM64 portability and embedding API", "owners": ["A", "C"], "requires": ["M2.01", "M2.02", "M2.03", "M2.04", "M2.05"], "acceptance": ["T-M2-06"], "evidence": "artifacts/M2/M2.06/", "profiles": "all", "targets": "portable"},

    {"id": "M3.01", "title": "Scheduler input/output and progress accounting", "owners": ["A"], "requires": ["M1.05", "M2.01", "M2.02", "M2.03", "M2.04", "M2.05"], "acceptance": ["T-M3-01"], "evidence": "artifacts/M3/M3.01/", "profiles": "dense", "targets": "mac"},
    {"id": "M3.02", "title": "Admission, fairness and memory pressure policy", "owners": ["A"], "requires": ["M3.01"], "acceptance": ["T-M3-02"], "evidence": "artifacts/M3/M3.02/", "profiles": "dense", "targets": "mac"},
    {"id": "M3.03", "title": "Dense compatible batched execution", "owners": ["B"], "requires": ["M1.04", "M1.05", "M2.02", "M3.01"], "acceptance": ["T-M3-03"], "evidence": "artifacts/M3/M3.03/", "profiles": "dense", "targets": "mac"},
    {"id": "M3.04", "title": "Chunked prefill and selected logits", "owners": ["B", "A"], "requires": ["M3.01", "M3.03"], "acceptance": ["T-M3-04"], "evidence": "artifacts/M3/M3.04/", "profiles": "dense", "targets": "mac"},
    {"id": "M3.05", "title": "Cost model and scheduler calibration", "owners": ["A", "C"], "requires": ["M3.03", "M3.04"], "acceptance": ["T-M3-05"], "evidence": "artifacts/M3/M3.05/", "profiles": "dense", "targets": "mac"},
    {"id": "M3.06", "title": "Trace-driven benchmark and optional loopback server", "owners": ["C", "A"], "requires": ["M0.04", "M1.07", "M3.01", "M3.02", "M3.03", "M3.04", "M3.05"], "acceptance": ["T-M3-06"], "evidence": "artifacts/M3/M3.06/", "profiles": "dense", "targets": "mac"},

    {"id": "M4.01", "title": "Page pool, generation and reference ownership", "owners": ["A"], "requires": ["M2.03", "M2.04"], "acceptance": ["T-M4-01"], "evidence": "artifacts/M4/M4.01/", "profiles": "paged", "targets": "mac"},
    {"id": "M4.02", "title": "Page-aligned radix index", "owners": ["A"], "requires": ["M4.01"], "acceptance": ["T-M4-02"], "evidence": "artifacts/M4/M4.02/", "profiles": "paged", "targets": "mac"},
    {"id": "M4.03", "title": "Physical layout and GPU page-write", "owners": ["B"], "requires": ["M0.05", "M4.01"], "conditional_requires": {"M0.05": "physical route A or B; route C records exclusion"}, "acceptance": ["T-M4-03"], "evidence": "artifacts/M4/M4.03/", "profiles": "paged", "targets": "mac"},
    {"id": "M4.04", "title": "Direct paged decode attention", "owners": ["B"], "requires": ["M4.03"], "acceptance": ["T-M4-04"], "evidence": "artifacts/M4/M4.04/", "profiles": "paged", "targets": "mac"},
    {"id": "M4.05", "title": "Paged prefill and full-model integration", "owners": ["B", "A"], "requires": ["M4.02", "M4.03", "M4.04"], "acceptance": ["T-M4-05"], "evidence": "artifacts/M4/M4.05/", "profiles": "paged", "targets": "mac"},
    {"id": "M4.06", "title": "Profile and feature gate", "owners": ["C", "B", "A"], "requires": ["M4.01", "M4.02", "M4.03", "M4.04", "M4.05"], "acceptance": ["T-M4-06"], "evidence": "artifacts/M4/M4.06/", "profiles": "paged", "targets": "mac"},

    {"id": "M5.01", "title": "Critical-path measurement and optimization backlog", "owners": ["C", "B"], "requires": ["M3.06"], "acceptance": ["T-M5-01"], "evidence": "artifacts/M5/M5.01/", "profiles": "dense", "targets": "mac"},
    {"id": "M5.02", "title": "Persistent request and batch buffers", "owners": ["A", "B"], "requires": ["M5.01"], "acceptance": ["T-M5-02"], "evidence": "artifacts/M5/M5.02/", "profiles": "dense", "targets": "mac"},
    {"id": "M5.03", "title": "Asynchronous execution and bounded overlap", "owners": ["A", "B"], "requires": ["M2.03", "M5.02"], "acceptance": ["T-M5-03"], "evidence": "artifacts/M5/M5.03/", "profiles": "dense", "targets": "mac"},
    {"id": "M5.04", "title": "Device sampling and graph/shape specialization", "owners": ["B"], "requires": ["M5.01", "M5.02"], "acceptance": ["T-M5-04"], "evidence": "artifacts/M5/M5.04/", "profiles": "dense", "targets": "mac"},
    {"id": "M5.05", "title": "Kernel optimization experiments", "owners": ["B", "C"], "requires": ["M5.01"], "acceptance": ["T-M5-05"], "evidence": "artifacts/M5/M5.05/", "profiles": "dense", "targets": "mac"},
    {"id": "M5.06", "title": "Policy calibration and matched qualification", "owners": ["A", "C"], "requires": ["M5.02", "M5.03", "M5.04", "M5.05"], "acceptance": ["T-M5-06"], "evidence": "artifacts/M5/M5.06/", "profiles": "dense", "targets": "mac"},

    {"id": "M6.01", "title": "Freeze v1 C ABI and SDK", "owners": ["A"], "requires": ["M2.02", "M2.03"], "acceptance": ["T-M6-01"], "evidence": "artifacts/M6/M6.01/", "profiles": "all", "targets": "portable"},
    {"id": "M6.02", "title": "Self-registering dynamic plugin loader", "owners": ["A", "B"], "requires": ["M2.02", "M6.01"], "acceptance": ["T-M6-02"], "evidence": "artifacts/M6/M6.02/", "profiles": "all", "targets": "portable"},
    {"id": "M6.03", "title": "Graph-only and optional CPU backend examples", "owners": ["B", "C"], "requires": ["M2.04", "M6.01", "M6.02"], "acceptance": ["T-M6-03"], "evidence": "artifacts/M6/M6.03/", "profiles": "all", "targets": "portable"},
    {"id": "M6.04", "title": "Common backend conformance suite", "owners": ["C"], "requires": ["M6.01", "M6.02", "M6.03"], "acceptance": ["T-M6-04"], "evidence": "artifacts/M6/M6.04/", "profiles": "all", "targets": "portable"},
    {"id": "M6.05", "title": "Optional greedy n-gram speculation", "owners": ["A", "B", "C"], "requires": ["M2.03", "M2.04", "M5.06"], "conditional_requires": {"M4.05": "paged speculation only"}, "acceptance": ["T-M6-05"], "evidence": "artifacts/M6/M6.05/", "profiles": "spec", "targets": "mac"},

    {"id": "M7.01", "title": "Freeze release candidate and capability matrix", "owners": ["A", "B", "C"], "requires": ["M3.06", "M5.06", "M6.04"], "acceptance": ["T-M7-01"], "evidence": "artifacts/M7/M7.01/", "profiles": "all", "targets": "portable"},
    {"id": "M7.02", "title": "Correctness, security and fault regression", "owners": ["C", "A"], "requires": ["M7.01"], "acceptance": ["T-M7-02"], "evidence": "artifacts/M7/M7.02/", "profiles": "all", "targets": "mac"},
    {"id": "M7.03", "title": "Real hardware stress, memory pressure and soak", "owners": ["B", "C"], "requires": ["M7.01"], "acceptance": ["T-M7-03"], "evidence": "artifacts/M7/M7.03/", "profiles": "all", "targets": "mac"},
    {"id": "M7.04", "title": "Final benchmark and resource qualification", "owners": ["C", "B"], "requires": ["M0.04", "M5.06", "M7.01"], "acceptance": ["T-M7-04"], "evidence": "artifacts/M7/M7.04/", "profiles": "all", "targets": "mac"},
    {"id": "M7.05", "title": "Packaging, SDK integration and deployment docs", "owners": ["A", "B"], "requires": ["M6.01", "M7.02"], "acceptance": ["T-M7-05"], "evidence": "artifacts/M7/M7.05/", "profiles": "all", "targets": "portable"},
    {"id": "M7.06", "title": "Release decision and follow-up", "owners": ["A", "B", "C"], "requires": ["M7.01", "M7.02", "M7.03", "M7.04", "M7.05"], "acceptance": ["T-M7-06"], "evidence": "artifacts/M7/M7.06/", "profiles": "all", "targets": "portable"}
  ]
}
```

- [ ] **Step 5: Run the catalog contract**

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]catalog$'
```

Expected: `T-M0-06.catalog: PASS`.

- [ ] **Step 6: Commit**

```sh
git add configs/gates/v0.1.json tests/conformance/catalog_contract.py \
  CMakeLists.txt
git commit -m "feat: [M0.06] add the v0.1 work-package catalog" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 5: Implement the gate validator and the route C fixture

**Files:**
- Create: `tools/gates/validate.py`
- Create: `fixtures/gates/route-c-dense/candidate.json`
- Create: `fixtures/gates/route-c-dense/evidence/M0.01.json` … `M0.06.json`
- Create: `tests/conformance/gate_contract.py`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `configs/gates/v0.1.json`, `tools/gates/m0_05.py`.
- Produces:
  - `load_catalog(path) -> dict`
  - `validate_catalog(catalog) -> None`
  - `evaluate_candidate(catalog, candidate, *, profile, milestone=None, evidence_root=REPO_ROOT) -> dict`
  - `build_rollup(catalog, repo_root, revision, *, write=True, out=None) -> dict`
  - CLI subcommands `catalog`, `evaluate`, `rollup`

- [ ] **Step 1: Write the failing validator contract**

Create `tests/conformance/gate_contract.py`:

```python
#!/usr/bin/env python3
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

"""T-M0-06.contract: catalog and candidate validation.

The mutation cases prove that a duplicate acceptance ID, an unknown
prerequisite, a cycle, a missing mandatory receipt, a wrong target, a
NOT_RUN relabelled as PASS, or a route C candidate with hardware paging
enabled is rejected. The unmutated route C fixture must qualify for the
dense profile at M0.
"""

import copy
import importlib.util
import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "configs" / "gates" / "v0.1.json"
CANDIDATE_PATH = (
    REPO_ROOT / "fixtures" / "gates" / "route-c-dense" / "candidate.json"
)


def load_validator():
    path = REPO_ROOT / "tools" / "gates" / "validate.py"
    spec = importlib.util.spec_from_file_location("gate_validator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CatalogContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.catalog = json.loads(CATALOG_PATH.read_text())

    def test_real_catalog_validates(self):
        self.validator.validate_catalog(self.catalog)

    def test_duplicate_acceptance_is_rejected(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["work_packages"][1]["acceptance"] = ["T-M0-01"]
        with self.assertRaisesRegex(ValueError, "duplicate acceptance"):
            self.validator.validate_catalog(catalog)

    def test_unknown_prerequisite_is_rejected(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["work_packages"][1]["requires"].append("M9.99")
        with self.assertRaisesRegex(ValueError, "unknown M9.99"):
            self.validator.validate_catalog(catalog)

    def test_cycle_is_rejected(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["work_packages"][0]["requires"] = ["M0.06"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.validator.validate_catalog(catalog)


class CandidateContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.catalog = json.loads(CATALOG_PATH.read_text())
        cls.candidate = json.loads(CANDIDATE_PATH.read_text())

    def evaluate(self, candidate, profile="dense-stable", milestone="M0"):
        return self.validator.evaluate_candidate(
            self.catalog,
            candidate,
            profile=profile,
            milestone=milestone,
            evidence_root=REPO_ROOT,
        )

    def test_route_c_dense_candidate_qualifies(self):
        result = self.evaluate(self.candidate)
        self.assertEqual(result["decision"], "PASS")
        self.assertEqual(result["profile"], "dense-stable")
        self.assertEqual(result["target"], "apple-m5")
        self.assertEqual(result["acceptance_ids"], 6)

    def test_missing_hardware_receipt_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["rows"] = [
            row for row in candidate["rows"] if row["package"] != "M0.02"
        ]
        with self.assertRaisesRegex(ValueError, "missing required receipt.*M0.02"):
            self.evaluate(candidate)

    def test_wrong_target_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.02":
                row["target"] = "linux-arm64"
        with self.assertRaisesRegex(ValueError, "M0.02.*expected apple-m5"):
            self.evaluate(candidate)

    def test_not_run_is_not_pass(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.01":
                row["status"] = "NOT_RUN"
                row["reason"] = "no receipt"
        with self.assertRaisesRegex(ValueError, "M0.01.*NOT_RUN"):
            self.evaluate(candidate)

    def test_route_c_cannot_enable_hardware_paging(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["paging"]["hardware_paging_enabled"] = True
        with self.assertRaisesRegex(ValueError, "route C cannot enable"):
            self.evaluate(candidate)

    def test_route_c_requires_documented_decision(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.05":
                row["evidence"] = (
                    "fixtures/gates/route-c-dense/evidence/M0.05-unspecified.json"
                    "#T-M0-05"
                )
        with self.assertRaisesRegex(ValueError, "not documented"):
            self.evaluate(candidate)

    def test_paged_profile_requires_m4_rows(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["profile"] = "paged-experimental"
        with self.assertRaisesRegex(ValueError, "missing required receipt.*M4.01"):
            self.evaluate(
                candidate, profile="paged-experimental", milestone="M4"
            )


class RollupContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.catalog = json.loads(CATALOG_PATH.read_text())

    @unittest.skipUnless(
        (REPO_ROOT / "artifacts/M0/gate.json").is_file(),
        "artifacts/M0/gate.json is generated after the Linux ARM64 run",
    )
    def test_checked_in_m0_gate_matches_rollup(self):
        generated = self.validator.build_rollup(
            self.catalog, REPO_ROOT, "test-revision", write=False
        )
        checked = json.loads((REPO_ROOT / "artifacts/M0/gate.json").read_text())
        generated_rows = {
            (row["work_package"], row["id"], row["status"])
            for row in generated["rows"]
        }
        checked_rows = {
            (row["work_package"], row["id"], row["status"])
            for row in checked["rows"]
        }
        self.assertEqual(generated_rows, checked_rows)
        self.assertEqual(
            generated["catalog"]["sha256"], checked["catalog"]["sha256"]
        )
        self.assertEqual(generated["decision"], "PASS")
        self.assertEqual(checked["decision"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
```

- [ ] **Step 2: Register the failing test**

In `CMakeLists.txt`, next to `T-M0-06.catalog`, add:

```cmake
    add_test(NAME T-M0-06.contract
      COMMAND "${Python3_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/gate_contract.py")
    set_tests_properties(T-M0-06.contract PROPERTIES
      LABELS "unit;conformance"
      TIMEOUT 120)
```

- [ ] **Step 3: Run and confirm `validate.py` is missing**

```sh
cmake --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]contract$'
```

Expected: `FileNotFoundError` or `cannot load .../tools/gates/validate.py`.

- [ ] **Step 4: Implement `tools/gates/validate.py`**

Use this exact content:

```python
#!/usr/bin/env python3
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

"""M0.06 contract catalog and gate validator.

The catalog maps all 48 work packages to their prerequisites, owners,
acceptance IDs, evidence directories and release profiles. `evaluate_candidate`
accepts a candidate only when every acceptance row required by the selected
profile and milestone is PASS on the declared target and resolves to a real
receipt. `build_rollup` aggregates the six M0 package gates into
`artifacts/M0/gate.json` after rechecking the M0.01-M0.05 evidence sources.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STATUSES = ("PASS", "FAIL", "NOT_RUN", "N/A")
M0_PACKAGES = ("M0.01", "M0.02", "M0.03", "M0.04", "M0.05", "M0.06")
EXPECTED_IDS = (
    [f"M0.{index:02d}" for index in range(1, 7)]
    + [f"M1.{index:02d}" for index in range(1, 8)]
    + [f"M2.{index:02d}" for index in range(1, 7)]
    + [f"M3.{index:02d}" for index in range(1, 7)]
    + [f"M4.{index:02d}" for index in range(1, 7)]
    + [f"M5.{index:02d}" for index in range(1, 7)]
    + [f"M6.{index:02d}" for index in range(1, 6)]
    + [f"M7.{index:02d}" for index in range(1, 7)]
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_catalog(path):
    return _load_json(path)


def _resolve_set(value, sets, field, package_id):
    if isinstance(value, str):
        _require(value in sets, f"{package_id} has unknown {field} set {value!r}")
        return list(sets[value])
    _require(isinstance(value, list), f"{package_id} {field} is not a list")
    return list(value)


def _profiles(package, catalog):
    return _resolve_set(
        package["profiles"], catalog["profile_sets"], "profile", package["id"]
    )


def _targets(package, catalog):
    return _resolve_set(
        package["targets"], catalog["target_sets"], "target", package["id"]
    )


def validate_catalog(catalog):
    _require(catalog.get("schema") == 1, "catalog schema is not 1")
    profiles = catalog.get("release_profiles")
    _require(isinstance(profiles, list) and len(profiles) == 5,
             "catalog must declare five release profiles")
    profile_sets = catalog.get("profile_sets")
    target_sets = catalog.get("target_sets")
    _require(isinstance(profile_sets, dict), "profile_sets is missing")
    _require(isinstance(target_sets, dict), "target_sets is missing")
    for name in ("all", "dense", "paged", "spec", "vendor"):
        _require(name in profile_sets, f"profile set {name} is missing")
        _require(set(profile_sets[name]) <= set(profiles),
                 f"profile set {name} has an unknown profile")
    for name in ("mac", "portable"):
        _require(name in target_sets, f"target set {name} is missing")

    packages = catalog.get("work_packages")
    _require(isinstance(packages, list), "work_packages is not a list")
    _require(len(packages) == 48, f"expected 48 packages, got {len(packages)}")
    ids = [package.get("id") for package in packages]
    _require(len(set(ids)) == 48, "duplicate work-package ID")
    _require(set(ids) == set(EXPECTED_IDS), "work-package ID set is incomplete")

    acceptance = []
    for package in packages:
        package_id = package["id"]
        _require(package.get("title"), f"{package_id} has no title")
        owners = package.get("owners")
        _require(isinstance(owners, list) and owners,
                 f"{package_id} has no owners")
        _require(set(owners) <= {"A", "B", "C"},
                 f"{package_id} has an unknown owner")
        requires = package.get("requires")
        _require(isinstance(requires, list), f"{package_id} has no requires list")
        _require(package_id not in requires, f"{package_id} requires itself")
        package_acceptance = package.get("acceptance")
        _require(isinstance(package_acceptance, list) and package_acceptance,
                 f"{package_id} has no acceptance IDs")
        acceptance.extend(package_acceptance)
        _require(package.get("evidence") ==
                 f"artifacts/{package_id.split('.')[0]}/{package_id}/",
                 f"{package_id} evidence path is not canonical")
        resolved_profiles = _profiles(package, catalog)
        _require(set(resolved_profiles) <= set(profiles),
                 f"{package_id} has an unknown profile")
        resolved_targets = _targets(package, catalog)
        _require(set(resolved_targets) <= set().union(*target_sets.values()),
                 f"{package_id} has an unknown target")
        for dependency in requires:
            _require(dependency in ids,
                     f"{package_id} requires unknown {dependency}")
        for dependency, reason in package.get("conditional_requires", {}).items():
            _require(dependency in ids,
                     f"{package_id} conditionally requires unknown {dependency}")
            _require(isinstance(reason, str) and reason.strip(),
                     f"{package_id} conditional requirement has no reason")
    _require(len(set(acceptance)) == len(acceptance),
             "duplicate acceptance ID")

    graph = {
        package["id"]: set(package["requires"])
        | set(package.get("conditional_requires", {}))
        for package in packages
    }
    state = {}

    def visit(node, stack):
        if state.get(node) == 1:
            raise ValueError("dependency cycle: " + " -> ".join(stack + [node]))
        if state.get(node) == 2:
            return
        state[node] = 1
        for dependency in sorted(graph[node]):
            visit(dependency, stack + [node])
        state[node] = 2

    for node in sorted(graph):
        visit(node, [])


def _resolve_evidence(evidence_root, reference, row, package_dir=None):
    _require(isinstance(reference, str) and reference,
             "empty evidence reference")
    path_text, separator, row_id = reference.partition("#")
    _require(path_text, f"evidence {reference!r} has no path")
    candidates = [Path(evidence_root) / path_text]
    if package_dir is not None:
        candidates.append(Path(package_dir) / path_text)
    target = next((path for path in candidates if path.is_file()), None)
    _require(target is not None, f"missing evidence file {path_text}")
    if not separator:
        return None, None
    _require(row_id, f"evidence {reference!r} has an empty row ID")
    payload = _load_json(target)
    rows = payload.get("rows", [])
    matches = [entry for entry in rows if entry.get("id") == row_id]
    _require(len(matches) == 1,
             f"evidence {reference!r} must resolve to exactly one row")
    evidence = matches[0]
    _require(evidence.get("status") == row.get("status"),
             f"evidence status {evidence.get('status')!r} does not match "
             f"gate status {row.get('status')!r} for {reference!r}")
    _require(evidence.get("target") == row.get("target"),
             f"evidence target {evidence.get('target')!r} does not match "
             f"gate target {row.get('target')!r} for {reference!r}")
    return payload, evidence


def evaluate_candidate(catalog, candidate, *, profile, milestone=None,
                       evidence_root=REPO_ROOT):
    validate_catalog(catalog)
    profiles = catalog["release_profiles"]
    _require(profile in profiles, f"unknown release profile {profile!r}")
    _require(candidate.get("profile") == profile,
             f"candidate profile {candidate.get('profile')!r} does not match "
             f"{profile!r}")
    target = candidate.get("target")
    _require(isinstance(target, str) and target, "candidate target is missing")

    packages = [
        package for package in catalog["work_packages"]
        if profile in _profiles(package, catalog)
        and (milestone is None
             or package["id"].startswith(milestone + "."))
    ]
    required = {
        (package["id"], acceptance)
        for package in packages
        for acceptance in package["acceptance"]
    }

    seen = {}
    for row in candidate.get("rows", []):
        key = (row.get("package"), row.get("acceptance"))
        _require(key[0] and key[1], f"candidate row lacks a key: {row!r}")
        _require(key not in seen, f"duplicate candidate row {key}")
        seen[key] = row

    missing = sorted(required - set(seen))
    if missing:
        package_id, acceptance_id = missing[0]
        raise ValueError(
            f"missing required receipt: {package_id} {acceptance_id}")

    for key in sorted(required):
        row = seen[key]
        status = row.get("status")
        _require(status in STATUSES, f"{key[0]} {key[1]} has bad status {status!r}")
        if status != "PASS":
            raise ValueError(
                f"{key[0]} {key[1]} is {status}, not PASS: "
                f"{row.get('reason', '')}")
        _require(row.get("target") == target,
                 f"{key[0]} {key[1]} ran on {row.get('target')!r}, "
                 f"expected {target}")
        _resolve_evidence(evidence_root, row.get("evidence"), row)

    paging = candidate.get("paging", {})
    if paging.get("selected_route") == "C":
        _require(paging.get("hardware_paging_enabled") is False,
                 "route C cannot enable hardware paging")
        m005 = seen.get(("M0.05", "T-M0-05"))
        if m005 is not None:
            _, evidence = _resolve_evidence(
                evidence_root, m005.get("evidence"), m005)
            _require(evidence.get("decision") == "C",
                     "route C decision is not documented in M0.05 evidence")

    return {
        "decision": "PASS",
        "profile": profile,
        "target": target,
        "packages": len(packages),
        "acceptance_ids": len(required),
    }


def _package_checks(package, repo_root):
    if package == "M0.01":
        environment = _load_json(repo_root / "artifacts/M0/M0.01/environment.json")
        _require(environment.get("package_status") == "verified",
                 "M0.01 package is not verified")
        for target in ("macos-arm64", "linux-arm64"):
            _require(environment["targets"][target]["status"] == "PASS",
                     f"M0.01 {target} is not PASS")
    elif package == "M0.02":
        matrix = _load_json(repo_root / "artifacts/M0/mlx_api_matrix.json")
        statuses = [row.get("status") for row in matrix.get("rows", [])]
        _require(statuses.count("PASS") >= 95,
                 "M0.02 has fewer than 95 passing rows")
        _require(statuses.count("FAIL") == 0, "M0.02 has a failing row")
    elif package == "M0.03":
        results = _load_json(
            repo_root / "artifacts/M0/M0.03/real_model_results.json")
        _require(results.get("status") == "PASS",
                 "M0.03 real-model status is not PASS")
        digests = _load_json(
            repo_root / "artifacts/M0/M0.03/fixture_digests.json")
        for key in ("fixture_sha256", "tokenizer_sha256", "weight_sha256"):
            _require(digests["digests"].get(key),
                     f"M0.03 digest {key} is missing")
    elif package == "M0.04":
        total = 0
        for name in ("interactive", "mixed", "prefix", "pressure"):
            lock = _load_json(repo_root / f"configs/bench/locks/{name}.json")
            cohorts = lock.get("cohorts", {})
            _require(cohorts, f"M0.04 {name} lock has no cohorts")
            for cohort in cohorts.values():
                _require(cohort.get("workload_sha256"),
                         f"M0.04 {name} cohort lacks a workload digest")
                _require(cohort.get("slo", {}).get("slo_sha256"),
                         f"M0.04 {name} cohort lacks an SLO digest")
                total += 1
        _require(total == 12, f"M0.04 has {total} cohorts, expected 12")
    elif package == "M0.05":
        from tools.gates import m0_05

        m0_05.validate_closeout(repo_root / "artifacts/M0/M0.05")
    elif package == "M0.06":
        gate = _load_json(repo_root / "artifacts/M0/M0.06/gate.json")
        _require(gate.get("decision") == "PASS",
                 "M0.06 decision is not PASS")
    else:
        raise ValueError(f"no M0 package check for {package}")


def build_rollup(catalog, repo_root, revision, *, write=True, out=None):
    validate_catalog(catalog)
    repo_root = Path(repo_root)
    rows = []
    package_gates = []
    for package in M0_PACKAGES:
        gate_path = repo_root / "artifacts/M0" / package / "gate.json"
        gate = _load_json(gate_path)
        _require(gate.get("work_package") == package,
                 f"{gate_path} names {gate.get('work_package')!r}")
        _require(gate.get("decision") == "PASS",
                 f"{package} decision is {gate.get('decision')!r}")
        _package_checks(package, repo_root)
        selected_route = gate.get("selected_route")
        for row in gate.get("rows", []):
            _require(row.get("status") in STATUSES,
                     f"{package} {row.get('id')} has bad status")
            required = row.get("required", True)
            if package == "M0.05" and row.get("route") != selected_route:
                required = False
            if required and row.get("status") != "PASS":
                raise ValueError(
                    f"{package} {row.get('id')} is {row.get('status')}")
            _resolve_evidence(
                repo_root, row.get("evidence"), row,
                package_dir=gate_path.parent)
            suffix = row.get("id")
            if package == "M0.05":
                suffix = f"{row.get('route')}.{suffix}"
            rows.append({
                "id": f"{package}.{suffix}",
                "work_package": package,
                "target": row.get("target"),
                "status": row.get("status"),
                "required": required,
                "evidence": row.get("evidence"),
                "source_gate": str(gate_path.relative_to(repo_root)),
            })
        package_gates.append({
            "work_package": package,
            "path": str(gate_path.relative_to(repo_root)),
            "sha256": _sha256(gate_path),
            "decision": gate.get("decision"),
        })

    row_ids = [row["id"] for row in rows]
    _require(len(set(row_ids)) == len(row_ids), "duplicate rollup row")

    payload = {
        "schema": 1,
        "milestone": "M0",
        "decision": "PASS",
        "target": "apple-m5",
        "revision": revision,
        "generated": "2026-12-05",
        "catalog": {
            "path": "configs/gates/v0.1.json",
            "sha256": _sha256(repo_root / "configs/gates/v0.1.json"),
        },
        "package_gates": package_gates,
        "profiles": {
            "dense-stable": {
                "status": "PASS",
                "reason": "M0 build, fixtures, benchmark, contracts and the "
                          "paging decision passed on the declared target.",
            },
            "paged-stable": {
                "status": "NOT_RUN",
                "reason": "M4 physical qualification has not been attempted.",
            },
            "paged-experimental": {
                "status": "NOT_RUN",
                "reason": "Route B is eligible for M4; no paged gate is "
                          "claimed at M0.",
            },
            "spec-experimental": {
                "status": "NOT_RUN",
                "reason": "The M6.05 speculation gate has not been attempted.",
            },
            "vendor-ready": {
                "status": "NOT_RUN",
                "reason": "The public v1 ABI is not frozen until M6.",
            },
        },
        "handoffs": [
            {"from": "M0.01", "to": ["M1"], "decision": "PASS"},
            {"from": "M0.02", "to": ["M1", "M2"], "decision": "PASS"},
            {"from": "M0.03", "to": ["M1"], "decision": "PASS"},
            {"from": "M0.04", "to": ["M3", "M5", "M7"], "decision": "PASS"},
            {"from": "M0.05", "to": ["M4"], "decision": "PASS"},
            {"from": "M0.06", "to": ["M2", "M6"], "decision": "PASS"},
        ],
        "rows": rows,
    }
    if write:
        destination = Path(out) if out is not None else (
            repo_root / "artifacts/M0/gate.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the M0.06 gate catalog")
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog_parser = subparsers.add_parser("catalog")
    catalog_parser.add_argument(
        "--catalog", type=Path,
        default=REPO_ROOT / "configs/gates/v0.1.json")

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument(
        "--catalog", type=Path,
        default=REPO_ROOT / "configs/gates/v0.1.json")
    evaluate_parser.add_argument("--candidate", type=Path, required=True)
    evaluate_parser.add_argument("--profile", required=True)
    evaluate_parser.add_argument("--milestone")

    rollup_parser = subparsers.add_parser("rollup")
    rollup_parser.add_argument(
        "--catalog", type=Path,
        default=REPO_ROOT / "configs/gates/v0.1.json")
    rollup_parser.add_argument("--revision", required=True)
    rollup_parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "artifacts/M0/gate.json")

    arguments = parser.parse_args(argv)
    try:
        catalog = load_catalog(arguments.catalog)
        if arguments.command == "catalog":
            validate_catalog(catalog)
            print("catalog: PASS")
        elif arguments.command == "evaluate":
            candidate = _load_json(arguments.candidate)
            result = evaluate_candidate(
                catalog, candidate, profile=arguments.profile,
                milestone=arguments.milestone)
            print(json.dumps(result, indent=2))
        else:
            payload = build_rollup(
                catalog, REPO_ROOT, arguments.revision, out=arguments.out)
            print(f"rollup: PASS ({len(payload['rows'])} rows) -> "
                  f"{arguments.out}")
    except ValueError as error:
        print(f"validate: FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Create the route C fixture**

Create `fixtures/gates/route-c-dense/candidate.json`:

```json
{
  "schema": 1,
  "name": "route-c-dense",
  "profile": "dense-stable",
  "target": "apple-m5",
  "paging": {
    "selected_route": "C",
    "hardware_paging_enabled": false,
    "reason": "No documented persistent-storage path with retained ownership was established; dense remains the delivery cache."
  },
  "rows": [
    {"package": "M0.01", "acceptance": "T-M0-01", "target": "apple-m5", "status": "PASS", "evidence": "fixtures/gates/route-c-dense/evidence/M0.01.json#T-M0-01"},
    {"package": "M0.02", "acceptance": "T-M0-02", "target": "apple-m5", "status": "PASS", "evidence": "fixtures/gates/route-c-dense/evidence/M0.02.json#T-M0-02"},
    {"package": "M0.03", "acceptance": "T-M0-03", "target": "apple-m5", "status": "PASS", "evidence": "fixtures/gates/route-c-dense/evidence/M0.03.json#T-M0-03"},
    {"package": "M0.04", "acceptance": "T-M0-04", "target": "apple-m5", "status": "PASS", "evidence": "fixtures/gates/route-c-dense/evidence/M0.04.json#T-M0-04"},
    {"package": "M0.05", "acceptance": "T-M0-05", "target": "apple-m5", "status": "PASS", "evidence": "fixtures/gates/route-c-dense/evidence/M0.05.json#T-M0-05"},
    {"package": "M0.06", "acceptance": "T-M0-06", "target": "apple-m5", "status": "PASS", "evidence": "fixtures/gates/route-c-dense/evidence/M0.06.json#T-M0-06"}
  ]
}
```

Create the six evidence files. Each is one row; `M0.05` carries the documented decision:

`fixtures/gates/route-c-dense/evidence/M0.01.json`:

```json
{"rows": [{"id": "T-M0-01", "status": "PASS", "target": "apple-m5"}]}
```

`M0.02.json`, `M0.03.json`, `M0.04.json`, `M0.06.json` use the same shape with their own acceptance IDs.

`fixtures/gates/route-c-dense/evidence/M0.05.json`:

```json
{"rows": [{"id": "T-M0-05", "status": "PASS", "target": "apple-m5", "decision": "C", "reason": "Route C recorded; dense is the delivery path."}]}
```

Create the negative fixture used by `test_route_c_requires_documented_decision`:

`fixtures/gates/route-c-dense/evidence/M0.05-unspecified.json`:

```json
{"rows": [{"id": "T-M0-05", "status": "PASS", "target": "apple-m5", "reason": "Decision omitted."}]}
```

- [ ] **Step 6: Run the validator contract**

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]contract$'
```

Expected: all tests pass; `RollupContract.test_checked_in_m0_gate_matches_rollup`
is skipped because `artifacts/M0/gate.json` does not exist yet. Task 11
regenerates the gate and removes the skip.

- [ ] **Step 7: Commit the validator and fixture**

```sh
git add tools/gates/validate.py tests/conformance/gate_contract.py \
  fixtures/gates/route-c-dense CMakeLists.txt
git commit -m "feat: [M0.06] validate catalogs and route C evidence" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 6: Write ADR 0004 (execution ownership)

**Files:**
- Create: `docs/adr/0004-execution-ownership.md`

**Interfaces:**
- Consumes: RFC §14.1/14.2/14.7, M0.02 completion evidence, M0.05 route B evidence, Task 1 handle/descriptor encoding, Task 3 mock event protocol.
- Produces: the normative internal ownership contract M2 implements and M6 freezes.

- [ ] **Step 1: Write the ADR**

Create `docs/adr/0004-execution-ownership.md` with this content:

```markdown
# ADR 0004: Execution ownership and cursor semantics

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.06
- **Owners:** Runtime (A), Backend (B), Validation (C)
- **Consumes:** ADR 0001 (platform), ADR 0002 (MLX completion), ADR 0003
  (physical KV route)
- **Supersedes:** none

## Context

RFC 0.2 §14.1, §14.2 and §14.7 define cursor, transaction, lease and error
semantics. M0.01-M0.05 produced the installed build, the operator/completion
matrix, the model locks, the benchmark locks and the route B paging decision.
M0.06 must turn those measured contracts into one internal ownership contract
that M2 can implement without inventing a second state machine.

## Decision

### 1. Cursor and frontier

`Cursor{prompt_len, history_len, committed_kv, emitted}` is the only mutable
per-request progress record. Invariants:

- `0 <= committed_kv <= history_len`.
- `history_len` includes a sampled token whose KV may still need processing.
- `emitted` never decreases and never repeats an output event.
- Preemption preserves `history_len` and `emitted`; it may reset
  `committed_kv` only with an explicit replay state.

Worked example: prompt of five tokens, chunks 2/2/1.

| Step | Query tokens | Cursor after step | Output |
|---|---|---|---|
| prefill chunk 1 | positions 0-1 | `C=2, H=5, emitted=0` | none |
| prefill chunk 2 | positions 2-3 | `C=4, H=5, emitted=0` | none |
| prefill chunk 3 | position 4 | `C=5, H=5, emitted=0` | none |
| sample first token | none | `C=5, H=6, emitted=1` | token at position 5 |
| decode next | position 5 | `C=6, H=7, emitted=2` | token at position 6 |

Replay resumes from `committed_kv`, never from `history_len`. The replay
frontier samples only when the next new output is due. A terminal request
(max length or EOS) schedules no further work. Empty prompts follow the model
recipe's explicit reject-or-BOS policy.

### 2. Handle ownership

`ellm_handle` is a 64-bit tagged value:
`[kind:4][owner:8][generation:20][index:32]`. Zero is invalid.

- `kind` is one of device, model, arena, sequence, reservation, plan, event or
  result.
- `owner` scopes the handle to one device/model/arena.
- `generation` rejects a stale handle after slot or page reuse.
- Handles are never dereferenced in portable code; they name backend-owned
  objects through typed read/release operations.

A wrong-kind or wrong-owner handle is `ELLM_STATUS_INVALID_ARGUMENT`, not a
retryable failure. A stale generation is also `INVALID_ARGUMENT`. A driver
failure after acceptance is a completion error and keeps its state leased.

### 3. Transaction and lease lifetime

The transaction is `Reserve -> Prepare -> Submit -> Completion -> Commit/Abort`.

| Phase | Lease state | Portable mutation |
|---|---|---|
| Reserve | logical pages/slots and bytes charged | none published |
| Prepare | plan owns immutable metadata and scratch | expected cursor/epoch recorded |
| Submit | accept increments leases before transfer | no published mutation |
| Completion | leases held until a real fence | match key/epoch, process once |
| Commit | verified cursor advance | publish pages and emit once |
| Abort | release only physically freed charges | suppress emission |

Rules:

1. Submit acceptance is not computation success. `async_eval` return is not a
   fence; MLX materialization plus `synchronize()` is the conservative fence.
2. A rejected submit returns with no outstanding work or an explicit
   quarantined event. It never silently keeps a lease.
3. A missing or unproven fence quarantines state and stops admission of that
   state class; it does not free pages.
4. Cancellation changes the logical lifecycle immediately but physical release
   waits for the fence.
5. Device loss keeps every affected lease charged until context destruction is
   verified safe. Shutdown reports timeout rather than freeing live resources.
6. A completion is resolved exactly once. A duplicate stale completion is
   ignored only when its matching lease was already resolved; otherwise it is
   an internal invariant failure.
7. Plan metadata is owned by the plan, not a span into mutable request
   vectors, and survives until completion or abort.

The mock event script is the deterministic reference: pending is reported
first, then one terminal `ok` or `error`; later polls repeat the terminal
result. `MockEventStream` in `include/edgellm/backend/mock_events.hpp` is the
M0.06 implementation of that protocol. M2.05 may extend the script but must
preserve pending-not-success and terminal-once behavior.

### 4. Descriptor rules

Every versioned descriptor begins with `ellm_header{abi_version,
struct_size}`. `ellm_check_header` rejects a different major version, a
structure smaller than the caller's expected size, or a null pointer. All
outputs are caller-allocated; a backend may copy a descriptor or retain a
lease, but may not read caller pointers after release.

The M0.06 descriptors are `ellm_estimate_desc`, `ellm_prepare_desc`,
`ellm_submit_desc`, `ellm_poll_desc`, `ellm_result_item/ellm_result_desc` and
`ellm_release_desc`. They contain no backend tensor pointers. `ellm_result_item`
carries the per-item `{request, epoch, processed_count, state_disposition}` and
a tagged selection handle. Poll status is distinct from completion status and
from the operation error.

### 5. M2 and M6 ownership

| Item | M0.06 locks | M2 may change | M6 freezes |
|---|---|---|---|
| Status values | numeric values and sign convention | add internal-only values before freeze | complete public enum |
| Handle encoding | bit layout, zero invalid | add kinds if needed | public handle semantics |
| Descriptors | header-first layout, typed fields | add fields before freeze; may rename internal helpers | offsets and function table |
| Transaction | phase names and lease rules | implement, add telemetry | public state transitions |
| Mock events | pending -> terminal protocol | extend scripts | SDK conformance behavior |
| Function table | not defined here | complete table | exported v1 table |

The ABI remains draft at major 1, minor 1. M2 must not ship a public header
claim; M6 publishes the authoritative frozen header.

### 6. Trust boundary

The portable core owns cursors, leases, admission and metadata. The backend
owns device state, streams, fences and physical pages. MLX and Metal types stay
private to the Apple backend; the route B bridge stays behind the backend
target. The core never receives a vendor tensor pointer and never infers a
completion from enqueue.

## Consequences

- M2.01-M2.06 implement this contract and may add internal fields.
- M4.01/M4.03 reuse the handle generation and lease rules for pages.
- M6.01 freezes the public names, values and offsets; changes after M6 require
  a new ABI version.
- A missing fence is a safety event, not a performance event; the quarantine
  path must be tested with the mock backend before any hardware path relies on
  it.

## Evidence

- `artifacts/M0/M0.02/timing.json`, `memory.json`, `trace-reference.json`
- `artifacts/M0/M0.05/gate.json`, `ordering.jsonl`, `sentinels.json`
- `include/edgellm/backend/abi.h`, `include/edgellm/types.hpp`,
  `include/edgellm/backend/mock_events.hpp`
- `tests/conformance/abi_contract_c11.c`, `tests/conformance/abi_contract_cpp.cpp`,
  `tests/conformance/mock_events.cpp`
```

- [ ] **Step 2: Commit**

```sh
git add docs/adr/0004-execution-ownership.md
git commit -m "docs: [M0.06] record execution ownership" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 7: Write ADR 0005 (memory and capabilities)

**Files:**
- Create: `docs/adr/0005-memory-and-capabilities.md`

**Interfaces:**
- Consumes: RFC §14.3/14.4/14.5, M0.02 memory evidence, M0.05 capability matrix and ADR 0003, `ellm_model_caps` and `ELLM_FEATURE_*`.
- Produces: the ledger and negotiation contract M2.04/M4/M6 implement.

- [ ] **Step 1: Write the ADR**

Create `docs/adr/0005-memory-and-capabilities.md` with this content:

````markdown
# ADR 0005: Memory ledger and capability negotiation

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.06
- **Owners:** Runtime (A), Backend (B), Validation (C)
- **Consumes:** ADR 0002 (MLX memory/completion), ADR 0003 (route B)
- **Supersedes:** none

## Context

Apple unified memory is one physical resource. MLX allocator counters,
Metal allocations and OS `phys_footprint` overlap; summing them double-counts.
RFC §14.3 defines a budget over tracked allocations, not an exact process
footprint. RFC §14.4 defines device/SDK capabilities intersected with a
model-specific execution profile. M0.02 measured allocation/cache/footprint
behavior; M0.05 produced the candidate capability matrix.

## Decision

### 1. Ledger fields

`MemoryEstimate{extra_resident_bytes, extra_peak_temp_bytes,
required_free_slots, confidence_margin}` describes the incremental cost of one
admission. The ledger separately tracks:

- `charged_resident_bytes`: persistent allocations already charged.
- `reserved_incremental_peak_bytes`: simultaneous staging, old+new growth and
  scratch reserved but not yet committed.
- `slot_occupancy`: logical page/slot use from a preallocated pool. A slot is
  occupancy, not another page's worth of resident bytes.
- `retiring_bytes`: state awaiting safe reclaim; still charged.

A shared arena, mmap view or aliased tensor counts once. A page from a
preallocated pool consumes occupancy, not a second full page allocation.
Dense growth reserves the simultaneous old and new allocation. A compiled
graph cache has independent byte and count caps.

### 2. Admission predicate

Check with overflow-safe arithmetic:

```text
charged_resident
+ reserved_incremental_peak
+ new.extra_resident_bytes
+ new.extra_peak_temp_bytes
+ new.confidence_margin
<= configured_application_limit
```

and, independently:

```text
slot_occupancy + new.required_free_slots <= configured_slot_limit
```

A backend may return a larger estimate before allocation. The runtime rejects
or reduces the chunk; it never knowingly exceeds the reservation. On commit,
unused transient reservation is released and actual resident is updated. On
abort, only physically freed charges are released. Retiring state stays charged
until reclaim is proven.

### 3. Observation sources

Report MLX allocator counters, Metal/native allocations and OS `phys_footprint`
as separate observations with their own provenance. Never sum them as if they
were disjoint. Pressure handling order: disable optional overlap/speculation,
stop admission, evict inactive prefix, preempt a safe low-priority session and
replay if justified, else reject. Use hysteresis. Do not claim swap/offload
capacity on UMA and do not silently truncate attention.

### 4. Capability negotiation

Negotiation has two levels:

1. **Device/SDK**: what the pinned runtime and hardware support.
2. **Model profile**: what the loaded model, shape, layout and dtype permit.

A feature is advertised only when both levels allow it. `ellm_model_caps`
carries `state_mode`, `layout_id`, `dtype`, `max_batch`, `max_context`,
`max_query`, `page_span`, `feature_flags` and `device_memory_limit`. The
M0.06 feature bits are:

| Bit | Feature | Default |
|---|---|---|
| `ELLM_FEATURE_DENSE` | contiguous dense KV | required |
| `ELLM_FEATURE_PAGED` | physical paged KV | off |
| `ELLM_FEATURE_OPAQUE` | backend-owned opaque state | off |
| `ELLM_FEATURE_RAGGED_BATCH` | true ragged/mixed batch | off |
| `ELLM_FEATURE_SNAPSHOT` | snapshot/restore | off |
| `ELLM_FEATURE_DEVICE_SAMPLING` | on-device sampling | off |
| `ELLM_FEATURE_PREFIX_SHARING` | snapshot-based prefix reuse | off |

Dense, paged and opaque state are distinct tagged alternatives. They cannot be
swapped mid-session without a validated migration or replay. A required feature
that is absent fails closed with `ELLM_STATUS_UNSUPPORTED_CAPABILITY`; no silent
fallback from fused-quantized to dequantized, full attention to sliding window,
or paged to dense.

### 5. M0 inputs

M0.02 measured enqueue, `synchronize()` and readback separately, and recorded
MLX active/cache/clear stages against `phys_footprint`. M0.05 selected route B
and recorded:

```json
{
  "paging_route": "B",
  "selected_cache": "dense",
  "hardware_paging_enabled": false,
  "m4_physical_eligible": true,
  "mock_paging_allowed": true
}
```

M0.06 consumes that matrix unchanged. Dense remains the delivery cache;
physical paging is default-off and M4 must qualify it separately. A route C
decision removes the physical rows and leaves logical paging available on mock.

### 6. Trust boundary

The ledger and capability decision live in the portable core. Device probes,
allocator counters and native Metal measurements live in the backend. The
backend reports facts and estimates; it does not decide admission. The core
does not read vendor pointers or count device bytes itself.

## Consequences

- M2.04 implements the ledger and reservation reconciliation.
- M2.02 implements negotiation and fail-closed capability checks.
- M4.06 must replay the matrix with measured paged rows; it may not infer a
  capability from route B eligibility.
- Pressure tests use internal caps and mock backends; OS-wide OOM and swap are
  never success criteria.

## Evidence

- `artifacts/M0/M0.02/memory.json`, `timing.json`
- `artifacts/M0/M0.05/capability-matrix.json`, `gate.json`
- `docs/adr/0003-physical-kv.md`
- `include/edgellm/backend/abi.h` (`ELLM_FEATURE_*`, `ellm_model_caps`)
````

- [ ] **Step 2: Commit**

```sh
git add docs/adr/0005-memory-and-capabilities.md
git commit -m "docs: [M0.06] record memory and capability negotiation" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 8: Write ADR 0006 (benchmark protocol)

**Files:**
- Create: `docs/adr/0006-benchmark.md`

**Interfaces:**
- Consumes: M0.03 model/tokenizer locks, M0.04 workload/SLO locks, execution-guide benchmark contract.
- Produces: the comparison policy M3.06/M5.06/M7.04 apply.

- [ ] **Step 1: Write the ADR**

Create `docs/adr/0006-benchmark.md` with this content:

```markdown
# ADR 0006: Benchmark and comparison protocol

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.06
- **Owners:** Validation (C), Runtime (A), Backend (B)
- **Consumes:** ADR 0001, M0.03 locks, M0.04 workload/SLO locks
- **Supersedes:** none

## Context

M0.03 locked the model, tokenizer and numerical fixtures. M0.04 froze four
workload recipes, a shared token pool and per-cohort SLOs from matched MLX-LM
runs. M3/M5/M7 will compare a changing runtime against those locks. Without a
fixed comparison key and metric definition, a faster-looking result can come
from a different checkpoint, tokenizer, cache state, sampling policy or EOS
handling.

## Decision

### 1. Comparison key

Every performance record carries the same key:

- checkpoint revision and weight digest;
- quantization mode, bits and group size;
- tokenizer revision/template and special IDs;
- input token IDs and requested output length;
- KV dtype and cache initial state (empty, warm prefix, restored snapshot);
- sampling policy (greedy or seeded);
- device, OS, SDK, power/thermal state;
- workload digest, repetition count and warm/cold label.

A row that differs on any key field is not a comparison. It is a separate
observation.

### 2. Metrics

- `TTFT` = first emitted token timestamp minus admission API arrival. Report
  queue and prefill separately when available.
- `ITL` = interval between consecutive emitted tokens of one request.
  Per-request P95 uses nearest rank.
- `TPOT` = `(last - first) / (output_count - 1)` for at least two tokens.
- `Goodput` = requests satisfying both the frozen TTFT and per-request
  ITL/TPOT SLO per elapsed wall second, including the final drain.
- Report arrivals, completions, rejections and cancellations separately. Never
  change the denominator silently.
- For device timing distinguish submit, device execution when observable, and
  completion observed. Do not subtract asynchronous host intervals as if they
  were GPU time.

### 3. Sample counts and state

- Batch 1: at least 10 independent warmed runs after warmup.
- Concurrency: at least five trace replays with enough requests for a
  meaningful percentile; aim for at least 1,000 requests for P99 TTFT.
- Report median plus spread and the sample count. Label cohorts with fewer than
  1,000 observations as descriptive.
- Report cold load and first compilation separately from warm service.
- Record thermal state and power mode; alternate A/B order when feasible.

### 4. Frozen locks and changes

M0.04 locks are the baseline:

- `configs/bench/locks/interactive.json` (4 cohorts),
- `configs/bench/locks/mixed.json` (2 cohorts),
- `configs/bench/locks/prefix.json` (4 cohorts),
- `configs/bench/locks/pressure.json` (2 cohorts),
- `configs/bench/locks/token-pool.json`.

Raw per-run journals and generated reports are not committed; the lock records
the workload digest, SLO digest, calibration receipts and sample count. A test
must be able to rebuild the workload from the checked-in recipe and token pool.

A baseline change requires an ADR and a rerun before tuning. After a baseline
change, every dependent comparison is invalid until repeated. A performance
claim with a missing rollback switch or a changed precision/cache/context
semantic is not a qualification.

### 5. Release use

- `dense-stable` compares batch-1 decode and concurrent goodput to the matched
  MLX-LM reference.
- `paged-stable` adds the M4 direct-paged comparison; `paged-experimental` may
  report parity without a throughput claim.
- `spec-experimental` reports greedy-only benefit; no stochastic equivalence
  claim.
- `vendor-ready` makes no performance claim beyond ABI conformance.

## Consequences

- M3.06 replays the frozen traces and reports goodput with all terminal
  dispositions.
- M5.06 uses matched A/B runs and a rollback switch.
- M7.04 runs with exclusive device access and reports cold/warm separately.
- A performance shortfall remains recorded even if a release owner approves a
  documented exception.

## Evidence

- `configs/bench/locks/interactive.json`, `mixed.json`, `prefix.json`,
  `pressure.json`, `token-pool.json`
- `artifacts/M0/M0.03/tolerance_table.json`
- `tests/perf/bench_contract.py`
- `tools/bench/run_reference.py`
```

- [ ] **Step 2: Commit**

```sh
git add docs/adr/0006-benchmark.md
git commit -m "docs: [M0.06] record the benchmark protocol" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 9: Add per-package M0 gates and generate the M0 rollup

**Files:**
- Create: `artifacts/M0/M0.01/gate.json`
- Create: `artifacts/M0/M0.02/gate.json`
- Create: `artifacts/M0/M0.03/gate.json`
- Create: `artifacts/M0/M0.04/gate.json`
- Create: `artifacts/M0/M0.06/gate.json`
- Create: `artifacts/M0/gate.json` (generated by the validator)

**Interfaces:**
- Consumes: `tools/gates/validate.py` `build_rollup`, existing M0.01–M0.05 evidence, Task 1–5 test binaries.
- Produces: a uniform per-package gate and `artifacts/M0/gate.json`.

- [ ] **Step 1: Write `artifacts/M0/M0.01/gate.json`**

```json
{
  "schema": 1,
  "work_package": "M0.01",
  "status": "complete",
  "decision": "PASS",
  "target": "apple-m5",
  "generated": "2026-12-05",
  "rows": [
    {"id": "build-macos", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.01/environment.json", "reason": ""},
    {"id": "build-linux-arm64", "target": "linux-arm64", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.01/linux-arm64-ci.md", "reason": "Virtualized ubuntu-24.04-arm runner, not physical hardware."},
    {"id": "installed-smoke", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.01/linkage/installed-mlx-smoke-empty-env-summary.txt", "reason": ""},
    {"id": "core-portable", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.01/linkage/installed-files-mlx-off.txt", "reason": ""}
  ]
}
```

- [ ] **Step 2: Write `artifacts/M0/M0.02/gate.json`**

```json
{
  "schema": 1,
  "work_package": "M0.02",
  "status": "complete",
  "decision": "PASS",
  "target": "apple-m5",
  "generated": "2026-12-05",
  "rows": [
    {"id": "operator-matrix", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/mlx_api_matrix.json", "reason": ""},
    {"id": "completion", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.02/timing.json", "reason": ""},
    {"id": "memory", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.02/memory.json", "reason": ""},
    {"id": "trace-attribution", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.02/trace-reference.json", "reason": ""},
    {"id": "xctrace", "target": "apple-m5", "status": "NOT_RUN", "required": false, "evidence": "artifacts/M0/M0.02/linkage/xctrace-not-run.txt", "reason": "Only Command Line Tools are installed; Metal capture is the attribution source."}
  ]
}
```

- [ ] **Step 3: Write `artifacts/M0/M0.03/gate.json`**

```json
{
  "schema": 1,
  "work_package": "M0.03",
  "status": "complete",
  "decision": "PASS",
  "target": "apple-m5",
  "generated": "2026-12-05",
  "rows": [
    {"id": "fixture-regeneration", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.03/regeneration.log", "reason": ""},
    {"id": "model-locks", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.03/real_model_results.json", "reason": ""},
    {"id": "oracle-slices", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "fixtures/tiny-gqa/oracle/slices.json", "reason": ""},
    {"id": "tolerances", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.03/tolerance_table.json", "reason": ""},
    {"id": "gpu-precision", "target": "apple-m5", "status": "FAIL", "required": false, "evidence": "artifacts/M0/M0.03/gpu_precision.md", "reason": "Recorded GPU precision finding; the CPU oracle is authoritative and the real-model receipt is PASS."}
  ]
}
```

- [ ] **Step 4: Write `artifacts/M0/M0.04/gate.json`**

```json
{
  "schema": 1,
  "work_package": "M0.04",
  "status": "complete",
  "decision": "PASS",
  "target": "apple-m5",
  "generated": "2026-12-05",
  "rows": [
    {"id": "interactive-lock", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "configs/bench/locks/interactive.json", "reason": ""},
    {"id": "mixed-lock", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "configs/bench/locks/mixed.json", "reason": ""},
    {"id": "prefix-lock", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "configs/bench/locks/prefix.json", "reason": ""},
    {"id": "pressure-lock", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "configs/bench/locks/pressure.json", "reason": ""},
    {"id": "slo-freeze", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "configs/bench/locks/token-pool.json", "reason": "12 cohorts: 10 batch-1 runs, 5 replays per concurrent cohort; raw journals are intentionally not committed."}
  ]
}
```

- [ ] **Step 5: Write `artifacts/M0/M0.06/gate.json`**

This file is updated in Task 10 after the Linux CI run; start with the local rows:

```json
{
  "schema": 1,
  "work_package": "M0.06",
  "status": "complete",
  "decision": "PASS",
  "target": "apple-m5",
  "revision": "REPLACE_WITH_GIT_REVISION",
  "generated": "2026-12-05",
  "rows": [
    {"id": "abi-c11", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.06/abi-c11.log", "reason": ""},
    {"id": "abi-cpp", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.06/abi-cpp.log", "reason": ""},
    {"id": "mock-events", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.06/mock-events.log", "reason": ""},
    {"id": "catalog", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.06/catalog.log", "reason": ""},
    {"id": "route-c-fixture", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.06/fixtures.log", "reason": ""},
    {"id": "gate-contract", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M0/M0.06/gate-contract.log", "reason": ""},
    {"id": "linux-arm64", "target": "linux-arm64", "status": "NOT_RUN", "required": true, "evidence": "artifacts/M0/M0.06/linux-arm64-ci.md", "reason": "Pending the Linux ARM64 GitHub Actions run."}
  ]
}
```

`REPLACE_WITH_GIT_REVISION` must be replaced with `git rev-parse HEAD` before committing. The Linux row stays `NOT_RUN` until Task 11 records the CI run; the rollup will refuse to pass while a required row is `NOT_RUN`.

- [ ] **Step 6: Generate the M0 rollup**

The rollup requires the Linux row to pass, so run it after Task 11's CI step. To verify the failure mode now, run:

```sh
python3 -I tools/gates/validate.py rollup \
  --catalog configs/gates/v0.1.json \
  --revision "$(git rev-parse HEAD)" \
  --out artifacts/M0/gate.json
```

Expected at this point: `validate: FAIL: missing evidence file
artifacts/M0/M0.06/abi-c11.log`, because Task 10 produces the test logs.
Preserve the output for `red-evidence.md`. After Task 10 the same command fails
with `M0.06 linux-arm64 is NOT_RUN`, which is the intended fail-closed row.

- [ ] **Step 7: Commit the package gates and the expected-fail report**

```sh
git add artifacts/M0/M0.01/gate.json artifacts/M0/M0.02/gate.json \
  artifacts/M0/M0.03/gate.json artifacts/M0/M0.04/gate.json \
  artifacts/M0/M0.06/gate.json
git commit -m "feat: [M0.06] add per-package M0 gate summaries" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 10: Produce the M0.06 evidence package

**Files:**
- Create: `artifacts/M0/M0.06/README.md`
- Create: `artifacts/M0/M0.06/environment.json`
- Create: `artifacts/M0/M0.06/validator-report.txt`
- Create: `artifacts/M0/M0.06/catalog-summary.json`
- Create: `artifacts/M0/M0.06/gate-inputs.json`
- Create: `artifacts/M0/M0.06/red-evidence.md`
- Create: `artifacts/M0/M0.06/abi-c11.log`
- Create: `artifacts/M0/M0.06/abi-cpp.log`
- Create: `artifacts/M0/M0.06/mock-events.log`
- Create: `artifacts/M0/M0.06/catalog.log`
- Create: `artifacts/M0/M0.06/fixtures.log`
- Create: `artifacts/M0/M0.06/gate-contract.log`

**Interfaces:**
- Consumes: Task 1–9 outputs.
- Produces: the evidence package the M0 gate points at.

- [ ] **Step 1: Capture the test logs**

```sh
mkdir -p artifacts/M0/M0.06
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_c11$' | tee artifacts/M0/M0.06/abi-c11.log
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_cpp$' | tee artifacts/M0/M0.06/abi-cpp.log
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]mock_events$' | tee artifacts/M0/M0.06/mock-events.log
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]catalog$' | tee artifacts/M0/M0.06/catalog.log
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]contract$' | tee artifacts/M0/M0.06/gate-contract.log
python3 -I tools/gates/validate.py evaluate \
  --catalog configs/gates/v0.1.json \
  --candidate fixtures/gates/route-c-dense/candidate.json \
  --profile dense-stable --milestone M0 \
  | tee artifacts/M0/M0.06/fixtures.log
python3 -I tools/gates/validate.py catalog \
  --catalog configs/gates/v0.1.json \
  | tee -a artifacts/M0/M0.06/catalog.log
```

Expected: all tests pass; `fixtures.log` prints `"decision": "PASS"` with
`acceptance_ids: 6`. The `RollupContract` case in `gate-contract.log` is
skipped until `artifacts/M0/gate.json` exists; Task 11 reruns and recaptures
that log.

- [ ] **Step 2: Capture the expected negative checks**

Run these and append the output to `validator-report.txt`:

```sh
{
  echo "== catalog =="
  python3 -I tools/gates/validate.py catalog --catalog configs/gates/v0.1.json
  echo "== route C dense evaluation =="
  python3 -I tools/gates/validate.py evaluate \
    --catalog configs/gates/v0.1.json \
    --candidate fixtures/gates/route-c-dense/candidate.json \
    --profile dense-stable --milestone M0
  echo "== paged evaluation (expected missing M4 rows) =="
  python3 -I tools/gates/validate.py evaluate \
    --catalog configs/gates/v0.1.json \
    --candidate fixtures/gates/route-c-dense/candidate.json \
    --profile paged-experimental --milestone M4 || true
  echo "== rollup (expected M0.06 linux-arm64 NOT_RUN) =="
  python3 -I tools/gates/validate.py rollup \
    --catalog configs/gates/v0.1.json \
    --revision "$(git rev-parse HEAD)" \
    --out artifacts/M0/gate.json || true
} | tee artifacts/M0/M0.06/validator-report.txt
```

Expected: catalog PASS; dense route C PASS; paged evaluation fails with
`missing required receipt: M4.01 T-M4-01`; the rollup fails with
`M0.06 linux-arm64 is NOT_RUN`. The last failure is intentional until the
Linux CI run is recorded in Task 11.

- [ ] **Step 3: Write the catalog summary**

```sh
python3 -I -c '
import json
from pathlib import Path
catalog = json.loads(Path("configs/gates/v0.1.json").read_text())
packages = catalog["work_packages"]
summary = {
    "schema": 1,
    "packages": len(packages),
    "by_milestone": {},
    "acceptance_ids": [p["acceptance"][0] for p in packages],
    "profile_counts": {},
}
for package in packages:
    milestone = package["id"].split(".")[0]
    summary["by_milestone"][milestone] = summary["by_milestone"].get(milestone, 0) + 1
    for profile in catalog["profile_sets"][package["profiles"]]:
        summary["profile_counts"][profile] = summary["profile_counts"].get(profile, 0) + 1
Path("artifacts/M0/M0.06/catalog-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n")
'
```

- [ ] **Step 4: Write `artifacts/M0/M0.06/red-evidence.md`**

```markdown
# M0.06 red evidence

The first failure for each new contract is preserved here. None of these
failures is a test-harness defect; each names a missing contract.

## C11 descriptor consumer

Command:

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_c11$'
```

Observed before implementation:

```text
tests/conformance/abi_contract_c11.c:28:10: error: unknown type name 'ellm_estimate_desc'
```

## C++ Result consumer

Observed before implementation:

```text
tests/conformance/abi_contract_cpp.cpp:22:10: fatal error: 'edgellm/types.hpp' file not found
```

## Mock event protocol

Observed before implementation:

```text
tests/conformance/mock_events.cpp:20:10: fatal error: 'edgellm/backend/mock_events.hpp' file not found
```

## Catalog

Observed before implementation:

```text
T-M0-06.catalog: FAIL: cannot read .../configs/gates/v0.1.json: No such file or directory
```

## Missing mandatory hardware receipt

Observed with the M0.02 row removed:

```text
validate: FAIL: missing required receipt: M0.02 T-M0-02
```

## Duplicate acceptance ID

Observed after mutating a second package to claim `T-M0-01`:

```text
validate: FAIL: duplicate acceptance ID
```

## Route C with hardware paging enabled

Observed after setting `paging.hardware_paging_enabled` to `true`:

```text
validate: FAIL: route C cannot enable hardware paging
```

## Linux row still NOT_RUN

Observed before the Linux ARM64 CI run:

```text
validate: FAIL: M0.06 linux-arm64 is NOT_RUN
```

This is the intended fail-closed behavior. The row becomes `PASS` only after
the GitHub Actions run is recorded.
```

- [ ] **Step 5: Write `artifacts/M0/M0.06/environment.json`**

Fill the revision and digests with actual commands:

```sh
revision=$(git rev-parse HEAD)
catalog_sha=$(shasum -a 256 configs/gates/v0.1.json | awk '{print $1}')
lock_sha=$(shasum -a 256 cmake/dependencies.lock.json | awk '{print $1}')
```

Then write:

```json
{
  "work_package": "M0.06",
  "revision": "<revision>",
  "target": {
    "id": "apple-m5",
    "device": "Apple M5",
    "cpu_cores": 10,
    "gpu_cores": 10,
    "ram_bytes": 34359738368,
    "os": "macOS 27.2.1 (26B131)",
    "darwin": "27.2.0",
    "sdk": "MacOSX 27.2 SDK",
    "deployment_target": "26.0",
    "compiler": "Apple clang 21.0.0 (clang-2100.4.1.1)",
    "cmake": "4.2.3",
    "ninja": "1.13.2",
    "xcode": "Command Line Tools only",
    "power_mode": "AC power"
  },
  "dependencies_lock": {
    "path": "cmake/dependencies.lock.json",
    "sha256": "<lock_sha>"
  },
  "catalog": {
    "path": "configs/gates/v0.1.json",
    "sha256": "<catalog_sha>"
  },
  "commands": [
    "cmake --preset macos-arm64-debug",
    "cmake --build --preset macos-arm64-debug",
    "ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-06'",
    "python3 -I tools/gates/validate.py catalog --catalog configs/gates/v0.1.json",
    "python3 -I tools/gates/validate.py evaluate --catalog configs/gates/v0.1.json --candidate fixtures/gates/route-c-dense/candidate.json --profile dense-stable --milestone M0",
    "python3 -I tools/gates/validate.py rollup --catalog configs/gates/v0.1.json --revision <revision> --out artifacts/M0/gate.json"
  ]
}
```

- [ ] **Step 6: Write `artifacts/M0/M0.06/gate-inputs.json`**

```sh
python3 -I -c '
import hashlib, json
from pathlib import Path
packages = ["M0.01", "M0.02", "M0.03", "M0.04", "M0.05", "M0.06"]
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
inputs = {
    "schema": 1,
    "catalog": {"path": "configs/gates/v0.1.json",
                "sha256": sha("configs/gates/v0.1.json")},
    "package_gates": [
        {"work_package": package,
         "path": f"artifacts/M0/{package}/gate.json",
         "sha256": sha(f"artifacts/M0/{package}/gate.json")}
        for package in packages
    ],
}
Path("artifacts/M0/M0.06/gate-inputs.json").write_text(
    json.dumps(inputs, indent=2) + "\n")
'
```

- [ ] **Step 7: Write `artifacts/M0/M0.06/README.md`**

```markdown
# M0.06 evidence: contract lock and M0 gate

**Package status:** verified on the nominated Apple M5; the Linux ARM64 row is
recorded in [linux-arm64-ci.md](linux-arm64-ci.md)
**Decision:** draft contracts locked; M0 gate PASS for `dense-stable`
**Implementation revision:** `<revision>`
**ADRs:** [0004](../../../docs/adr/0004-execution-ownership.md),
[0005](../../../docs/adr/0005-memory-and-capabilities.md),
[0006](../../../docs/adr/0006-benchmark.md)
**Catalog:** [configs/gates/v0.1.json](../../../configs/gates/v0.1.json)
**Gate:** [artifacts/M0/gate.json](../gate.json)
**Validator:** `python3 -I tools/gates/validate.py catalog --catalog configs/gates/v0.1.json`

## Target and locks

Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB unified memory, macOS 27.2.1
(26B131, Darwin 27.2.0), MacOSX 27.2 SDK, deployment target 26.0, Apple clang
21.0.0, CMake 4.2.3, Ninja 1.13.2, Command Line Tools only, AC power. MLX
0.30.5 at `adcbb91a9e238e0ede1b41bf032dbbfe15788728`. The dependency-lock,
catalog and package-gate digests are in [environment.json](environment.json)
and [gate-inputs.json](gate-inputs.json).

## Result

| Contract | Check | Status | Evidence |
| --- | --- | --- | --- |
| C11 descriptors | sizes, offsets, headers, handle encoding | `PASS` | [abi-c11.log](abi-c11.log) |
| C++ `Result<T>` | value, void, move-only, status mapping | `PASS` | [abi-cpp.log](abi-cpp.log) |
| Mock events | pending → OK / error, terminal repetition, reset | `PASS` | [mock-events.log](mock-events.log) |
| Catalog | 48 packages, unique acceptance, acyclic prerequisites | `PASS` | [catalog.log](catalog.log) |
| Route C fixture | dense M0 rows qualify; paged rows are absent | `PASS` | [fixtures.log](fixtures.log), [validator-report.txt](validator-report.txt) |
| Gate contract | duplicate IDs, missing receipts, wrong target, route C behavior | `PASS` | [gate-contract.log](gate-contract.log) |
| M0 rollup | six package gates → `artifacts/M0/gate.json` | `PASS` | [artifacts/M0/gate.json](../gate.json) |

The catalog maps all 48 work packages. `dense-stable` is `PASS`; `paged-stable`,
`paged-experimental`, `spec-experimental` and `vendor-ready` remain `NOT_RUN` at
M0. Route B makes M4.01–M4.02 eligible; it does not enable hardware paging.

## Handoff

- Build and installed smoke → M1.
- Operator/completion matrix and route B bridge → M1/M2.
- Model/tokenizer/fixture locks → M1.
- Benchmark workload and SLO locks → M3/M5/M7.
- Paging decision → M4.
- Draft ABI, `Result<T>`, ledger and capability rules → M2/M6.

## Reproduce

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-06'

python3 -I tools/gates/validate.py catalog \
  --catalog configs/gates/v0.1.json
python3 -I tools/gates/validate.py evaluate \
  --catalog configs/gates/v0.1.json \
  --candidate fixtures/gates/route-c-dense/candidate.json \
  --profile dense-stable --milestone M0
python3 -I tools/gates/validate.py rollup \
  --catalog configs/gates/v0.1.json \
  --revision "$(git rev-parse HEAD)" \
  --out artifacts/M0/gate.json
```

## Limits

- The Linux ARM64 run is a virtualized `ubuntu-24.04-arm` runner, not physical
  hardware. Its row records the run URL and conclusion.
- `xctrace` remains `NOT_RUN` (Command Line Tools only); Metal capture is the
  attribution source from M0.02/M0.05.
- M0.06 does not implement a scheduler, model execution, KV state or a frozen
  public ABI. It locks the draft names and layouts that M2 implements and M6
  freezes.
```

- [ ] **Step 8: Commit the evidence package**

```sh
git add artifacts/M0/M0.06
git commit -m "docs: [M0.06] publish the contract lock and gate evidence" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 11: Cross-platform verification, Linux evidence and PR

**Files:**
- Modify: `.github/workflows/linux-arm64-ci.yml`
- Create: `artifacts/M0/M0.06/linux-arm64-ci.md`
- Update: `artifacts/M0/M0.06/gate.json` (Linux row → PASS)
- Regenerate: `artifacts/M0/gate.json`
- Modify: `docs/implementation/detailed/M0-feasibility.md` checkboxes
- Modify: `docs/building.md` with the M0.06 loop

**Interfaces:**
- Consumes: all prior tasks.
- Produces: a green macOS/Linux slice and the final M0 gate.

- [ ] **Step 1: Add the Linux ARM64 CI step**

In `.github/workflows/linux-arm64-ci.yml`, after the M0.05 portable step, add:

```yaml
      - name: Verify portable M0.06 contracts
        shell: bash
        run: |
          set -euo pipefail
          ctest --preset linux-arm64-debug --no-tests=error --output-on-failure \
            -R '^T-M0-06' 2>&1 | tee artifacts/ci/m0.06-portable.log
```

- [ ] **Step 2: Run the full local suite**

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
```

Expected: all tests pass. A pre-existing M0.03 GPU precision finding is not a
new failure; M0.06 must not introduce a failure.

- [ ] **Step 3: Run the MLX-off portable build**

```sh
cmake --preset macos-arm64-debug -B build/m0-06-core \
  -DEDGELLM_MLX=OFF -DEDGELLM_BUNDLE_MLX=OFF
cmake --build build/m0-06-core
ctest --test-dir build/m0-06-core --no-tests=error --output-on-failure \
  -R '^T-M0-06'
```

Expected: C11, C++, mock-event, catalog and contract tests pass with MLX
disabled.

- [ ] **Step 4: Push the branch and run CI**

```sh
git push -u origin feat/m0-06-contract-lock-gate
gh run list --workflow "Linux ARM64 CI" --branch feat/m0-06-contract-lock-gate --limit 1
```

Wait for the run. On success, copy the run URL and conclusion into
`artifacts/M0/M0.06/linux-arm64-ci.md`:

```markdown
# Linux ARM64 M0.06 evidence

- Workflow: Linux ARM64 CI
- Run: <URL>
- Runner: `ubuntu-24.04-arm` (virtualized, not physical hardware)
- Presets: `linux-arm64-debug`, `linux-arm64-release`, `linux-arm64-asan`,
  `linux-arm64-tsan`
- M0.06 command: `ctest --preset linux-arm64-debug --no-tests=error
  --output-on-failure -R '^T-M0-06'`
- Result: PASS
```

If the run fails, stop and fix the failure. Do not mark the row PASS.

- [ ] **Step 5: Update the M0.06 gate and regenerate the rollup**

Set the Linux row to `PASS` and its reason to the run URL in
`artifacts/M0/M0.06/gate.json`. Then regenerate `gate-inputs.json` and the
rollup:

```sh
python3 -I -c '
import hashlib, json
from pathlib import Path
packages = ["M0.01", "M0.02", "M0.03", "M0.04", "M0.05", "M0.06"]
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
inputs = {
    "schema": 1,
    "catalog": {"path": "configs/gates/v0.1.json",
                "sha256": sha("configs/gates/v0.1.json")},
    "package_gates": [
        {"work_package": package,
         "path": f"artifacts/M0/{package}/gate.json",
         "sha256": sha(f"artifacts/M0/{package}/gate.json")}
        for package in packages
    ],
}
Path("artifacts/M0/M0.06/gate-inputs.json").write_text(
    json.dumps(inputs, indent=2) + "\n")
'
python3 -I tools/gates/validate.py rollup \
  --catalog configs/gates/v0.1.json \
  --revision "$(git rev-parse HEAD)" \
  --out artifacts/M0/gate.json
```

Expected: `rollup: PASS` and `artifacts/M0/gate.json` has `decision: PASS`,
all six package gates, and the profile summary.

- [ ] **Step 6: Re-run the gate contract and recapture its log**

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06' | tee artifacts/M0/M0.06/gate-contract.log
```

Expected: all pass, including
`RollupContract.test_checked_in_m0_gate_matches_rollup`. The recaptured log
replaces the earlier skipped run so the committed evidence shows the rollup
check actually executing.

- [ ] **Step 7: Update the M0.06 checkboxes and building docs**

In `docs/implementation/detailed/M0-feasibility.md`, mark all six M0.06
checkboxes `[x]` and append the actual result after each bullet, for example:

```markdown
- [x] Compile a typed C11 descriptor prefix and smoke-test a C++ `Result<void>` failure. ... — **PASS**. `T-M0-06.abi_c11` and `T-M0-06.abi_cpp`; see `artifacts/M0/M0.06/abi-c11.log` and `abi-cpp.log`.
```

Do not change the normative text; add the observed disposition only.

In `docs/building.md`, add a short section:

```markdown
## Gate catalog and M0 rollup

```sh
python3 -I tools/gates/validate.py catalog \
  --catalog configs/gates/v0.1.json
python3 -I tools/gates/validate.py evaluate \
  --catalog configs/gates/v0.1.json \
  --candidate fixtures/gates/route-c-dense/candidate.json \
  --profile dense-stable --milestone M0
python3 -I tools/gates/validate.py rollup \
  --catalog configs/gates/v0.1.json \
  --revision "$(git rev-parse HEAD)" \
  --out artifacts/M0/gate.json
```
```

- [ ] **Step 8: Commit and open the PR**

```sh
git add .github/workflows/linux-arm64-ci.yml artifacts/M0/M0.06 \
  artifacts/M0/gate.json docs/implementation/detailed/M0-feasibility.md \
  docs/building.md
git commit -m "feat: [M0.06] generate the M0 gate from package evidence" \
  -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
git push
gh pr create \
  --title "feat: [M0.06] lock draft contracts and validate the M0 gate (#10)" \
  --body "$(cat <<'EOF'
## Summary

- Extend the draft C ABI with typed handles, header validation and
  estimate/prepare/submit/poll/result/release descriptors.
- Add the C++20 `Result<T>` contract and the deterministic mock event protocol.
- Add the 48-work-package v0.1 catalog and an offline validator for candidate
  receipts and the M0 rollup.
- Publish ADRs 0004 (execution ownership), 0005 (memory and capabilities) and
  0006 (benchmark protocol).
- Generate `artifacts/M0/gate.json` from the six M0 package gates after the
  Linux ARM64 CI run.

## Test plan

- [x] `ctest --preset macos-arm64-debug -R '^T-M0-06'`
- [x] MLX-off portable build `-DEDGELLM_MLX=OFF`
- [x] Linux ARM64 GitHub Actions run
- [x] `python3 -I tools/gates/validate.py catalog`
- [x] `python3 -I tools/gates/validate.py evaluate` (dense route C fixture)
- [x] `python3 -I tools/gates/validate.py rollup`

Closes #10.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

- [ ] **Step 9: Final verification**

```sh
git status --short
git log --oneline -12
```

Expected: clean worktree; commits in task order; PR open with the required
title.

---

## Self-Review

- **Spec coverage:** T-M0-06 C11 and C++ consumers (Tasks 1–2); duplicate
  acceptance IDs and missing mandatory receipts (Tasks 4–5); route C dense
  fixture acceptance (Task 5); all 48 packages with prerequisites, owners,
  acceptance IDs, evidence paths and profiles (Task 4); M0 evaluation and
  `artifacts/M0/gate.json` (Task 9); fixed-width statuses, headers, handle
  owner/kind and tentative descriptors (Task 1); mock pending → success/error
  script (Task 3); cursor/frontier, lease lifetime and M2/M6 split (Task 6);
  ledger arithmetic and per-device/per-model negotiation (Task 7); benchmark
  policy (Task 8); both-OS consumers (Task 11).
- **Placeholder scan:** The only placeholders are command-filled values:
  `REPLACE_WITH_GIT_REVISION` in the M0.06 gate, and `<revision>`, `<lock_sha>`
  and `<catalog_sha>` in `environment.json`. Each has an exact `git rev-parse`
  or `shasum` command in the same step. No `TBD`, `TODO`, "similar to Task N"
  or unspecified error handling remains.
- **Type consistency:** `StatusCode`, `Error`, `Result<T>`, `Result<void>`,
  `Status`, `MockEventStep`, `MockEventPoll`, `MockEventStream`,
  `evaluate_candidate`, `build_rollup` and every descriptor name are used
  consistently across tasks, tests and the validator.
