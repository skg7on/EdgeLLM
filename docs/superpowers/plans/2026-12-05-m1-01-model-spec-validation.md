# M1.01 — Model Recipe and Tensor Inventory Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Validate the locked tiny-GQA, Qwen2.5 and Qwen3 recipes and their declared tensor inventories before any weight is allocated, and produce a canonical digest that matches the M0.03 lock.

**Architecture:** A bounded, duplicate-rejecting JSON reader feeds typed `ModelSpec` and `TensorIndex` values. A recipe registry resolves the explicit architecture, head geometry, RoPE/attention semantics, quantization layout and special IDs. Inventory validation derives the exact tensor set and packed shapes, checks tied-output identity, and computes M0-compatible config/inventory digests plus an M1 semantic identity digest. No MLX or Python header enters the portable core.

**Tech Stack:** C++20, CMake/CTest, vendored nlohmann/json 3.12.0 (MIT, private to core/test translation units), in-tree SHA-256 and canonical JSON, CMake presets and the existing `ctest` loop.

**Spec:** [`docs/implementation/detailed/M1-native-inference.md#m101`](../../implementation/detailed/M1-native-inference.md) · [GitHub issue #11](https://github.com/skg7on/EdgeLLM/issues/11) · [RFC 0.2 §14](../../design/draft/02-detailed-architecture.md) · [Execution guide](../../implementation/high-level/00-execution-guide.md)

---

## Global Constraints

- **Portable core only.** Every new `src/` translation unit must compile with `EDGELLM_MLX=OFF` and must not include MLX, Metal, or Python headers. nlohmann/json is the only new third-party dependency and stays `PRIVATE`; no vendored header may appear in an installed public header. It is pinned by `third_party/nlohmann_json/PROVENANCE.json`; the M0-bound `cmake/dependencies.lock.json` stays byte-identical.
- **C++20, no exceptions for expected failures.** Use the existing `Result<T>`/`Error` contract. Check arithmetic with `std::uint64_t` before constructing containers or doing any allocation-sized multiplication.
- **Fail closed.** Unknown architecture, unsupported position/attention semantics, unsupported quantization, unknown group layout, duplicate/missing/unexpected tensor and a broken tied-output identity are rejected with a typed `StatusCode` and a field or tensor name. No silent defaulting.
- **Digest identity.** `ModelSpec::config_digest` must equal the checked-in `digests.config_sha256`, and `WeightManifest::inventory_digest` must equal `digests.inventory_sha256`, for every locked manifest. Canonicalization follows `tools/convert/lock_model.py`: UTF-8, sorted object keys, compact separators, preserved array order, finite numbers, Python-compatible float text.
- **Limits before construction.** Reject input larger than `Limits::max_manifest_bytes`, deeper than `max_json_depth`, a string longer than `max_json_string_bytes`, more nodes than `max_json_nodes`, and any derived dimension beyond its configured limit before building large containers.
- **License headers.** Every new project file begins with the fixed Apache-2.0 header from `.claude/rules/license-headers.md`. The vendored `third_party/nlohmann_json/nlohmann/json.hpp` retains its upstream SPDX header and is exempt.
- **Format and warnings.** `clang-format` and `-Wall -Wextra -Wpedantic -Werror` apply to all new project files. `third_party/` is already ignored by `.clang-format-ignore`.
- **Test discipline.** Write the named failing test first, run it, implement the smallest change, rerun, then commit. A CTest filter that matches zero tests is an error. Test names use the `T-M1-01.*` prefix so `-R '^T-M1-01'` selects the whole package.
- **Worktree.** Execute in a worktree on a branch named `feat/m1-01-model-spec` created from `main`. Do not write in the main checkout.
- **Evidence.** Raw commands, revision, target, results and gate status go under `artifacts/M1/M1.01/`. Missing hardware is `NOT_RUN`, never `PASS`.

---

## File Structure

| File | Responsibility |
|---|---|
| `third_party/nlohmann_json/nlohmann/json.hpp` | Pinned JSON parser/serializer, upstream MIT header retained |
| `third_party/nlohmann_json/LICENSE.MIT` | Upstream license text |
| `third_party/nlohmann_json/PROVENANCE.json` | Pins nlohmann/json version, source, header hash and license |
| `cmake/Dependencies.cmake` | Configure-time verification of the vendored header hash |
| `tests/conformance/vendored_dependency_contract.py` | T-M1-01.dependency contract for the provenance and vendored files |
| `include/edgellm/types.hpp` | `TokenId`; `Error` owns its context string |
| `src/model/limits.hpp` | All parse/validation limits in one struct |
| `src/model/json.hpp`, `src/model/json.cpp` | Bounded SAX reader, duplicate-key rejection, UTF-8 validation |
| `src/model/sha256.hpp`, `src/model/sha256.cpp` | FIPS 180-4 SHA-256 |
| `src/model/canonical_json.hpp`, `src/model/canonical_json.cpp` | Python-compatible canonical JSON writer |
| `src/model/registry.hpp`, `src/model/registry.cpp` | Architecture enum and per-recipe semantic rules |
| `src/model/spec.hpp`, `src/model/spec.cpp` | `ModelSpec`, `parse_model_spec`, required-tensor derivation |
| `src/weights/manifest.hpp`, `src/weights/manifest.cpp` | `TensorIndex`, `WeightManifest`, `validate_inventory`, digests |
| `fixtures/model-spec/schema-gqa.json` | Schema-only GQA recipe with explicit head dimension |
| `tests/unit/test_support.hpp` | Shared check/read helpers for C++ unit tests |
| `tests/unit/error_context.cpp` | T-M1-01.types |
| `tests/unit/bounded_json.cpp` | T-M1-01.json |
| `tests/unit/canonical_digest.cpp` | T-M1-01.digest |
| `tests/unit/model_spec.cpp` | T-M1-01.model_spec |
| `artifacts/M1/M1.01/*` | Gate, environment, layouts, digests, rejection matrix, logs |

`cmake/dependencies.lock.json` is **not** modified. `artifacts/M0/M0.05/environment.json` records its SHA-256 and `T-M0-05.contract` revalidates that digest against the live tree, so adding an entry there would invalidate a passing M0 gate. Vendored headers carry their own provenance file; the MLX lock keeps its M0 identity.

The headers live under `src/` rather than `include/` because they are M1-internal contracts; `edgellm_core` exports `${CMAKE_CURRENT_SOURCE_DIR}/src` only through `$<BUILD_INTERFACE:...>`, so nothing under `src/` is installed.

---

## Task 1: Vendor and lock nlohmann/json 3.12.0

**Files:**
- Create: `third_party/nlohmann_json/nlohmann/json.hpp`
- Create: `third_party/nlohmann_json/LICENSE.MIT`
- Create: `third_party/nlohmann_json/PROVENANCE.json`
- Create: `tests/conformance/vendored_dependency_contract.py`
- Modify: `cmake/Dependencies.cmake`
- Modify: `CMakeLists.txt` (call the verifier; register the contract test)

The pin lives in the vendored directory, not `cmake/dependencies.lock.json`, because the M0.05 gate evidence binds that file's SHA-256. This keeps the M0 package evidence valid while still pinning the new header by version and hash.

**Interfaces:**
- Consumes: nothing.
- Produces: `#include <nlohmann/json.hpp>` available to `edgellm_core` and to specific unit-test targets; `edgellm_verify_vendored_json()` called at configure time.

- [ ] **Step 1: Write the failing dependency contract test.**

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

"""T-M1-01.dependency: the vendored JSON parser is pinned and unmodified."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_VERSION = "3.12.0"
EXPECTED_SOURCE = (
    "https://raw.githubusercontent.com/nlohmann/json/"
    "v3.12.0/single_include/nlohmann/json.hpp"
)
EXPECTED_PATH = "third_party/nlohmann_json/nlohmann/json.hpp"
EXPECTED_LICENSE = "third_party/nlohmann_json/LICENSE.MIT"
EXPECTED_PROVENANCE = "third_party/nlohmann_json/PROVENANCE.json"
M0_LOCK = "cmake/dependencies.lock.json"
M0_ENVIRONMENT = "artifacts/M0/M0.05/environment.json"


def fail(message):
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args()
    root = Path(args.repo_root)

    provenance_path = root / EXPECTED_PROVENANCE
    if not provenance_path.is_file():
        return fail(f"missing {EXPECTED_PROVENANCE}")
    entry = json.loads(provenance_path.read_text())
    if entry.get("version") != EXPECTED_VERSION:
        return fail(f"version {entry.get('version')!r} != {EXPECTED_VERSION!r}")
    if entry.get("source") != EXPECTED_SOURCE:
        return fail(f"source {entry.get('source')!r} != pinned URL")
    if entry.get("license") != "MIT":
        return fail(f"license {entry.get('license')!r} != 'MIT'")
    if entry.get("vendored_path") != EXPECTED_PATH:
        return fail(f"vendored_path {entry.get('vendored_path')!r} != {EXPECTED_PATH!r}")

    header = root / EXPECTED_PATH
    if not header.is_file():
        return fail(f"missing vendored header {EXPECTED_PATH}")
    actual = hashlib.sha256(header.read_bytes()).hexdigest()
    if actual != entry.get("single_header_sha256"):
        return fail(f"header sha256 {actual} != pin {entry.get('single_header_sha256')}")

    text = header.read_text(encoding="utf-8", errors="strict")
    if "version 3.12.0" not in text[:600]:
        return fail("vendored header does not declare version 3.12.0")
    if "SPDX-License-Identifier: MIT" not in text[:600]:
        return fail("vendored header does not carry the upstream MIT SPDX line")

    license_path = root / EXPECTED_LICENSE
    if not license_path.is_file():
        return fail(f"missing upstream license {EXPECTED_LICENSE}")
    if "Niels Lohmann" not in license_path.read_text(encoding="utf-8"):
        return fail("upstream license does not name Niels Lohmann")

    # M1.01 must not perturb the M0.05-bound dependency lock.
    m0 = json.loads((root / M0_ENVIRONMENT).read_text())
    recorded = m0.get("dependencies_lock", {}).get("sha256")
    current = hashlib.sha256((root / M0_LOCK).read_bytes()).hexdigest()
    if recorded != current:
        return fail(
            f"{M0_LOCK} sha256 {current} != M0.05-recorded {recorded}; "
            "do not modify the M0 dependency lock in M1.01"
        )

    print("PASS: vendored nlohmann/json 3.12.0 is pinned and unmodified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run it to verify it fails for the right reason.**

```sh
python3 -I tests/conformance/vendored_dependency_contract.py --repo-root .
```

Expected: `FAIL: missing third_party/nlohmann_json/PROVENANCE.json`.

- [ ] **Step 3: Obtain the pinned single header and license.**

Try the network first:

```sh
mkdir -p third_party/nlohmann_json/nlohmann
curl -fsSL -o third_party/nlohmann_json/nlohmann/json.hpp \
  https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp
```

If the network is unavailable, use the approved local cache. The cached copy at `/Users/skg7on/Workspace/Projects/ocudu/external/nlohmann/json.hpp` has been inspected: its first lines declare `version 3.12.0`, it carries `SPDX-License-Identifier: MIT`, it is 953,436 bytes, and its SHA-256 is `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63`.

```sh
cp /Users/skg7on/Workspace/Projects/ocudu/external/nlohmann/json.hpp \
  third_party/nlohmann_json/nlohmann/json.hpp
shasum -a 256 third_party/nlohmann_json/nlohmann/json.hpp
```

Expected either way: `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63`. If the measured hash differs, stop: do not adjust the lock to an unverified artifact. Record `NOT_RUN` for external provenance and resolve the source before continuing.

Write `third_party/nlohmann_json/LICENSE.MIT` verbatim:

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [ ] **Step 4: Write the vendored provenance file.**

Create `third_party/nlohmann_json/PROVENANCE.json`:

```json
{
  "name": "nlohmann_json",
  "version": "3.12.0",
  "tag": "v3.12.0",
  "source": "https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp",
  "source_sha256": "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63",
  "single_header_sha256": "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63",
  "license": "MIT",
  "vendored_path": "third_party/nlohmann_json/nlohmann/json.hpp",
  "license_path": "third_party/nlohmann_json/LICENSE.MIT",
  "runtime_python_dependency": false
}
```

`source_sha256` and `single_header_sha256` are the same because the pinned source is the single header itself. Keep both names so future release-archive pins can distinguish the two. Do **not** add this entry to `cmake/dependencies.lock.json`.

- [ ] **Step 5: Add the configure-time verifier.**

Append to `cmake/Dependencies.cmake`:

```cmake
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
```

Call it in `CMakeLists.txt` immediately after `include(Dependencies)`:

```cmake
include(Dependencies)
edgellm_verify_vendored_json()
```

- [ ] **Step 6: Register the contract test and run it.**

Inside the existing `if(Python3_Interpreter_FOUND)` block in `CMakeLists.txt`:

```cmake
add_test(NAME T-M1-01.dependency
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/conformance/vendored_dependency_contract.py"
    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(T-M1-01.dependency PROPERTIES
  LABELS "unit;conformance"
  TIMEOUT 60)
```

Run:

```sh
python3 -I tests/conformance/vendored_dependency_contract.py --repo-root .
cmake --preset macos-arm64-debug
```

Expected: `PASS: vendored nlohmann/json 3.12.0 is pinned and unmodified`, then `Verified vendored nlohmann/json 3.12.0`.

- [ ] **Step 7: Commit.**

```sh
git add third_party/nlohmann_json cmake/Dependencies.cmake CMakeLists.txt \
  tests/conformance/vendored_dependency_contract.py
git commit -m "build: [M1.01] vendor and lock nlohmann/json 3.12.0"
```

---

## Task 2: Own the error context and add fixed-width token IDs

**Files:**
- Modify: `include/edgellm/types.hpp`
- Create: `tests/unit/test_support.hpp`
- Create: `tests/unit/error_context.cpp`
- Modify: `CMakeLists.txt` (test target and registration)

**Interfaces:**
- Consumes: nothing.
- Produces: `using TokenId = std::int32_t;` and `Error(StatusCode, std::string)` with an owning `context()`; every later task uses `Error` to carry `config.<field>` or `tensor:<name>`.

- [ ] **Step 1: Write the shared test support header.**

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

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace edgellm::test {

inline int failures = 0;

inline void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

inline std::string source_path(std::string_view relative) {
  return std::string(EDGELLM_SOURCE_DIR) + "/" + std::string(relative);
}

inline std::string read_file(std::string_view relative) {
  std::ifstream input(source_path(relative), std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "FAIL: cannot open %s\n",
                 source_path(relative).c_str());
    ++failures;
    return {};
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

} // namespace edgellm::test

#define CHECK(expression)                                                      \
  ::edgellm::test::check((expression), #expression, __LINE__)
```

`inline int failures` requires C++17; the project uses C++20. Each test translation unit includes this header from one TU, so one counter.

- [ ] **Step 2: Write the failing type/error test.**

`tests/unit/error_context.cpp`:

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

// T-M1-01.types: TokenId is a fixed-width signed ID and Error owns the
// dynamically built field/tensor context it reports.

#include <cstdint>
#include <type_traits>
#include <utility>

#include "test_support.hpp"
#include <edgellm/types.hpp>

static_assert(std::is_same_v<edgellm::TokenId, std::int32_t>);
static_assert(sizeof(edgellm::TokenId) == 4);

namespace {

edgellm::Error make_dynamic_error() {
  std::string field = "config.";
  field += "num_attention_heads";
  return edgellm::Error(edgellm::StatusCode::invalid_argument, field);
}

void test_owned_context_survives_temporary() {
  const edgellm::Error error = make_dynamic_error();
  CHECK(error.code() == edgellm::StatusCode::invalid_argument);
  CHECK(error.context() == "config.num_attention_heads");
}

void test_copy_and_move_keep_context() {
  edgellm::Error original = make_dynamic_error();
  edgellm::Error copy = original;
  CHECK(copy.context() == "config.num_attention_heads");
  edgellm::Error moved = std::move(copy);
  CHECK(moved.context() == "config.num_attention_heads");
}

void test_literal_context_still_works() {
  const edgellm::Error error(
      edgellm::StatusCode::unsupported_capability, "sliding attention");
  CHECK(error.context() == "sliding attention");
  CHECK(!error.ok());
}

} // namespace

int main() {
  test_owned_context_survives_temporary();
  test_copy_and_move_keep_context();
  test_literal_context_still_works();
  return edgellm::test::failures == 0 ? 0 : 1;
}
```

- [ ] **Step 3: Run it to verify it fails.**

Register the target in `CMakeLists.txt` inside `if(EDGELLM_TESTS)`:

```cmake
add_executable(edgellm_m1_types tests/unit/error_context.cpp)
target_compile_features(edgellm_m1_types PRIVATE cxx_std_20)
set_target_properties(edgellm_m1_types PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_m1_types PRIVATE edgellm_core)
target_include_directories(edgellm_m1_types PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit")
target_compile_definitions(edgellm_m1_types PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_apply_warnings(edgellm_m1_types)
add_test(NAME T-M1-01.types COMMAND edgellm_m1_types)
set_tests_properties(T-M1-01.types PROPERTIES LABELS unit TIMEOUT 60)
```

Run:

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug --target edgellm_m1_types
```

Expected: compile failure at `Error(StatusCode, std::string)` because the current constructor takes `std::string_view`; the test is red for the missing owning constructor.

- [ ] **Step 4: Make `Error` own its context and add `TokenId`.**

In `include/edgellm/types.hpp`, add `#include <string>` and replace the `Error` class body:

```cpp
// Error carries a typed code plus an owning context string. The context is
// either a literal or a dynamically built field/tensor name; Error owns it
// so a Result can outlive the temporary that produced the name.
class [[nodiscard]] Error {
public:
  Error() noexcept = default;
  explicit Error(StatusCode code) noexcept : code_(code) {}
  Error(StatusCode code, std::string context)
      : code_(code), context_(std::move(context)) {}

  [[nodiscard]] StatusCode code() const noexcept { return code_; }
  [[nodiscard]] std::string_view context() const noexcept {
    return context_;
  }
  [[nodiscard]] bool ok() const noexcept {
    return code_ == StatusCode::ok;
  }

private:
  StatusCode code_ = StatusCode::ok;
  std::string context_{};
};
```

Add near the top of the namespace, after `StatusCode`:

```cpp
// Token IDs are fixed-width and signed: -1 is reserved as an invalid sentinel
// by callers, and the stable C ABI uses the same width.
using TokenId = std::int32_t;
```

The `#include <string_view>` stays for `context()`. `#include <utility>` already exists for `std::move`.

Because `Error` now owns a string, remove `noexcept` from `Result<T>::error()`,
`Result<T>::require_error()`, `Result<void>::error()` and
`Result<void>::Result(Error)` in the same header: copying the owning context can
allocate. Keep the `value()` accessors `noexcept`; they do not copy the error.

- [ ] **Step 5: Run the new test and the M0 contract tests.**

```sh
cmake --build --preset macos-arm64-debug --target edgellm_m1_types \
  edgellm_abi_contract_cpp
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-01.types|^T-M0-06.abi_cpp'
```

Expected: both pass. The M0.06 test proves the owning context did not change the `Result` contract.

- [ ] **Step 6: Commit.**

```sh
git add include/edgellm/types.hpp tests/unit/test_support.hpp \
  tests/unit/error_context.cpp CMakeLists.txt
git commit -m "feat: [M1.01] own error context and add fixed-width token ids"
```

---

## Task 3: Bounded, duplicate-rejecting JSON reader

**Files:**
- Create: `src/model/limits.hpp`
- Create: `src/model/json.hpp`
- Create: `src/model/json.cpp`
- Create: `tests/unit/bounded_json.cpp`
- Modify: `CMakeLists.txt` (core sources, include dirs, test registration)

**Interfaces:**
- Consumes: `Result<T>`, `Error`, nlohmann/json.
- Produces: `Result<nlohmann::json> parse_bounded_json(std::string_view text, const Limits&)`; `Limits` with all defaults used by later tasks.

- [ ] **Step 1: Write the failing parser test.**

`tests/unit/bounded_json.cpp`:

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

// T-M1-01.json: the manifest reader enforces byte, depth, string and node
// limits and rejects duplicate object keys before any model type is built.

#include <string>

#include "model/json.hpp"
#include "test_support.hpp"

namespace {

edgellm::Limits small_limits() {
  edgellm::Limits limits;
  limits.max_manifest_bytes = 1024;
  limits.max_json_depth = 3;
  limits.max_json_string_bytes = 8;
  limits.max_json_nodes = 16;
  return limits;
}

void test_valid_object() {
  auto parsed = edgellm::parse_bounded_json(
      R"({"architecture":"qwen2","layers":28})", small_limits());
  CHECK(parsed.has_value());
  CHECK(parsed.value().is_object());
  CHECK(parsed.value().at("architecture") == "qwen2");
  CHECK(parsed.value().at("layers") == 28);
}

void test_duplicate_key_rejected() {
  auto parsed = edgellm::parse_bounded_json(
      R"({"architecture":"qwen2","architecture":"qwen3"})", small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(parsed.error().context().find("duplicate key") != std::string::npos);
  CHECK(parsed.error().context().find("architecture") != std::string::npos);
}

void test_depth_limit() {
  const std::string at_limit = R"({"a":{"b":{"c":1}}})";
  auto ok = edgellm::parse_bounded_json(at_limit, small_limits());
  CHECK(ok.has_value());

  const std::string over_limit = R"({"a":{"b":{"c":{"d":1}}}})";
  auto bad = edgellm::parse_bounded_json(over_limit, small_limits());
  CHECK(!bad.has_value());
  CHECK(bad.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(bad.error().context().find("depth") != std::string::npos);
}

void test_string_limit() {
  auto parsed = edgellm::parse_bounded_json(
      R"({"name":"123456789"})", small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(parsed.error().context().find("string") != std::string::npos);
}

void test_byte_limit() {
  const std::string too_big(2048, ' ');
  auto parsed = edgellm::parse_bounded_json(too_big, small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::resource_exhausted);
  CHECK(parsed.error().context().find("bytes") != std::string::npos);
}

void test_malformed_and_trailing_garbage() {
  auto malformed = edgellm::parse_bounded_json(R"({"a":})", small_limits());
  CHECK(!malformed.has_value());
  CHECK(malformed.error().code() == edgellm::StatusCode::invalid_argument);

  auto trailing = edgellm::parse_bounded_json(R"({"a":1} junk)", small_limits());
  CHECK(!trailing.has_value());
  CHECK(trailing.error().code() == edgellm::StatusCode::invalid_argument);
}

void test_invalid_utf8_rejected() {
  std::string text = R"({"name":")";
  text.push_back(static_cast<char>(0xFF));
  text += R"("})";
  auto parsed = edgellm::parse_bounded_json(text, small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
}

} // namespace

int main() {
  test_valid_object();
  test_duplicate_key_rejected();
  test_depth_limit();
  test_string_limit();
  test_byte_limit();
  test_malformed_and_trailing_garbage();
  test_invalid_utf8_rejected();
  return edgellm::test::failures == 0 ? 0 : 1;
}
```

- [ ] **Step 2: Register the test and add the core include paths.**

In `CMakeLists.txt`, extend the core library:

```cmake
add_library(edgellm_core STATIC
  src/runtime/version.cpp
  src/model/json.cpp)
...
target_include_directories(edgellm_core SYSTEM PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
target_include_directories(edgellm_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>")
```

Add the test target beside `edgellm_m1_types`:

```cmake
add_executable(edgellm_m1_json tests/unit/bounded_json.cpp)
target_compile_features(edgellm_m1_json PRIVATE cxx_std_20)
set_target_properties(edgellm_m1_json PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_m1_json PRIVATE edgellm_core)
target_include_directories(edgellm_m1_json PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
target_compile_definitions(edgellm_m1_json PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_apply_warnings(edgellm_m1_json)
add_test(NAME T-M1-01.json COMMAND edgellm_m1_json)
set_tests_properties(T-M1-01.json PROPERTIES LABELS unit TIMEOUT 60)
```

Run:

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug --target edgellm_m1_json
```

Expected: compile failure because `src/model/json.hpp` and the source do not exist.

- [ ] **Step 3: Add `src/model/limits.hpp`.**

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

namespace edgellm {

// Limits are checked before containers or allocation-sized products are built.
// The defaults admit every M0.03 locked recipe with room to spare; tests lower
// individual fields to force each rejection path.
struct Limits {
  std::uint64_t max_manifest_bytes = 2u << 20;      // 2 MiB
  std::uint32_t max_json_depth = 16;
  std::uint64_t max_json_string_bytes = 64u << 10;  // 64 KiB
  std::uint64_t max_json_nodes = 1u << 16;
  std::uint32_t max_layers = 256;
  std::uint32_t max_vocab_size = 1u << 20;
  std::uint32_t max_hidden_size = 1u << 16;
  std::uint32_t max_attention_heads = 1024;
  std::uint32_t max_head_dim = 4096;
  std::uint32_t max_intermediate_size = 1u << 18;
  std::uint32_t max_positions = 1u << 20;
  std::uint32_t max_inventory_entries = 1u << 16;
  std::uint64_t max_tensor_bytes = 1ull << 40;      // 1 TiB
};

} // namespace edgellm
```

- [ ] **Step 4: Add `src/model/json.hpp`.**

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

#include <string_view>

#include <nlohmann/json.hpp>

#include <edgellm/types.hpp>

#include "model/limits.hpp"

namespace edgellm {

using Json = nlohmann::json;

// Parses one UTF-8 JSON document. Rejects a document over max_manifest_bytes,
// nesting deeper than max_json_depth, a string over max_json_string_bytes,
// more than max_json_nodes values, duplicate object keys, binary values,
// non-finite numbers and invalid UTF-8. The input is untrusted.
Result<Json> parse_bounded_json(std::string_view text, const Limits& limits);

} // namespace edgellm
```

- [ ] **Step 5: Implement `src/model/json.cpp`.**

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

#include "model/json.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace edgellm {
namespace {

Error invalid(std::string message) {
  return Error(StatusCode::invalid_argument, std::move(message));
}

bool valid_utf8(std::string_view text) {
  std::size_t i = 0;
  while (i < text.size()) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::size_t extra = 0;
    std::uint32_t code_point = 0;
    std::uint32_t minimum = 0;
    if (lead < 0x80) {
      ++i;
      continue;
    } else if ((lead & 0xE0) == 0xC0) {
      extra = 1;
      code_point = lead & 0x1F;
      minimum = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
      extra = 2;
      code_point = lead & 0x0F;
      minimum = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
      extra = 3;
      code_point = lead & 0x07;
      minimum = 0x10000;
    } else {
      return false;
    }
    if (i + extra >= text.size()) {
      return false;
    }
    for (std::size_t j = 1; j <= extra; ++j) {
      const auto continuation = static_cast<unsigned char>(text[i + j]);
      if ((continuation & 0xC0) != 0x80) {
        return false;
      }
      code_point = (code_point << 6) | (continuation & 0x3F);
    }
    if (code_point < minimum || code_point > 0x10FFFF ||
        (code_point >= 0xD800 && code_point <= 0xDFFF)) {
      return false;
    }
    i += extra + 1;
  }
  return true;
}

class BoundedSax final : public nlohmann::json_sax<Json> {
public:
  explicit BoundedSax(const Limits& limits) : limits_(limits) {}

  bool null() override { return value(Json(nullptr)); }
  bool boolean(bool val) override { return value(Json(val)); }
  bool number_integer(number_integer_t val) override { return value(Json(val)); }
  bool number_unsigned(number_unsigned_t val) override {
    return value(Json(val));
  }
  bool number_float(number_float_t val, const string_t&) override {
    if (!std::isfinite(val)) {
      return fail("non-finite number is not valid JSON");
    }
    return value(Json(val));
  }
  bool string(string_t& val) override {
    if (!check_string(val)) {
      return false;
    }
    return value(Json(val));
  }
  bool binary(binary_t&) override {
    return fail("binary values are not supported");
  }
  bool start_object(std::size_t) override {
    return start(Json::object(), true);
  }
  bool key(string_t& val) override {
    if (stack_.empty() || !stack_.back().is_object) {
      return fail("object key outside object");
    }
    if (!check_string(val)) {
      return false;
    }
    if (!stack_.back().keys.insert(val).second) {
      return fail("duplicate key \"" + val + "\"");
    }
    stack_.back().pending_key = val;
    stack_.back().has_key = true;
    return true;
  }
  bool end_object() override { return end(); }
  bool start_array(std::size_t) override {
    return start(Json::array(), false);
  }
  bool end_array() override { return end(); }
  bool parse_error(std::size_t position, const std::string&,
                   const nlohmann::detail::exception& ex) override {
    return fail("malformed JSON at byte " + std::to_string(position) +
                ": " + ex.what());
  }

  [[nodiscard]] const Error& error() const { return error_; }

  Result<Json> finish() {
    if (error_.ok() && root_seen_ && stack_.empty()) {
      return ok(std::move(root_));
    }
    if (!error_.ok()) {
      return fail<Json>(error_);
    }
    return fail<Json>(invalid("document has no single root value"));
  }

private:
  struct Frame {
    Json value;
    bool is_object = false;
    std::unordered_set<std::string> keys;
    std::string pending_key;
    bool has_key = false;
  };

  bool fail(std::string message) {
    if (error_.ok()) {
      error_ = invalid(std::move(message));
    }
    return false;
  }

  bool check_string(const std::string& text) {
    if (text.size() > limits_.max_json_string_bytes) {
      return fail("string exceeds max_json_string_bytes");
    }
    if (!valid_utf8(text)) {
      return fail("string is not valid UTF-8");
    }
    return true;
  }

  bool start(Json value, bool is_object) {
    if (stack_.size() >= limits_.max_json_depth) {
      return fail("document exceeds max_json_depth");
    }
    if (++node_count_ > limits_.max_json_nodes) {
      return fail("document exceeds max_json_nodes");
    }
    stack_.push_back(Frame{std::move(value), is_object, {}, {}, false});
    return true;
  }

  bool value(Json value) {
    if (++node_count_ > limits_.max_json_nodes) {
      return fail("document exceeds max_json_nodes");
    }
    return attach(std::move(value));
  }

  // Attaches an already-counted value. end() uses this so a container is not
  // counted twice (once at start, once at end).
  bool attach(Json value) {
    if (stack_.empty()) {
      if (root_seen_) {
        return fail("document has more than one root value");
      }
      root_ = std::move(value);
      root_seen_ = true;
      return true;
    }
    Frame& top = stack_.back();
    if (top.is_object) {
      if (!top.has_key) {
        return fail("object value without a key");
      }
      top.value[top.pending_key] = std::move(value);
      top.pending_key.clear();
      top.has_key = false;
    } else {
      top.value.push_back(std::move(value));
    }
    return true;
  }

  bool end() {
    if (stack_.empty()) {
      return fail("unbalanced object or array");
    }
    Frame frame = std::move(stack_.back());
    stack_.pop_back();
    if (frame.is_object && frame.has_key) {
      return fail("object has a key without a value");
    }
    return attach(std::move(frame.value));
  }

  const Limits& limits_;
  std::vector<Frame> stack_;
  Json root_;
  bool root_seen_ = false;
  std::uint64_t node_count_ = 0;
  Error error_;
};

} // namespace

Result<Json> parse_bounded_json(std::string_view text, const Limits& limits) {
  if (text.size() > limits.max_manifest_bytes) {
    return fail<Json>(Error(StatusCode::resource_exhausted,
                            "manifest exceeds max_manifest_bytes"));
  }
  const std::string input(text);
  BoundedSax sax(limits);
  const bool parsed = Json::sax_parse(input, &sax);
  if (!parsed) {
    return fail<Json>(sax.error());
  }
  return sax.finish();
}

} // namespace edgellm
```

Note: `Json::sax_parse` may invoke `parse_error` and return false; `sax.error()` is then set. If parsing fails because a handler returned false, `parse_error` may not be called, but our handler's `fail()` set `error_`. Good.

- [ ] **Step 6: Run the parser test.**

```sh
cmake --build --preset macos-arm64-debug --target edgellm_m1_json
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-01.json'
```

Expected: PASS for all seven cases.

- [ ] **Step 7: Commit.**

```sh
git add src/model/limits.hpp src/model/json.hpp src/model/json.cpp \
  tests/unit/bounded_json.cpp CMakeLists.txt
git commit -m "feat: [M1.01] parse bounded JSON manifests"
```

---

## Task 4: SHA-256 and Python-compatible canonical JSON

**Files:**
- Create: `src/model/sha256.hpp`
- Create: `src/model/sha256.cpp`
- Create: `src/model/canonical_json.hpp`
- Create: `src/model/canonical_json.cpp`
- Create: `tests/unit/canonical_digest.cpp`
- Modify: `CMakeLists.txt` (core sources, test registration)

**Interfaces:**
- Consumes: `Json` from `model/json.hpp`.
- Produces: `std::string sha256_hex(std::string_view)`; `std::string canonical_json(const Json&)`; `std::string python_float_repr(double)`. Later tasks compute `config_digest`, `quantization_digest`, `inventory_digest` and `semantic_digest` with these.

- [ ] **Step 1: Write the failing digest test.**

`tests/unit/canonical_digest.cpp`:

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

// T-M1-01.digest: SHA-256 and canonical JSON are byte-compatible with the
// M0.03 Python lock tooling.

#include <string>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/sha256.hpp"
#include "test_support.hpp"

namespace {

void test_sha256_vectors() {
  CHECK(edgellm::sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(edgellm::sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(edgellm::sha256_hex(
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK(edgellm::sha256_hex("The quick brown fox jumps over the lazy dog") ==
        "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592");
}

void test_python_float_repr() {
  CHECK(edgellm::python_float_repr(1e-6) == "1e-06");
  CHECK(edgellm::python_float_repr(1e-5) == "1e-05");
  CHECK(edgellm::python_float_repr(1e-4) == "0.0001");
  CHECK(edgellm::python_float_repr(1e-3) == "0.001");
  CHECK(edgellm::python_float_repr(0.0) == "0.0");
  CHECK(edgellm::python_float_repr(-0.0) == "-0.0");
  CHECK(edgellm::python_float_repr(1.0) == "1.0");
  CHECK(edgellm::python_float_repr(1.5) == "1.5");
  CHECK(edgellm::python_float_repr(123.456) == "123.456");
  CHECK(edgellm::python_float_repr(10000.0) == "10000.0");
  CHECK(edgellm::python_float_repr(1000000.0) == "1000000.0");
  CHECK(edgellm::python_float_repr(1e15) == "1000000000000000.0");
  CHECK(edgellm::python_float_repr(1e16) == "1e+16");
  CHECK(edgellm::python_float_repr(1.5e16) == "1.5e+16");
  CHECK(edgellm::python_float_repr(1.2345678901234567) ==
        "1.2345678901234567");
  CHECK(edgellm::python_float_repr(1.2345678901234567e20) ==
        "1.2345678901234567e+20");
  CHECK(edgellm::python_float_repr(2.2250738585072014e-308) ==
        "2.2250738585072014e-308");
}

void test_canonical_key_order_and_escaping() {
  edgellm::Json value = edgellm::Json::parse(
      R"({"b":1,"a":{"z":true,"y":null},"s":"a\"b\\c\nd"})");
  CHECK(edgellm::canonical_json(value) ==
        R"({"a":{"y":null,"z":true},"b":1,"s":"a\"b\\c\nd"})");
}

void test_canonical_arrays_preserve_order() {
  edgellm::Json value = edgellm::Json::parse(R"({"a":[3,1,2]})");
  CHECK(edgellm::canonical_json(value) == R"({"a":[3,1,2]})");
}

void test_canonical_non_ascii_is_escaped() {
  edgellm::Json value =
      edgellm::Json::parse("{\"s\":\"\\u00e9\",\"t\":\"\\ud83c\\udf0d\"}");
  CHECK(edgellm::canonical_json(value) ==
        "{\"s\":\"\\u00e9\",\"t\":\"\\ud83c\\udf0d\"}");
}

void test_canonical_float_matches_python() {
  edgellm::Json value = edgellm::Json::parse(
      R"({"eps":1e-06,"theta":1000000.0,"zero":0.0})");
  CHECK(edgellm::canonical_json(value) ==
        R"({"eps":1e-06,"theta":1000000.0,"zero":0.0})");
}

} // namespace

int main() {
  test_sha256_vectors();
  test_python_float_repr();
  test_canonical_key_order_and_escaping();
  test_canonical_arrays_preserve_order();
  test_canonical_non_ascii_is_escaped();
  test_canonical_float_matches_python();
  return edgellm::test::failures == 0 ? 0 : 1;
}
```

- [ ] **Step 2: Register the test.**

```cmake
add_executable(edgellm_m1_digest tests/unit/canonical_digest.cpp)
target_compile_features(edgellm_m1_digest PRIVATE cxx_std_20)
set_target_properties(edgellm_m1_digest PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_m1_digest PRIVATE edgellm_core)
target_include_directories(edgellm_m1_digest PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
target_compile_definitions(edgellm_m1_digest PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_apply_warnings(edgellm_m1_digest)
add_test(NAME T-M1-01.digest COMMAND edgellm_m1_digest)
set_tests_properties(T-M1-01.digest PROPERTIES LABELS unit TIMEOUT 60)
```

Run: expected compile failure for missing `model/sha256.hpp`.

- [ ] **Step 3: Implement SHA-256.**

`src/model/sha256.hpp`:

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

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace edgellm {

class Sha256 {
public:
  Sha256();
  void update(std::span<const std::uint8_t> data);
  std::array<std::uint8_t, 32> finish();

private:
  void transform(const std::uint8_t* block);

  std::array<std::uint32_t, 8> state_{};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffered_ = 0;
  std::uint64_t total_bits_ = 0;
};

std::string sha256_hex(std::string_view text);

} // namespace edgellm
```

`src/model/sha256.cpp` is the FIPS 180-4 implementation. Use the standard 64-round constants and the standard initial state:

```cpp
namespace {
constexpr std::uint32_t kRoundConstants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

std::uint32_t rotate_right(std::uint32_t value, unsigned bits) {
  return (value >> bits) | (value << (32 - bits));
}
} // namespace
```

Initial state: `0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19`. Padding: append `0x80`, zeros until length ≡ 56 mod 64, then the original bit length as big-endian `uint64`. `sha256_hex` hashes the bytes of `text`, then hex-encodes lower-case.

- [ ] **Step 4: Implement canonical JSON.**

`src/model/canonical_json.hpp`:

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

#include <string>

#include "model/json.hpp"

namespace edgellm {

// Canonical form used by tools/convert/lock_model.py: UTF-8, sorted object
// keys, no insignificant whitespace, preserved array order, finite numbers and
// Python-compatible float text. The value must already be valid UTF-8.
std::string canonical_json(const Json& value);

// Python float.__repr__/json.dumps text for a finite double.
std::string python_float_repr(double value);

} // namespace edgellm
```

`src/model/canonical_json.cpp`:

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

#include "model/canonical_json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace edgellm {
namespace {

void append_u_escape(std::uint32_t code_point, std::string& out) {
  char buffer[13];
  if (code_point <= 0xFFFF) {
    std::snprintf(buffer, sizeof buffer, "\\u%04x", code_point);
    out += buffer;
    return;
  }
  const std::uint32_t adjusted = code_point - 0x10000;
  std::snprintf(buffer, sizeof buffer, "\\u%04x\\u%04x",
                0xD800 + (adjusted >> 10), 0xDC00 + (adjusted & 0x3FF));
  out += buffer;
}

void append_escaped(std::string_view text, std::string& out) {
  out.push_back('"');
  std::size_t i = 0;
  while (i < text.size()) {
    const auto byte = static_cast<unsigned char>(text[i]);
    switch (byte) {
    case '"': out += "\\\""; ++i; break;
    case '\\': out += "\\\\"; ++i; break;
    case '\b': out += "\\b"; ++i; break;
    case '\f': out += "\\f"; ++i; break;
    case '\n': out += "\\n"; ++i; break;
    case '\r': out += "\\r"; ++i; break;
    case '\t': out += "\\t"; ++i; break;
    default:
      if (byte < 0x20) {
        append_u_escape(byte, out);
        ++i;
      } else if (byte < 0x80) {
        out.push_back(static_cast<char>(byte));
        ++i;
      } else {
        std::uint32_t code_point = 0;
        std::size_t extra = 0;
        if ((byte & 0xE0) == 0xC0) {
          code_point = byte & 0x1F;
          extra = 1;
        } else if ((byte & 0xF0) == 0xE0) {
          code_point = byte & 0x0F;
          extra = 2;
        } else {
          code_point = byte & 0x07;
          extra = 3;
        }
        for (std::size_t j = 1; j <= extra; ++j) {
          code_point = (code_point << 6) |
                       (static_cast<unsigned char>(text[i + j]) & 0x3F);
        }
        append_u_escape(code_point, out);
        i += extra + 1;
      }
      break;
    }
  }
  out.push_back('"');
}

void append_value(const Json& value, std::string& out) {
  switch (value.type()) {
  case Json::value_t::null:
    out += "null";
    break;
  case Json::value_t::boolean:
    out += value.get<bool>() ? "true" : "false";
    break;
  case Json::value_t::number_integer:
    out += std::to_string(value.get<std::int64_t>());
    break;
  case Json::value_t::number_unsigned:
    out += std::to_string(value.get<std::uint64_t>());
    break;
  case Json::value_t::number_float:
    out += python_float_repr(value.get<double>());
    break;
  case Json::value_t::string:
    append_escaped(value.get_ref<const std::string&>(), out);
    break;
  case Json::value_t::array: {
    out.push_back('[');
    bool first = true;
    for (const Json& element : value) {
      if (!first) {
        out.push_back(',');
      }
      first = false;
      append_value(element, out);
    }
    out.push_back(']');
    break;
  }
  case Json::value_t::object: {
    std::vector<std::string> keys;
    keys.reserve(value.size());
    for (auto it = value.begin(); it != value.end(); ++it) {
      keys.push_back(it.key());
    }
    std::sort(keys.begin(), keys.end());
    out.push_back('{');
    bool first = true;
    for (const std::string& key : keys) {
      if (!first) {
        out.push_back(',');
      }
      first = false;
      append_escaped(key, out);
      out.push_back(':');
      append_value(value.at(key), out);
    }
    out.push_back('}');
    break;
  }
  default:
    // Binary and discarded values cannot come from parse_bounded_json. An
    // internal invariant failure must not silently become JSON null.
    std::abort();
  }
}

} // namespace

std::string python_float_repr(double value) {
  if (value == 0.0) {
    return std::signbit(value) ? "-0.0" : "0.0";
  }
  char buffer[64];
  const auto converted = std::to_chars(
      buffer, buffer + sizeof buffer, value, std::chars_format::scientific);
  const std::string_view scientific(
      buffer, static_cast<std::size_t>(converted.ptr - buffer));
  bool negative = false;
  std::size_t begin = 0;
  if (scientific.front() == '-') {
    negative = true;
    begin = 1;
  }
  const std::size_t exponent_at = scientific.find('e', begin);
  std::string digits;
  for (std::size_t i = begin; i < exponent_at; ++i) {
    if (scientific[i] != '.') {
      digits.push_back(scientific[i]);
    }
  }
  while (digits.size() > 1 && digits.back() == '0') {
    digits.pop_back();
  }
  int exponent = 0;
  const char* exp_begin = scientific.data() + exponent_at + 1;
  if (*exp_begin == '+') {
    ++exp_begin;
  }
  std::from_chars(exp_begin, scientific.data() + scientific.size(), exponent);

  std::string out;
  if (negative) {
    out.push_back('-');
  }
  if (exponent >= -4 && exponent < 16) {
    if (exponent >= 0) {
      const auto integer_digits = static_cast<std::size_t>(exponent) + 1;
      if (digits.size() <= integer_digits) {
        out += digits;
        out.append(integer_digits - digits.size(), '0');
        out += ".0";
      } else {
        out.append(digits, 0, integer_digits);
        out.push_back('.');
        out.append(digits, integer_digits, std::string::npos);
      }
    } else {
      out += "0.";
      out.append(static_cast<std::size_t>(-exponent - 1), '0');
      out += digits;
    }
  } else {
    out.push_back(digits[0]);
    if (digits.size() > 1) {
      out.push_back('.');
      out.append(digits, 1, std::string::npos);
    }
    out.push_back('e');
    out.push_back(exponent < 0 ? '-' : '+');
    const int magnitude = exponent < 0 ? -exponent : exponent;
    if (magnitude < 10) {
      out.push_back('0');
    }
    out += std::to_string(magnitude);
  }
  return out;
}

std::string canonical_json(const Json& value) {
  std::string out;
  append_value(value, out);
  return out;
}

} // namespace edgellm
```

`std::from_chars` ignores a leading `+`, so the explicit skip is required. `digits` is never empty because `to_chars` always emits at least one mantissa digit.

- [ ] **Step 5: Add both sources to `edgellm_core` and run the test.**

```cmake
add_library(edgellm_core STATIC
  src/runtime/version.cpp
  src/model/json.cpp
  src/model/sha256.cpp
  src/model/canonical_json.cpp)
```

```sh
cmake --build --preset macos-arm64-debug --target edgellm_m1_digest
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-01.digest'
```

Expected: PASS for all SHA-256, float and canonicalization vectors.

- [ ] **Step 6: Commit.**

```sh
git add src/model/sha256.hpp src/model/sha256.cpp \
  src/model/canonical_json.hpp src/model/canonical_json.cpp \
  tests/unit/canonical_digest.cpp CMakeLists.txt
git commit -m "feat: [M1.01] add SHA-256 and M0-compatible canonical JSON"
```

---

## Task 5: Parse and validate the model recipe

**Files:**
- Create: `src/model/spec.hpp`
- Create: `src/model/spec.cpp`
- Create: `src/model/registry.hpp`
- Create: `src/model/registry.cpp`
- Create: `fixtures/model-spec/schema-gqa.json`
- Create: `tests/unit/model_spec.cpp`
- Modify: `CMakeLists.txt` (core sources and test registration)

**Interfaces:**
- Consumes: `parse_bounded_json`, `canonical_json`, `sha256_hex`.
- Produces:
  - `enum class Architecture { tiny_gqa, qwen2, qwen3 };`
  - `Result<ModelSpec> parse_model_spec(std::string_view manifest_json, const Limits&)`
  - `ModelSpec` with `required_tensors`, `config_digest` and `quantization_digest`.
  - `Result<Architecture> resolve_architecture(std::string_view)`.

`ModelSpec` and `WeightManifest` are the only recipe/inventory representation:
M1.03's CPU reference and M1.04's MLX decoder consume these headers and do not
re-parse `config.json` or the manifest independently.

The work-package text calls the argument "config"; the locked M0 file is a manifest document whose `config`, `quantization`, `tokenizer` and `tensor_inventory` are siblings. Parsing the manifest document is required to reach quantization and special IDs, so the parameter is named `manifest_json`.

- [ ] **Step 1: Write the schema-only fixture.**

`fixtures/model-spec/schema-gqa.json`:

```json
{
  "schema": "edgellm.model-manifest/1",
  "id": "schema-gqa",
  "config": {
    "architecture": "qwen2",
    "attention_bias": false,
    "attention_kind": "gqa",
    "attention_mask": "dense-causal",
    "configured_dtype": "float16",
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 64,
    "intermediate_size": 128,
    "max_position_embeddings": 256,
    "mlp_kind": "swiglu",
    "norm_kind": "rmsnorm",
    "num_attention_heads": 6,
    "num_hidden_layers": 1,
    "num_key_value_heads": 2,
    "qk_norm": false,
    "reference_dtype": "float16",
    "rms_norm_eps": 1e-06,
    "rope_convention": "split-half",
    "rope_scaling": null,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true,
    "vocab_size": 100
  },
  "quantization": {
    "biases_dtype": "float16",
    "bits": 4,
    "group_size": 16,
    "mode": "affine",
    "pack_order": "low-nibble-first",
    "packing": "row-major, values_per_word = 32 / bits",
    "scales_dtype": "float16",
    "semantics": "w = q * scale + bias; q is unsigned in [0, 2^bits - 1]",
    "word_dtype": "uint32"
  },
  "tied_aliases": [
    {"alias": "lm_head.weight", "target": "model.embed_tokens.weight"}
  ],
  "tokenizer": {
    "special_tokens": {
      "bos": null,
      "eos": {"id": 2, "token": "<|eos|>"},
      "pad": {"id": 0, "token": "<|pad|>"},
      "unk": null
    }
  },
  "tensor_inventory": [
    {"dtype": "float16", "name": "model.embed_tokens.biases", "quantized": false, "role": "affine_bias", "shape": [100, 4]},
    {"dtype": "float16", "name": "model.embed_tokens.scales", "quantized": false, "role": "affine_scale", "shape": [100, 4]},
    {"dtype": "uint32", "name": "model.embed_tokens.weight", "quantized": true, "role": "packed_affine_weight", "shape": [100, 8]},
    {"dtype": "float16", "name": "model.layers.0.input_layernorm.weight", "quantized": false, "role": "norm_weight", "shape": [64]},
    {"dtype": "float16", "name": "model.layers.0.mlp.down_proj.biases", "quantized": false, "role": "affine_bias", "shape": [64, 8]},
    {"dtype": "float16", "name": "model.layers.0.mlp.down_proj.scales", "quantized": false, "role": "affine_scale", "shape": [64, 8]},
    {"dtype": "uint32", "name": "model.layers.0.mlp.down_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [64, 16]},
    {"dtype": "float16", "name": "model.layers.0.mlp.gate_proj.biases", "quantized": false, "role": "affine_bias", "shape": [128, 4]},
    {"dtype": "float16", "name": "model.layers.0.mlp.gate_proj.scales", "quantized": false, "role": "affine_scale", "shape": [128, 4]},
    {"dtype": "uint32", "name": "model.layers.0.mlp.gate_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [128, 8]},
    {"dtype": "float16", "name": "model.layers.0.mlp.up_proj.biases", "quantized": false, "role": "affine_bias", "shape": [128, 4]},
    {"dtype": "float16", "name": "model.layers.0.mlp.up_proj.scales", "quantized": false, "role": "affine_scale", "shape": [128, 4]},
    {"dtype": "uint32", "name": "model.layers.0.mlp.up_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [128, 8]},
    {"dtype": "float16", "name": "model.layers.0.post_attention_layernorm.weight", "quantized": false, "role": "norm_weight", "shape": [64]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.k_proj.biases", "quantized": false, "role": "affine_bias", "shape": [32, 4]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.k_proj.scales", "quantized": false, "role": "affine_scale", "shape": [32, 4]},
    {"dtype": "uint32", "name": "model.layers.0.self_attn.k_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [32, 8]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.o_proj.biases", "quantized": false, "role": "affine_bias", "shape": [64, 6]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.o_proj.scales", "quantized": false, "role": "affine_scale", "shape": [64, 6]},
    {"dtype": "uint32", "name": "model.layers.0.self_attn.o_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [64, 12]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.q_proj.biases", "quantized": false, "role": "affine_bias", "shape": [96, 4]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.q_proj.scales", "quantized": false, "role": "affine_scale", "shape": [96, 4]},
    {"dtype": "uint32", "name": "model.layers.0.self_attn.q_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [96, 8]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.v_proj.biases", "quantized": false, "role": "affine_bias", "shape": [32, 4]},
    {"dtype": "float16", "name": "model.layers.0.self_attn.v_proj.scales", "quantized": false, "role": "affine_scale", "shape": [32, 4]},
    {"dtype": "uint32", "name": "model.layers.0.self_attn.v_proj.weight", "quantized": true, "role": "packed_affine_weight", "shape": [32, 8]},
    {"dtype": "float16", "name": "model.norm.weight", "quantized": false, "role": "norm_weight", "shape": [64]}
  ]
}
```

The projection shapes are the point of the fixture: `q_proj` logical `[96,64]`, `k_proj`/`v_proj` logical `[32,64]`, `o_proj` logical `[64,96]`; physical packed shapes are `[96,8]`, `[32,8]`, `[64,12]` at 4 bits. `hidden_size` (64) is deliberately different from `Hq * head_dim` (96).

- [ ] **Step 2: Write the failing recipe test.**

`tests/unit/model_spec.cpp` starts with the valid fixture and the config rejection matrix:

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

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/spec.hpp"
#include "test_support.hpp"

namespace {

using nlohmann::json;

json schema_fixture() {
  return json::parse(edgellm::test::read_file(
      "fixtures/model-spec/schema-gqa.json"));
}

const edgellm::TensorRequirement &requirement(
    const edgellm::ModelSpec &spec, const std::string &name) {
  for (const auto &tensor : spec.required_tensors) {
    if (tensor.name == name) {
      return tensor;
    }
  }
  std::fprintf(stderr, "FAIL: no requirement %s\n", name.c_str());
  ++edgellm::test::failures;
  static const edgellm::TensorRequirement missing{};
  return missing;
}

void test_valid_recipe_and_projection_shapes() {
  const std::string text =
      edgellm::test::read_file("fixtures/model-spec/schema-gqa.json");
  const auto parsed = edgellm::parse_model_spec(text, {});
  CHECK(parsed.has_value());
  if (!parsed) {
    return;
  }
  const edgellm::ModelSpec &spec = parsed.value();
  CHECK(spec.architecture == edgellm::Architecture::qwen2);
  CHECK(spec.hidden_size == 64);
  CHECK(spec.num_attention_heads == 6);
  CHECK(spec.num_key_value_heads == 2);
  CHECK(spec.head_dim == 16);
  CHECK(spec.vocab_size == 100);

  const auto &q = requirement(spec, "model.layers.0.self_attn.q_proj.weight");
  const auto &k = requirement(spec, "model.layers.0.self_attn.k_proj.weight");
  const auto &v = requirement(spec, "model.layers.0.self_attn.v_proj.weight");
  const auto &o = requirement(spec, "model.layers.0.self_attn.o_proj.weight");
  CHECK(q.logical_shape == std::vector<std::uint64_t>({96, 64}));
  CHECK(k.logical_shape == std::vector<std::uint64_t>({32, 64}));
  CHECK(v.logical_shape == std::vector<std::uint64_t>({32, 64}));
  CHECK(o.logical_shape == std::vector<std::uint64_t>({64, 96}));
  CHECK(q.shape == std::vector<std::uint64_t>({96, 8}));
  CHECK(o.shape == std::vector<std::uint64_t>({64, 12}));
  CHECK(spec.required_tensors.size() == 27);
  CHECK(spec.special_tokens.eos == 2);
  CHECK(spec.special_tokens.pad == 0);
  CHECK(!spec.special_tokens.bos.has_value());
}

std::string mutate(const json &base,
                   const std::function<void(json &)> &change) {
  json copy = base;
  change(copy);
  return copy.dump();
}

void test_config_rejections() {
  const json base = schema_fixture();

  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["num_key_value_heads"] = 4;
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("config.num_attention_heads") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"].erase("head_dim");
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("config.head_dim") != std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["architecture"] = "llama";
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.architecture") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["attention_mask"] = "sliding-window";
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.attention_mask") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["rope_scaling"] = json::object({{"type", "yarn"}});
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.rope_scaling") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["max_position_embeddings"] = 0;
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("config.max_position_embeddings") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["hidden_size"] = 65537;
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::resource_exhausted);
    CHECK(parsed.error().context().find("config.hidden_size") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["qk_norm"] = true;
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.qk_norm") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["quantization"]["mode"] = "gptq";
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("quantization.mode") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["quantization"]["bits"] = 3;
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() ==
          edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("quantization.bits") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["quantization"]["group_size"] = 24;
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("quantization.group_size") !=
          std::string::npos);
  }
}

} // namespace

int main() {
  test_valid_recipe_and_projection_shapes();
  test_config_rejections();
  return edgellm::test::failures == 0 ? 0 : 1;
}
```

Add `#include <functional>` for `std::function`.

Register:

```cmake
add_executable(edgellm_m1_model_spec tests/unit/model_spec.cpp)
target_compile_features(edgellm_m1_model_spec PRIVATE cxx_std_20)
set_target_properties(edgellm_m1_model_spec PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(edgellm_m1_model_spec PRIVATE edgellm_core)
target_include_directories(edgellm_m1_model_spec PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json")
target_compile_definitions(edgellm_m1_model_spec PRIVATE
  EDGELLM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
edgellm_apply_warnings(edgellm_m1_model_spec)
add_test(NAME T-M1-01.model_spec COMMAND edgellm_m1_model_spec)
set_tests_properties(T-M1-01.model_spec PROPERTIES LABELS unit TIMEOUT 60)
```

Run: expected compile failure for missing `model/spec.hpp`. Task 6 adds the `weights/manifest.hpp` include, the inventory tests and the locked-manifest digest cases.

- [ ] **Step 3: Add `src/model/spec.hpp`.**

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
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/limits.hpp"

namespace edgellm {

enum class Architecture { tiny_gqa, qwen2, qwen3 };
enum class DType { float32, float16, bfloat16, uint32 };
enum class TensorRole {
  packed_affine_weight,
  affine_scale,
  affine_bias,
  norm_weight,
  attention_bias
};
enum class QuantMode { affine };
enum class PackOrder { low_nibble_first };

struct QuantizationSpec {
  QuantMode mode = QuantMode::affine;
  std::uint32_t bits = 0;
  std::uint32_t group_size = 0;
  PackOrder pack_order = PackOrder::low_nibble_first;
  DType word_dtype = DType::uint32;
  DType scales_dtype = DType::float16;
  DType biases_dtype = DType::float16;
};

struct SpecialTokenIds {
  std::optional<TokenId> bos;
  std::optional<TokenId> eos;
  std::optional<TokenId> pad;
  std::optional<TokenId> unk;
  std::optional<TokenId> config_bos;
  std::optional<TokenId> config_eos;
};

struct TensorRequirement {
  std::string name;
  TensorRole role = TensorRole::norm_weight;
  std::optional<DType> dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint64_t> logical_shape;
  bool quantized = false;
};

struct ModelSpec {
  Architecture architecture = Architecture::tiny_gqa;
  std::uint32_t vocab_size = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t num_hidden_layers = 0;
  std::uint32_t num_attention_heads = 0;
  std::uint32_t num_key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t max_position_embeddings = 0;
  double rms_norm_eps = 0.0;
  double rope_theta = 0.0;
  bool tie_word_embeddings = false;
  bool qk_norm = false;
  bool attention_bias = false;
  std::optional<DType> configured_dtype;
  QuantizationSpec quantization;
  SpecialTokenIds special_tokens;
  std::vector<TensorRequirement> required_tensors;
  std::string config_digest;
  std::string quantization_digest;
};

Result<ModelSpec> parse_model_spec(std::string_view manifest_json,
                                   const Limits& limits);

} // namespace edgellm
```

- [ ] **Step 4: Add the registry rules.**

`src/model/registry.hpp`:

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

#include <string_view>

#include <edgellm/types.hpp>

#include "model/spec.hpp"

namespace edgellm {

struct RecipeRules {
  Architecture architecture;
  bool requires_qk_norm;
  bool allows_attention_bias;
  bool allows_qk_norm;
};

Result<Architecture> resolve_architecture(std::string_view name);
const RecipeRules& recipe_rules(Architecture architecture);

} // namespace edgellm
```

`src/model/registry.cpp` (with the standard project license header):

```cpp
#include "model/registry.hpp"

#include <string>

namespace edgellm {

Result<Architecture> resolve_architecture(std::string_view name) {
  if (name == "tiny-gqa") return ok(Architecture::tiny_gqa);
  if (name == "qwen2") return ok(Architecture::qwen2);
  if (name == "qwen3") return ok(Architecture::qwen3);
  return fail<Architecture>(Error(
      StatusCode::unsupported_capability,
      "config.architecture: unsupported architecture '" + std::string(name) +
          "'"));
}

const RecipeRules& recipe_rules(Architecture architecture) {
  static const RecipeRules tiny_gqa{
      Architecture::tiny_gqa, true, false, true};
  static const RecipeRules qwen2{
      Architecture::qwen2, false, true, false};
  static const RecipeRules qwen3{
      Architecture::qwen3, true, false, true};
  switch (architecture) {
  case Architecture::tiny_gqa: return tiny_gqa;
  case Architecture::qwen2: return qwen2;
  case Architecture::qwen3: return qwen3;
  }
  return tiny_gqa;
}

} // namespace edgellm
```

`recipe_rules` means: `requires_qk_norm` (tiny and qwen3), `allows_qk_norm` (tiny and qwen3), `allows_attention_bias` (qwen2 only). The schema fixture uses qwen2 with `qk_norm=false` and `attention_bias=false`, which is allowed.

- [ ] **Step 5: Implement `parse_model_spec`.**

`src/model/spec.cpp` contains:
1. `checked_mul`, `checked_add` helpers returning `Result<std::uint64_t>` with `resource_exhausted`.
2. Field readers that return `invalid_argument` with `config.<field>` / `quantization.<field>`.
3. `resolve_architecture`.
4. Recipe semantic checks listed in the rejection matrix.
5. `derive_required_tensors`.
6. Digests: `config_digest = "sha256:" + sha256_hex(canonical_json(root.at("config")))`; `quantization_digest = "sha256:" + sha256_hex(canonical_json(root.at("quantization")))`.

Key implementation rules:

- Required config fields: `architecture` (string), `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `max_position_embeddings` (unsigned integers), `rms_norm_eps`, `rope_theta` (finite numbers), `tie_word_embeddings`, `qk_norm`, `attention_bias` (booleans), `attention_kind`, `hidden_act`, `mlp_kind`, `norm_kind` (strings).
- Optional config fields: `attention_mask` defaults to `"dense-causal"`; `rope_convention` defaults to `"split-half"`; `rope_scaling` defaults to `null`; `configured_dtype` defaults to `null`.
- Semantic rules: `attention_kind == "gqa"`, `attention_mask == "dense-causal"`, `hidden_act == "silu"`, `mlp_kind == "swiglu"`, `norm_kind == "rmsnorm"`, `rope_convention == "split-half"`, `rope_scaling` null. Any deviation is `unsupported_capability` with the config field path.
- Numeric rules: `vocab_size > 0 && <= max_vocab_size`; `hidden_size > 0 && <= max_hidden_size`; `num_hidden_layers > 0 && <= max_layers`; `num_attention_heads > 0 && <= max_attention_heads`; `num_key_value_heads > 0 && <= max_attention_heads`; `head_dim > 0 && <= max_head_dim`; `intermediate_size > 0 && <= max_intermediate_size`; `max_position_embeddings > 0 && <= max_positions`. Zero or negative-like values are `invalid_argument`; values above the limit are `resource_exhausted`.
- JSON integers: accept signed and unsigned; reject a signed negative with `invalid_argument`; reject a value greater than `UINT32_MAX` with `resource_exhausted` before narrowing.
- GQA: `num_attention_heads % num_key_value_heads == 0`; error context `config.num_attention_heads`. Also require `num_key_value_heads <= num_attention_heads`.
- Floats: `std::isfinite(rms_norm_eps) && rms_norm_eps > 0`; `std::isfinite(rope_theta) && rope_theta > 0`.
- Recipe flags: qwen2 must have `qk_norm == false`; tiny-gqa and qwen3 must have `qk_norm == true`; qwen3 and tiny-gqa must have `attention_bias == false`. Error context `config.qk_norm` / `config.attention_bias`.
- Quantization: object required. `mode == "affine"`, `bits` in `{2,4,8}`, `word_dtype == "uint32"`, `pack_order == "low-nibble-first"`; otherwise `unsupported_capability`. `group_size > 0 && group_size % (32 / bits) == 0`; otherwise `invalid_argument` with context `quantization.group_size`. While deriving packed projections, if any logical input width `cols` is not divisible by `group_size`, return `invalid_argument` with context `quantization.group_size` (not a tensor context) so the schema fixture's `group_size=24` mutation is attributable to the declared layout. `scales_dtype` and `biases_dtype` in `{float16,bfloat16,float32}`; otherwise `unsupported_capability`. The `semantics` and `packing` strings are preserved for the digest but not interpreted.
- Special IDs: read `tokenizer.special_tokens.{bos,eos,pad,unk}` when present; each entry is an object with an integer `id`. Read `tokenizer.config_bos_token_id` and `config_eos_token_id` when present. Every ID must be in `[0, vocab_size)`; otherwise `invalid_argument` with `tokenizer.special_tokens.<name>` or `tokenizer.config_<name>_token_id`.
- Tokenizer asset/template digests are **not** recomputed in M1.01; the locked `tokenizer_sha256` policy belongs to M1.06. M1.01 only resolves and range-checks the special IDs that the decoder and sampler need.
- `derive_required_tensors`: exactly the M0.03 `derive_inventory` rules. For each packed projection append three requirements: packed weight (`shape={rows, cols*bits/32}`, `logical_shape={rows, cols}`, dtype=`word_dtype`, quantized=true), scales (`shape={rows, cols/group_size}`, dtype=`scales_dtype`), biases (same shape, `biases_dtype`). Add norm weights `[hidden]`, Q/K norm `[head_dim]` when `qk_norm`, attention biases `[Hq*D]`, `[Hkv*D]`, `[Hkv*D]` when `attention_bias`, MLP `[intermediate, hidden]`, `[intermediate, hidden]`, `[hidden, intermediate]`. If untied, add `lm_head` packed/scales/biases with rows=vocab, cols=hidden. Sort by name. Use checked arithmetic for `rows*cols`, `cols*bits/32` and every tensor byte product against `max_tensor_bytes`.
- `required_tensors.size()` must be 27 for the schema fixture, 54 for tiny-gqa, 732 for Qwen2.5 and 904 for Qwen3.

- [ ] **Step 6: Add the sources to `edgellm_core` and run the recipe test.**

```cmake
add_library(edgellm_core STATIC
  src/runtime/version.cpp
  src/model/json.cpp
  src/model/sha256.cpp
  src/model/canonical_json.cpp
  src/model/spec.cpp
  src/model/registry.cpp)
```

```sh
cmake --build --preset macos-arm64-debug --target edgellm_m1_model_spec
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-01.model_spec'
```

Expected: valid fixture and all ten config/quantization rejection cases pass.

- [ ] **Step 7: Commit.**

```sh
git add src/model/spec.hpp src/model/spec.cpp src/model/registry.hpp \
  src/model/registry.cpp fixtures/model-spec/schema-gqa.json \
  tests/unit/model_spec.cpp CMakeLists.txt
git commit -m "feat: [M1.01] validate model recipes before allocation"
```

---

## Task 6: Validate the tensor inventory and prove digest parity

**Files:**
- Create: `src/weights/manifest.hpp`
- Create: `src/weights/manifest.cpp`
- Modify: `tests/unit/model_spec.cpp` (add inventory, locked-manifest and digest cases)
- Modify: `CMakeLists.txt` (add `src/weights/manifest.cpp` to `edgellm_core`)

**Interfaces:**
- Consumes: `ModelSpec`, `parse_bounded_json`, `canonical_json`, `sha256_hex`.
- Produces:
  - `Result<TensorIndex> parse_tensor_index(std::string_view manifest_json, const Limits&)`
  - `Result<WeightManifest> validate_inventory(const ModelSpec&, const TensorIndex&)`
  - `WeightManifest` with sorted `TensorBinding`s, `dense_dtype`, `inventory_digest` and `semantic_digest`.

- [ ] **Step 1: Add the failing inventory and digest tests to `tests/unit/model_spec.cpp`.**

Add `#include "weights/manifest.hpp"` to that file's includes, then append:

```cpp
void test_inventory_rejections() {
  const json base = schema_fixture();

  {
    json m = base;
    m["tensor_inventory"].push_back(m["tensor_inventory"][0]);
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    CHECK(!index.has_value());
    CHECK(index.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(index.error().context().find("duplicate") != std::string::npos);
  }
  {
    json m = base;
    auto &inventory = m["tensor_inventory"];
    inventory.erase(std::remove_if(inventory.begin(), inventory.end(),
                                   [](const json &entry) {
                                     return entry["name"] ==
                                            "model.layers.0.self_attn.k_proj.biases";
                                   }),
                    inventory.end());
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("k_proj.biases") != std::string::npos);
  }
  {
    json m = base;
    m["config"]["tie_word_embeddings"] = false;
    m["tied_aliases"] = json::array();
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    CHECK(spec.has_value());
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("lm_head.") != std::string::npos);
  }
  {
    json m = base;
    m["tensor_inventory"].push_back(
        json{{"dtype", "uint32"},
             {"name", "lm_head.weight"},
             {"quantized", true},
             {"role", "packed_affine_weight"},
             {"shape", {100, 8}}});
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("lm_head.weight") != std::string::npos);
  }
  {
    json m = base;
    for (auto &entry : m["tensor_inventory"]) {
      if (entry["name"] == "model.layers.0.self_attn.q_proj.weight") {
        entry["shape"] = {96, 16};
      }
    }
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("q_proj.weight") != std::string::npos);
  }
  {
    json m = base;
    for (auto &entry : m["tensor_inventory"]) {
      if (entry["name"] == "model.norm.weight") {
        entry["shape"] = {4294967296ull, 4294967296ull};
      }
    }
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() ==
          edgellm::StatusCode::resource_exhausted);
    CHECK(manifest.error().context().find("model.norm.weight") !=
          std::string::npos);
  }
  {
    json m = base;
    for (auto &entry : m["tensor_inventory"]) {
      if (entry["name"] == "model.layers.0.self_attn.q_proj.scales") {
        entry["dtype"] = "float32";
      }
    }
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("q_proj.scales") != std::string::npos);
  }
}

void test_locked_manifest_digests() {
  struct Expected {
    const char *path;
    const char *quantization;
    const char *semantic;
  };
  const Expected expected[] = {
      {"fixtures/manifests/tiny-gqa.json",
       "sha256:24e324de44df76dff2ce27091b9510b83e52ba462db72a49d238ba8ff3641ee4",
       "sha256:027a8a56c930890102e597d1549bee3d9ea343d481942d7de6d42bbdc0301ff1"},
      {"fixtures/manifests/qwen2.5-1.5b-instruct.json",
       "sha256:cca50755bc93eb073234abf41d2f77cc06a0213b5a8c75c4a288a49b22915f5e",
       "sha256:afb1bcef241125189d9c076fbe61902ac2d79b439b5b1e8651a03aadd031c5e3"},
      {"fixtures/manifests/qwen3-4b.json",
       "sha256:3f5b7055cdb6db775321bda13fba7990b00403e86369821bdefd6790500265e3",
       "sha256:5e92b21ed077b86a24adc67d5942b23203f87d4ce67e30d50f598e3e7cce7941"},
  };
  for (const char *relative : {"fixtures/manifests/tiny-gqa.json",
                               "fixtures/manifests/qwen2.5-1.5b-instruct.json",
                               "fixtures/manifests/qwen3-4b.json"}) {
    const std::string text = edgellm::test::read_file(relative);
    const json lock = json::parse(text);
    const auto spec = edgellm::parse_model_spec(text, {});
    CHECK(spec.has_value());
    if (!spec) {
      continue;
    }
    CHECK(spec.value().config_digest ==
          lock["digests"]["config_sha256"].get<std::string>());

    const auto index = edgellm::parse_tensor_index(text, {});
    CHECK(index.has_value());
    if (!index) {
      continue;
    }
    const auto manifest = edgellm::validate_inventory(spec.value(), index.value());
    CHECK(manifest.has_value());
    if (!manifest) {
      continue;
    }
    CHECK(manifest.value().inventory_digest ==
          lock["digests"]["inventory_sha256"].get<std::string>());
    CHECK(spec.value().required_tensors.size() ==
          index.value().tensors.size());

    const Expected *matched = nullptr;
    for (const Expected &entry : expected) {
      if (std::string(relative) == entry.path) {
        matched = &entry;
      }
    }
    CHECK(matched != nullptr);
    if (matched != nullptr) {
      CHECK(spec.value().quantization_digest == matched->quantization);
      CHECK(manifest.value().semantic_digest == matched->semantic);
    }
  }
}

void test_digest_stability_and_sensitivity() {
  const json base = schema_fixture();
  const std::string original = base.dump();
  const auto spec0 = edgellm::parse_model_spec(original, {});
  const auto index0 = edgellm::parse_tensor_index(original, {});
  CHECK(spec0.has_value());
  CHECK(index0.has_value());
  if (!spec0 || !index0) {
    return;
  }
  const auto manifest0 =
      edgellm::validate_inventory(spec0.value(), index0.value());
  CHECK(manifest0.has_value());
  if (!manifest0) {
    return;
  }

  // Key-order invariance is exercised in T-M1-01.digest with ordered_json.
  json positioned = base;
  positioned["config"]["max_position_embeddings"] = 257;
  const auto spec1 = edgellm::parse_model_spec(positioned.dump(), {});
  CHECK(spec1.has_value());
  if (!spec1) {
    return;
  }
  CHECK(spec1.value().config_digest != spec0.value().config_digest);
  CHECK(spec1.value().quantization_digest == spec0.value().quantization_digest);
  const auto index1 = edgellm::parse_tensor_index(positioned.dump(), {});
  CHECK(index1.has_value());
  if (!index1) {
    return;
  }
  const auto manifest1 =
      edgellm::validate_inventory(spec1.value(), index1.value());
  CHECK(manifest1.has_value());
  if (!manifest1) {
    return;
  }
  CHECK(manifest1.value().inventory_digest ==
        manifest0.value().inventory_digest);
  CHECK(manifest1.value().semantic_digest != manifest0.value().semantic_digest);

  json quantized = base;
  quantized["quantization"]["bits"] = 8;
  for (auto &entry : quantized["tensor_inventory"]) {
    if (entry["quantized"] == true) {
      entry["shape"][1] = entry["shape"][1].get<std::uint64_t>() * 2;
    }
  }
  const auto spec2 = edgellm::parse_model_spec(quantized.dump(), {});
  CHECK(spec2.has_value());
  if (!spec2) {
    return;
  }
  CHECK(spec2.value().config_digest == spec0.value().config_digest);
  CHECK(spec2.value().quantization_digest != spec0.value().quantization_digest);
  const auto index2 = edgellm::parse_tensor_index(quantized.dump(), {});
  CHECK(index2.has_value());
  if (!index2) {
    return;
  }
  const auto manifest2 =
      edgellm::validate_inventory(spec2.value(), index2.value());
  CHECK(manifest2.has_value());
  if (!manifest2) {
    return;
  }
  CHECK(manifest2.value().inventory_digest != manifest0.value().inventory_digest);
  CHECK(manifest2.value().semantic_digest != manifest0.value().semantic_digest);
}
```

Call all three new functions from `main()`.

The key-order permutation case belongs in `T-M1-01.digest` because it needs
`nlohmann::ordered_json` (plain `nlohmann::json` stores object keys sorted, so
`dump()` would not actually permute the input text). Add `<algorithm>`,
`<vector>`, `"model/spec.hpp"` and `"weights/manifest.hpp"` to that test's
includes, then:

```cpp
nlohmann::ordered_json reorder_keys(const edgellm::Json &value) {
  if (value.is_object()) {
    std::vector<std::string> keys;
    for (auto it = value.begin(); it != value.end(); ++it) {
      keys.push_back(it.key());
    }
    std::reverse(keys.begin(), keys.end());
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    for (const auto &key : keys) {
      out[key] = reorder_keys(value.at(key));
    }
    return out;
  }
  if (value.is_array()) {
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const auto &element : value) {
      out.push_back(reorder_keys(element));
    }
    return out;
  }
  return nlohmann::ordered_json(value);
}

void test_key_order_does_not_change_digest() {
  const std::string text = edgellm::test::read_file(
      "fixtures/manifests/qwen2.5-1.5b-instruct.json");
  const edgellm::Json lock = edgellm::Json::parse(text);
  const auto original_spec = edgellm::parse_model_spec(text, {});
  const auto original_index = edgellm::parse_tensor_index(text, {});
  CHECK(original_spec.has_value());
  CHECK(original_index.has_value());
  if (!original_spec || !original_index) {
    return;
  }
  const auto original_manifest =
      edgellm::validate_inventory(original_spec.value(), original_index.value());
  CHECK(original_manifest.has_value());
  if (!original_manifest) {
    return;
  }

  const std::string permuted = reorder_keys(lock).dump();
  const auto permuted_spec = edgellm::parse_model_spec(permuted, {});
  const auto permuted_index = edgellm::parse_tensor_index(permuted, {});
  CHECK(permuted_spec.has_value());
  CHECK(permuted_index.has_value());
  if (!permuted_spec || !permuted_index) {
    return;
  }
  const auto permuted_manifest =
      edgellm::validate_inventory(permuted_spec.value(), permuted_index.value());
  CHECK(permuted_manifest.has_value());
  if (!permuted_manifest) {
    return;
  }
  CHECK(permuted_spec.value().config_digest ==
        original_spec.value().config_digest);
  CHECK(permuted_manifest.value().inventory_digest ==
        original_manifest.value().inventory_digest);
  CHECK(permuted_manifest.value().semantic_digest ==
        original_manifest.value().semantic_digest);
}
```

Add `test_key_order_does_not_change_digest();` to `main()` in
`tests/unit/canonical_digest.cpp`.

`tests/unit/canonical_digest.cpp` already includes `model/json.hpp`; add `model/spec.hpp` and `weights/manifest.hpp` includes and the helper.

- [ ] **Step 2: Add `src/weights/manifest.hpp`.**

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
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/limits.hpp"
#include "model/spec.hpp"

namespace edgellm {

struct TensorDecl {
  std::string name;
  DType dtype = DType::uint32;
  std::vector<std::uint64_t> shape;
  std::optional<std::vector<std::uint64_t>> logical_shape;
  TensorRole role = TensorRole::norm_weight;
  bool quantized = false;
  std::optional<std::vector<std::uint64_t>> data_offsets;
  std::optional<std::string> shard;
};

struct TiedAlias {
  std::string alias;
  std::string target;
};

struct TensorIndex {
  std::vector<TensorDecl> tensors;
  std::vector<TiedAlias> tied_aliases;
};

struct TensorBinding {
  std::string name;
  TensorRole role = TensorRole::norm_weight;
  DType dtype = DType::uint32;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint64_t> logical_shape;
  bool quantized = false;
  std::optional<std::vector<std::uint64_t>> data_offsets;
  std::optional<std::string> shard;
};

struct WeightManifest {
  std::vector<TensorBinding> tensors;
  DType dense_dtype = DType::float32;
  std::vector<TiedAlias> tied_aliases;
  std::string inventory_digest;
  std::string semantic_digest;
};

Result<TensorIndex> parse_tensor_index(std::string_view manifest_json,
                                       const Limits& limits);
Result<WeightManifest> validate_inventory(const ModelSpec& spec,
                                          const TensorIndex& index);

} // namespace edgellm
```

- [ ] **Step 3: Implement `parse_tensor_index` and `validate_inventory`.**

Implementation requirements for `src/weights/manifest.cpp`:

`parse_tensor_index`:
1. `parse_bounded_json`; require a root object with `schema == "edgellm.model-manifest/1"`.
2. `tensor_inventory` must be an array; its length is checked against `max_inventory_entries` before iteration.
3. For each entry, reject unknown keys outside `{name,dtype,shape,role,quantized,logical_shape,data_offsets,shard}` with `tensor:<name>: unknown field <key>`.
4. `name` must be a non-empty string; duplicate names are rejected with `tensor:<name>: duplicate tensor`.
5. `dtype` maps `float32`, `float16`, `bfloat16`, `uint32`; `role` maps the five role strings; unknown values are `unsupported_capability`.
6. `shape` is a non-empty array of non-negative integers. `logical_shape` and `data_offsets`, when present, are arrays of non-negative integers; `data_offsets` has exactly two entries with `end >= start`.
7. `shard`, when present, is a non-empty string.
8. `quantized` must be a boolean.
9. `tied_aliases`, when present, must be an array of objects with exactly `alias` and `target` string fields.

`validate_inventory`:
1. Before any semantic comparison, iterate every declared tensor and compute `numel = product(shape)` and `bytes = numel * dtype_size` with checked arithmetic. On overflow or `bytes > max_tensor_bytes`, return `resource_exhausted` with `tensor:<name>`. This is the "overflow before allocation" guard.
2. Build a name→decl map; reject duplicates (defensive; `parse_tensor_index` already does).
3. Compare the declared name set with `spec.required_tensors`: missing → `tensor:<name>: missing required tensor`; unexpected → `tensor:<name>: unexpected tensor`. Both `invalid_argument`.
4. For each requirement:
   - `shape` must equal the required physical shape.
   - For packed weights, `logical_shape`, when present, must equal the required logical shape. When absent, the physical shape and group layout are still checked.
   - `role` must equal the required role.
   - `dtype`: packed must equal `word_dtype`; scales/biases must equal their declared dtypes; dense/norm/attention-bias must be a float dtype.
   - `quantized` must match the requirement.
5. For every scales/biases entry, require the companion packed weight to exist.
6. For every packed weight, require `logical_cols % quantization.group_size == 0` and `physical_cols == logical_cols * bits / 32` using checked arithmetic.
7. Dense dtype consistency: every non-quantized tensor must share one `DType` in `{float32,float16,bfloat16}`; store it in `WeightManifest::dense_dtype`.
8. Tied identity:
   - `spec.tie_word_embeddings == true`: `tied_aliases` must be exactly `[{"lm_head.weight","model.embed_tokens.weight"}]` (order-insensitive, no extras, no duplicates); `lm_head.weight`, `lm_head.scales`, `lm_head.biases` must not be stored; the target must exist.
   - `spec.tie_word_embeddings == false`: `tied_aliases` must be empty; the required `lm_head.*` entries must be stored.
   - Any mismatch is `invalid_argument` with context `tied_aliases` or `tensor:lm_head.weight`.
9. Sort the bindings by name for the returned `WeightManifest`.
10. Compute `inventory_digest` from the *original declared order*:
    - Build a `Json` array; for each `TensorDecl` emit exactly the keys present in the manifest: `name`, `dtype` (mapped string), `shape`, `role` (mapped string), `quantized`, plus `logical_shape`, `data_offsets`, `shard` only when present.
    - `Json material = {{"tensor_inventory", entries}, {"tied_aliases", aliases_json}};`
    - `inventory_digest = "sha256:" + sha256_hex(canonical_json(material));`
    This reproduces `digests.inventory_sha256` for all three locked manifests.
11. Compute `semantic_digest`:
    ```cpp
    Json identity = Json::object();
    identity["identity_schema"] = "edgellm.m1-identity/1";
    identity["config_sha256"] = spec.config_digest;
    identity["quantization_sha256"] = spec.quantization_digest;
    identity["inventory_sha256"] = inventory_digest;
    semantic_digest = "sha256:" + sha256_hex(canonical_json(identity));
    ```

- [ ] **Step 4: Add `src/weights/manifest.cpp` to `edgellm_core` and run the tests.**

```cmake
add_library(edgellm_core STATIC
  src/runtime/version.cpp
  src/model/json.cpp
  src/model/sha256.cpp
  src/model/canonical_json.cpp
  src/model/spec.cpp
  src/model/registry.cpp
  src/weights/manifest.cpp)
```

```sh
cmake --build --preset macos-arm64-debug --target edgellm_m1_model_spec \
  edgellm_m1_digest
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-01.(model_spec|digest)'
```

Expected: all cases pass, including exact equality with the three checked-in `config_sha256` and `inventory_sha256` values.

- [ ] **Step 5: Commit.**

```sh
git add src/weights/manifest.hpp src/weights/manifest.cpp \
  tests/unit/model_spec.cpp tests/unit/canonical_digest.cpp CMakeLists.txt
git commit -m "feat: [M1.01] validate inventories and match M0 digests"
```

---

## Task 7: Full package run, format coverage and Linux portability

**Files:**
- Modify: `tests/integration/format_check.cmake` (cover `tests/unit` and `src` headers)
- Create: `artifacts/M1/M1.01/ctest.log`
- Create: `artifacts/M1/M1.01/environment.json`

**Interfaces:**
- Consumes: all previous tasks.
- Produces: the package-level PASS log used by the gate.

- [ ] **Step 1: Extend the format check.**

In `tests/integration/format_check.cmake`, add:

```cmake
  "${SOURCE_DIR}/src/*.h"
  "${SOURCE_DIR}/src/*.hpp"
  "${SOURCE_DIR}/tests/unit/*.cpp"
  "${SOURCE_DIR}/tests/unit/*.hpp"
```

The existing `list(FILTER _sources EXCLUDE REGEX "/third_party/")` keeps the vendored header out.

- [ ] **Step 2: Run clang-format and the whole package.**

```sh
mkdir -p artifacts/M1/M1.01
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-01' | tee artifacts/M1/M1.01/ctest.log
```

Expected: `T-M1-01.dependency`, `T-M1-01.types`, `T-M1-01.json`, `T-M1-01.digest` and `T-M1-01.model_spec` all pass; the filter selects five tests, never zero.

- [ ] **Step 3: Run the full preset to catch regressions.**

```sh
./ci/test-preset.sh macos-arm64-debug | tee artifacts/M1/M1.01/full-preset.log
```

Expected: every M0 test stays green.

- [ ] **Step 4: Record the environment.**

```json
{
  "schema": 1,
  "work_package": "M1.01",
  "target": "apple-m5",
  "host": "macOS-27.2.1-arm64",
  "compiler": "Apple clang 21.0.0",
  "cmake": "4.2.3",
  "preset": "macos-arm64-debug",
  "revision": "<output of git rev-parse HEAD>",
  "commands": [
    "cmake --preset macos-arm64-debug",
    "cmake --build --preset macos-arm64-debug",
    "ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-01'",
    "./ci/test-preset.sh macos-arm64-debug"
  ]
}
```

Replace `<output of git rev-parse HEAD>` with the actual revision; that is the only dynamic value.

- [ ] **Step 5: Push and let Linux ARM64 CI run.**

```sh
git add tests/integration/format_check.cmake artifacts/M1/M1.01
git commit -m "test: [M1.01] cover unit headers in format and record package run"
git push -u origin feat/m1-01-model-spec
```

Open the PR with title `feat: [M1.01] validate model recipes and tensor inventories`. The existing Linux ARM64 workflow runs the portable suite. Record the run URL in `artifacts/M1/M1.01/linux-arm64-ci.md`. If no Linux runner is available, the row is `NOT_RUN`; do not mark it `PASS`.

- [ ] **Step 6: Commit the Linux evidence.**

```sh
git add artifacts/M1/M1.01/linux-arm64-ci.md
git commit -m "docs: [M1.01] record the Linux ARM64 package run"
```

---

## Task 8: Record the gate, layouts and rejection matrix

**Files:**
- Create: `artifacts/M1/M1.01/gate.json`
- Create: `artifacts/M1/M1.01/layouts.json`
- Create: `artifacts/M1/M1.01/digests.json`
- Create: `artifacts/M1/M1.01/rejection_matrix.json`
- Create: `artifacts/M1/M1.01/README.md`
- Modify: `docs/implementation/detailed/M1-native-inference.md` (M1.01 checklist)
- Modify: `docs/model-support.md` (native validation note)
- Modify: `CLAUDE.md` (project status)

**Interfaces:**
- Consumes: the passing test run and digest values.
- Produces: the M1.01 evidence package and the milestone handoff.

- [ ] **Step 1: Write `layouts.json`.**

Record the validated physical/logical dimensions. Use these exact values:

```json
{
  "schema": 1,
  "work_package": "M1.01",
  "recipes": {
    "schema-gqa": {
      "hidden": 64,
      "query_heads": 6,
      "kv_heads": 2,
      "head_dim": 16,
      "q_proj_logical": [96, 64],
      "k_proj_logical": [32, 64],
      "v_proj_logical": [32, 64],
      "o_proj_logical": [64, 96],
      "q_proj_physical": [96, 8],
      "o_proj_physical": [64, 12],
      "required_tensors": 27,
      "tied_output": "lm_head.weight -> model.embed_tokens.weight"
    },
    "tiny-gqa": {"required_tensors": 54},
    "qwen2.5-1.5b-instruct": {"required_tensors": 732},
    "qwen3-4b": {"required_tensors": 904}
  }
}
```

- [ ] **Step 2: Write `digests.json` with the C++ and locked values.**

```json
{
  "schema": 1,
  "work_package": "M1.01",
  "note": "config_sha256 and inventory_sha256 are produced by the C++ core and must equal the M0.03 lock. quantization_sha256 is SHA-256 of the canonical quantization object; semantic_sha256 is the M1 identity composition over the three component digests. The tiny quantization digest equals its M0.03 scaffold digest; the real-model M0.03 quantization digests also fold in inventory bindings and aliases, so they are not expected to match this simpler component digest.",
  "models": [
    {
      "id": "tiny-gqa",
      "config_sha256": "sha256:853aa8f1ffb119aa6ae47a37ab297ff4d035a94eef83898141e46bf7d2d40bbb",
      "inventory_sha256": "sha256:aff049d2c2e4222ce7c908ca90d19fa01a3c2bfa8580639f701c1fb187c5cb53",
      "quantization_sha256": "sha256:24e324de44df76dff2ce27091b9510b83e52ba462db72a49d238ba8ff3641ee4",
      "semantic_sha256": "sha256:027a8a56c930890102e597d1549bee3d9ea343d481942d7de6d42bbdc0301ff1"
    },
    {
      "id": "qwen2.5-1.5b-instruct",
      "config_sha256": "sha256:f4c47af769de46ac59942d5b1dfb5b080faced0392aebd57985d78dcaf5af9ef",
      "inventory_sha256": "sha256:1b98e9d492f39c5585a039ef357435e6240baeda7ae408ff44c97692aaf5f427",
      "quantization_sha256": "sha256:cca50755bc93eb073234abf41d2f77cc06a0213b5a8c75c4a288a49b22915f5e",
      "semantic_sha256": "sha256:afb1bcef241125189d9c076fbe61902ac2d79b439b5b1e8651a03aadd031c5e3"
    },
    {
      "id": "qwen3-4b",
      "config_sha256": "sha256:d7f0811a4ce2947516e3c173c05eba5b612208d9b2ccad71d0ca4b03700fe23b",
      "inventory_sha256": "sha256:b6fc89cb5c7ce7c106c0c74820710e5234b361a5c4d45959dd63d28abf0759e9",
      "quantization_sha256": "sha256:3f5b7055cdb6db775321bda13fba7990b00403e86369821bdefd6790500265e3",
      "semantic_sha256": "sha256:5e92b21ed077b86a24adc67d5942b23203f87d4ce67e30d50f598e3e7cce7941"
    }
  ],
  "mutations": {
    "key_order": "unchanged for all three digests",
    "max_position_embeddings_change": "config and semantic changed; inventory unchanged",
    "quantization_bits_change": "quantization, inventory and semantic changed; config unchanged"
  }
}
```

The values above were independently reproduced with the M0.03 canonicalization
rules over the checked-in manifests. `T-M1-01.model_spec` asserts the same
values; if a C++ digest differs, fix the canonicalization, not the evidence.

- [ ] **Step 3: Write `rejection_matrix.json`.**

```json
{
  "schema": 1,
  "work_package": "M1.01",
  "cases": [
    {"case": "malformed_json", "status": "invalid_argument", "context": "json"},
    {"case": "duplicate_json_key", "status": "invalid_argument", "context": "manifest"},
    {"case": "depth_limit", "status": "invalid_argument", "context": "json"},
    {"case": "string_limit", "status": "invalid_argument", "context": "json"},
    {"case": "byte_limit", "status": "resource_exhausted", "context": "manifest"},
    {"case": "missing_field", "status": "invalid_argument", "context": "config.head_dim"},
    {"case": "unknown_architecture", "status": "unsupported_capability", "context": "config.architecture"},
    {"case": "gqa_division", "status": "invalid_argument", "context": "config.num_attention_heads"},
    {"case": "unsupported_attention_mask", "status": "unsupported_capability", "context": "config.attention_mask"},
    {"case": "unknown_rope_scaling", "status": "unsupported_capability", "context": "config.rope_scaling"},
    {"case": "invalid_context", "status": "invalid_argument", "context": "config.max_position_embeddings"},
    {"case": "dimension_over_limit", "status": "resource_exhausted", "context": "config.hidden_size"},
    {"case": "recipe_qk_norm_mismatch", "status": "unsupported_capability", "context": "config.qk_norm"},
    {"case": "unsupported_quantization_mode", "status": "unsupported_capability", "context": "quantization.mode"},
    {"case": "unsupported_quantization_bits", "status": "unsupported_capability", "context": "quantization.bits"},
    {"case": "invalid_group_layout", "status": "invalid_argument", "context": "quantization.group_size"},
    {"case": "duplicate_tensor", "status": "invalid_argument", "context": "tensor:"},
    {"case": "missing_tensor", "status": "invalid_argument", "context": "tensor:"},
    {"case": "unexpected_tensor", "status": "invalid_argument", "context": "tensor:"},
    {"case": "packed_shape_mismatch", "status": "invalid_argument", "context": "tensor:"},
    {"case": "scale_dtype_mismatch", "status": "invalid_argument", "context": "tensor:"},
    {"case": "tensor_shape_overflow", "status": "resource_exhausted", "context": "tensor:model.norm.weight"},
    {"case": "untied_missing_lm_head", "status": "invalid_argument", "context": "tensor:lm_head.weight"},
    {"case": "tied_head_also_stored", "status": "invalid_argument", "context": "tensor:lm_head.weight"}
  ]
}
```

- [ ] **Step 4: Write `gate.json`.**

```json
{
  "schema": 1,
  "work_package": "M1.01",
  "status": "complete",
  "decision": "PASS",
  "target": "apple-m5",
  "revision": "<git rev-parse HEAD>",
  "generated": "2026-12-05",
  "rows": [
    {"id": "dependency", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/ctest.log", "reason": ""},
    {"id": "types", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/ctest.log", "reason": ""},
    {"id": "json-limits", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/ctest.log", "reason": ""},
    {"id": "digest-parity", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/digests.json", "reason": ""},
    {"id": "model-spec", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/layouts.json", "reason": ""},
    {"id": "rejection-matrix", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/rejection_matrix.json", "reason": ""},
    {"id": "full-preset", "target": "apple-m5", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/full-preset.log", "reason": ""},
    {"id": "linux-arm64", "target": "linux-arm64", "status": "PASS", "required": true, "evidence": "artifacts/M1/M1.01/linux-arm64-ci.md", "reason": "record the PR run URL"}
  ]
}
```

If any row did not run, set it to `NOT_RUN` with the missing device/artifact reason and set the package decision accordingly. Never record `PASS` for a row that did not execute.

- [ ] **Step 5: Update the M1.01 checklist and support docs.**

In `docs/implementation/detailed/M1-native-inference.md`, mark the six M1.01 checkboxes `[x]` and append a short `**PASS**` note naming `T-M1-01`, the three locked manifests, the digest parity and the evidence directory, matching the M0 style.

In `docs/model-support.md`, add a subsection:

```markdown
## Native recipe validation (M1.01)

`parse_model_spec` and `validate_inventory` validate the locked tiny-GQA,
Qwen2.5-1.5B and Qwen3-4B recipes before any weight allocation. The C++ core
reproduces the M0.03 `config_sha256` and `inventory_sha256` values exactly and
records an M1 semantic identity digest. The validated projection layouts and the
typed rejection matrix are in `artifacts/M1/M1.01/`.
```

In `CLAUDE.md`, update the project-status paragraph to state that M0 is complete
and M1.01 implements bounded recipe/inventory validation; keep the existing
"do not describe planned behavior as implemented" rule.

- [ ] **Step 6: Write the evidence README.**

`artifacts/M1/M1.01/README.md`:

```markdown
# M1.01 — Recipe and tensor inventory validation

Status: PASS on apple-m5; Linux ARM64 recorded from the PR workflow.

| Evidence | Meaning |
|---|---|
| `ctest.log` | `ctest -R '^T-M1-01'` on `macos-arm64-debug` |
| `full-preset.log` | `ci/test-preset.sh macos-arm64-debug` |
| `environment.json` | revision, target, compiler, commands |
| `layouts.json` | validated projection and packed shapes |
| `digests.json` | C++ vs M0.03 config/inventory digests and mutation results |
| `rejection_matrix.json` | every rejection case with typed status and field/tensor context |
| `linux-arm64-ci.md` | Linux ARM64 workflow run and result |
| `gate.json` | package roll-up |

No weight shard was opened and no model array was allocated in this package.
```

- [ ] **Step 7: Commit the evidence and docs.**

```sh
git add artifacts/M1/M1.01 docs/implementation/detailed/M1-native-inference.md \
  docs/model-support.md CLAUDE.md
git commit -m "docs: [M1.01] record validated layouts, digests and rejection matrix"
```

---

## Acceptance Coverage Map

| Issue #11 requirement | Owning task / test |
|---|---|
| Explicit GQA head shapes and tied output identity | Task 5 valid fixture; Task 6 tied/untied cases |
| Reject invalid GQA division | Task 5 `test_config_rejections` |
| Reject unsupported position/attention semantics | Task 5 `attention_mask`, `rope_scaling`, recipe flags |
| Reject duplicate or missing tensors | Task 6 inventory cases |
| Reject overflowing shapes before allocation | Task 6 `tensor_shape_overflow`; Task 5 dimension limits |
| Reject invalid context | Task 5 `max_position_embeddings = 0` |
| Digest stable under JSON key reordering | Task 4 canonical tests; Task 6 `reorder_keys` |
| Digest changes for a position change | Task 6 `test_digest_stability_and_sensitivity` |
| Digest changes for a quantization change | Task 6 `test_digest_stability_and_sensitivity` |
| Record validated layouts | Task 8 `layouts.json` |
| Record typed rejection reasons | Task 8 `rejection_matrix.json` |
| Evidence under `artifacts/M1/M1.01/` | Tasks 7–8 |

## Definition of Done

- `ctest -R '^T-M1-01'` selects five tests and all pass on `macos-arm64-debug`.
- `./ci/test-preset.sh macos-arm64-debug` passes with no M0 regression.
- The portable suite passes on Linux ARM64 (PR workflow) or the row is an explicit `NOT_RUN`.
- `ModelSpec::config_digest` equals `digests.config_sha256` and `WeightManifest::inventory_digest` equals `digests.inventory_sha256` for all three locked manifests.
- No MLX or Python header is reachable from `src/model/`, `src/weights/`, or any installed public header.
- `artifacts/M1/M1.01/gate.json` has no required row left `NOT_RUN`; an unavailable optional row (for example Linux ARM64 when no runner is reachable) is marked non-required with the reason.
