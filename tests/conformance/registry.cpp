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

// T-M2-02.registry: explicit registration rejects ambiguous descriptors and
// lookup returns an owned value or a typed error. There is no implicit
// fallback to the first registered backend.

#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

#include <edgellm/backend/registry.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDescriptor;
using edgellm::BackendRegistry;
using edgellm::StatusCode;

void test_add_valid_descriptor() {
  BackendRegistry registry;
  const auto added =
      registry.add(BackendDescriptor{.id = "mock", .device = "cpu"});
  CHECK(added.has_value());
  CHECK(registry.all().size() == 1);
  CHECK(registry.all().front().id == "mock");
  CHECK(registry.all().front().device == "cpu");
}

void test_empty_id_rejected() {
  BackendRegistry registry;
  const auto added = registry.add(BackendDescriptor{.id = "", .device = "cpu"});
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::invalid_argument);
  CHECK(registry.all().empty());
}

void test_embedded_nul_rejected() {
  BackendRegistry registry;
  std::string id = "mo";
  id.push_back('\0');
  id += "ck";
  const auto added =
      registry.add(BackendDescriptor{.id = std::move(id), .device = "cpu"});
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::invalid_argument);
  CHECK(registry.all().empty());
}

void test_duplicate_registration_rejected() {
  BackendRegistry registry;
  const auto first = edgellm::register_mock(registry);
  CHECK(first.has_value());

  const auto second = edgellm::register_mock(registry);
  CHECK(!second.has_value());
  CHECK(second.error().code() == StatusCode::invalid_argument);
  CHECK(registry.all().size() == 1);
  CHECK(registry.all().front().id == "mock");
}

void test_ids_are_case_sensitive() {
  BackendRegistry registry;
  CHECK(registry.add(BackendDescriptor{.id = "Mock", .device = "gpu"})
            .has_value());
  CHECK(registry.add(BackendDescriptor{.id = "mock", .device = "cpu"})
            .has_value());
  CHECK(registry.all().size() == 2);

  const auto upper = registry.find("Mock");
  CHECK(upper.has_value());
  CHECK(upper.value().device == "gpu");

  const auto lower = registry.find("mock");
  CHECK(lower.has_value());
  CHECK(lower.value().device == "cpu");
}

void test_find_unknown_is_unsupported() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());

  const auto case_mismatch = registry.find("MOCK");
  CHECK(!case_mismatch.has_value());
  CHECK(case_mismatch.error().code() == StatusCode::unsupported_capability);

  const auto unknown = registry.find("no-such-backend");
  CHECK(!unknown.has_value());
  CHECK(unknown.error().code() == StatusCode::unsupported_capability);
  CHECK(registry.all().size() == 1);
}

void test_find_invalid_id_is_invalid_argument() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());

  const auto empty = registry.find(std::string_view{});
  CHECK(!empty.has_value());
  CHECK(empty.error().code() == StatusCode::invalid_argument);

  const std::string with_nul("mo\0ck", 5);
  const auto embedded_nul = registry.find(with_nul);
  CHECK(!embedded_nul.has_value());
  CHECK(embedded_nul.error().code() == StatusCode::invalid_argument);
}

// The returned descriptor owns its strings: it must stay valid after the
// registry and the temporary ID that produced it are both gone.
void test_find_returns_owned_value() {
  const auto lookup = [] {
    BackendRegistry registry;
    if (!edgellm::register_mock(registry)) {
      std::fprintf(stderr, "FAIL: register_mock failed in scoped lookup\n");
      ++failures;
    }
    return registry.find(std::string("mock"));
  };
  const auto found = lookup();
  CHECK(found.has_value());
  CHECK(found.value().id == "mock");
  CHECK(found.value().device == "cpu");
}

void test_rejected_adds_do_not_grow_registry() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());
  const std::size_t before = registry.all().size();

  CHECK(
      !registry.add(BackendDescriptor{.id = "", .device = "cpu"}).has_value());
  CHECK(!registry.add(BackendDescriptor{.id = "mock", .device = "cpu"})
             .has_value());
  CHECK(registry.all().size() == before);
  CHECK(registry.all().front().id == "mock");
}

} // namespace

int main() {
  test_add_valid_descriptor();
  test_empty_id_rejected();
  test_embedded_nul_rejected();
  test_duplicate_registration_rejected();
  test_ids_are_case_sensitive();
  test_find_unknown_is_unsupported();
  test_find_invalid_id_is_invalid_argument();
  test_find_returns_owned_value();
  test_rejected_adds_do_not_grow_registry();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
