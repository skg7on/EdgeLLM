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

// T-M2-06.mlx_load: live MLX snapshot resolution and load-only negotiation.
//
// Consumes an unchanged read-only Qwen2.5-1.5B-Instruct or Qwen3-4B snapshot
// supplied through QWEN25_MODEL_ROOT / QWEN3_MODEL_ROOT. The source names
// <root>/config.json and <root>; the backend resolves the embedded lock by
// content, quotes packed weights + metadata + staged materialized embedding,
// rejects a mismatched identity and a production transaction request with
// unsupported_capability, then succeeds on load-only negotiation (dense plus
// memory reporting, no transactions). The negotiated context is the verified
// 2,048 serving claim, never the 16,384 device envelope. The model root is
// hashed before and after to prove it stayed byte-identical.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>

#include "execution/memory_report.hpp"
#include "model/sha256.hpp"

namespace {

using namespace edgellm;

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

struct ModelCase {
  const char *name;
  const char *env;
  std::uint32_t dtype;
  std::uint32_t hidden_size;
};

constexpr std::uint32_t kVocabSize = 151936;
constexpr std::uint32_t kServingContext = 2048;
constexpr std::uint64_t kMetadataBytes = 64;

constexpr std::array<ModelCase, 2> kCases{{
    {"qwen25", "QWEN25_MODEL_ROOT", ELLM_DTYPE_F16, 1536},
    {"qwen3", "QWEN3_MODEL_ROOT", ELLM_DTYPE_BF16, 2560},
}};

Result<std::string> hash_tree(const std::string &root) {
  namespace fs = std::filesystem;
  std::error_code error;
  if (!fs::is_directory(root, error) || error) {
    return fail<std::string>(
        Error(StatusCode::io_error, "model root is not a directory"));
  }
  std::vector<fs::path> files;
  fs::recursive_directory_iterator iterator(root, error);
  const fs::recursive_directory_iterator end;
  for (; !error && iterator != end; iterator.increment(error)) {
    if (iterator->is_regular_file(error)) {
      files.push_back(iterator->path());
    }
  }
  if (error) {
    return fail<std::string>(
        Error(StatusCode::io_error, "cannot enumerate model root"));
  }
  std::sort(files.begin(), files.end());
  Sha256 hasher;
  for (const fs::path &path : files) {
    const std::string relative = fs::relative(path, root).generic_string();
    hasher.update(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t *>(relative.data()),
        relative.size()));
    std::ifstream input(path, std::ios::binary);
    if (!input) {
      return fail<std::string>(
          Error(StatusCode::io_error, "cannot open snapshot file"));
    }
    std::array<std::uint8_t, 64 * 1024> buffer{};
    while (input) {
      input.read(reinterpret_cast<char *>(buffer.data()),
                 static_cast<std::streamsize>(buffer.size()));
      const std::streamsize count = input.gcount();
      if (count > 0) {
        hasher.update(std::span<const std::uint8_t>(
            buffer.data(), static_cast<std::size_t>(count)));
      }
    }
  }
  return ok(hex_encode(hasher.finish()));
}

Result<MemoryEstimate> quote_model(const ProbedDevice &probed,
                                   const ModelSource &source) {
  ellm_model_source abi_source = source.to_abi();
  ellm_memory_estimate estimate{};
  estimate.header.abi_version = ELLM_ABI_VERSION;
  estimate.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  ellm_memory_report_desc report{};
  report.base.header.abi_version = ELLM_ABI_VERSION;
  report.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  report.base.device = probed.device();
  report.base.telemetry_out = nullptr;
  report.tag = ELLM_MEMORY_REPORT_QUOTE_LOAD;
  report.reserved = 0;
  report.source = &abi_source;
  report.estimate_out = &estimate;
  const ellm_status status = probed.api().telemetry(&report.base);
  if (status != ELLM_STATUS_OK) {
    return fail<MemoryEstimate>(
        Error(to_status_code(status), "load quote telemetry failed"));
  }
  auto parsed = MemoryReport::from(report);
  if (!parsed) {
    return fail<MemoryEstimate>(parsed.error());
  }
  return ok(parsed.value().quote());
}

Result<std::vector<MemoryReport::Change>>
load_changes(const BackendSession &session) {
  ellm_handle device = session.device();
  std::uint64_t count = 0;
  ellm_memory_report_desc report{};
  report.base.header.abi_version = ELLM_ABI_VERSION;
  report.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  report.base.device = device;
  report.base.telemetry_out = nullptr;
  report.tag = ELLM_MEMORY_REPORT_CHANGES;
  report.reserved = 0;
  report.acknowledged_serial = 0;
  report.changes = nullptr;
  report.change_capacity = 0;
  report.change_count_out = &count;
  const ellm_status preflight = session.domain().api().telemetry(&report.base);
  CHECK(preflight == ELLM_STATUS_RESOURCE_EXHAUSTED);
  CHECK(count > 0 && count <= MemoryReport::kMaxChanges);
  if (count == 0 || count > MemoryReport::kMaxChanges) {
    return fail<std::vector<MemoryReport::Change>>(
        Error(StatusCode::internal_invariant, "invalid change count"));
  }
  std::vector<ellm_memory_change> raw(count);
  report.changes = raw.data();
  report.change_capacity = raw.size();
  report.change_count_out = &count;
  const ellm_status status = session.domain().api().telemetry(&report.base);
  if (status != ELLM_STATUS_OK) {
    return fail<std::vector<MemoryReport::Change>>(
        Error(to_status_code(status), "changes telemetry failed"));
  }
  if (count > raw.size()) {
    return fail<std::vector<MemoryReport::Change>>(
        Error(StatusCode::internal_invariant, "change count grew"));
  }
  auto parsed = MemoryReport::from(report);
  if (!parsed) {
    return fail<std::vector<MemoryReport::Change>>(parsed.error());
  }
  std::vector<MemoryReport::Change> changes;
  changes.reserve(parsed.value().changes().size());
  for (const MemoryReport::Change &change : parsed.value().changes()) {
    changes.push_back(change);
  }
  return ok(std::move(changes));
}

ProfileRequest load_only_request(std::uint32_t dtype) {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = dtype;
  request.page_span = 0;
  request.batch = 1;
  request.query = kServingContext;
  request.context = kServingContext;
  request.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT;
  return request;
}

void verify_model(const ModelCase &model, const std::string &root) {
  std::fprintf(stderr, "T-M2-06.mlx_load: checking %s\n", model.name);
  const auto before = hash_tree(root);
  CHECK(before.has_value());

  BackendRegistry registry;
  CHECK(register_builtins(registry).has_value());
  const auto mlx = registry.find("mlx");
  CHECK(mlx.has_value());
  if (!mlx.has_value()) {
    return;
  }

  auto source = ModelSource::from_paths(root + "/config.json", root);
  CHECK(source.has_value());
  if (!source.has_value()) {
    return;
  }
  auto mismatched =
      ModelSource::from_paths(root + "/config.json", root + "/weights");
  CHECK(mismatched.has_value());

  // A mismatched quote identity fails closed before quoting any bytes.
  if (mismatched.has_value()) {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (probed.has_value()) {
      auto rejected = quote_model(probed.value(), mismatched.value());
      CHECK(!rejected.has_value());
    }
  }

  // Quote the verified snapshot: packed weights + metadata + retained
  // materialized embedding, with a bounded staging peak.
  MemoryEstimate quote{};
  {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (!probed.has_value()) {
      return;
    }
    auto quoted = quote_model(probed.value(), source.value());
    CHECK(quoted.has_value());
    if (!quoted.has_value()) {
      return;
    }
    quote = quoted.value();
    CHECK(quote.extra_resident_bytes > 0);
    CHECK(quote.extra_peak_temp_bytes > 0);
    CHECK(quote.required_free_slots == 0 && quote.confidence_margin == 0);
  }

  const ProfileRequest load_only = load_only_request(model.dtype);
  const std::array<ProfileRequest, 1> load_choices{load_only};

  // A mismatched load identity fails closed with no published handle.
  if (mismatched.has_value()) {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (probed.has_value()) {
      auto rejected = std::move(probed.value())
                          .load(mismatched.value(),
                                std::span<const ProfileRequest>(
                                    load_choices.data(), load_choices.size()));
      CHECK(!rejected.has_value());
    }
  }

  // Production generation still requires the transaction capability, which the
  // Task 5 Qwen row deliberately withholds.
  {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (probed.has_value()) {
      ProfileRequest production = load_only;
      production.required_features = ELLM_FEATURE_DENSE |
                                     ELLM_FEATURE_TRANSACTION |
                                     ELLM_FEATURE_MEMORY_REPORT;
      const std::array<ProfileRequest, 1> production_choices{production};
      auto rejected =
          std::move(probed.value())
              .load(source.value(),
                    std::span<const ProfileRequest>(production_choices.data(),
                                                    production_choices.size()));
      CHECK(!rejected.has_value());
      if (!rejected.has_value()) {
        CHECK(rejected.error().code() == StatusCode::unsupported_capability);
      }
    }
  }

  // Fresh successful load-only negotiation after the rejected attempts.
  {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (!probed.has_value()) {
      return;
    }
    auto loaded = std::move(probed.value())
                      .load(source.value(),
                            std::span<const ProfileRequest>(
                                load_choices.data(), load_choices.size()));
    CHECK(loaded.has_value());
    if (!loaded.has_value()) {
      return;
    }
    BackendSession session = std::move(loaded).value();
    const ellm_profile_row &actual = session.profile().actual;
    CHECK(actual.caps.max_context == kServingContext);
    CHECK(actual.caps.max_query == kServingContext);
    CHECK(actual.caps.max_context != 16384);
    CHECK(actual.caps.max_batch == 1);
    CHECK(actual.caps.dtype == model.dtype);
    CHECK(actual.vocab_size == kVocabSize);
    CHECK((actual.caps.feature_flags & ELLM_FEATURE_DENSE) != 0);
    CHECK((actual.caps.feature_flags & ELLM_FEATURE_MEMORY_REPORT) != 0);
    CHECK((actual.caps.feature_flags & ELLM_FEATURE_TRANSACTION) == 0);

    auto changes = load_changes(session);
    CHECK(changes.has_value());
    if (changes.has_value()) {
      const std::uint64_t expected_embedding =
          static_cast<std::uint64_t>(kVocabSize) * model.hidden_size * 2u;
      std::uint64_t total = 0;
      std::uint64_t weights_bytes = 0;
      std::uint64_t host_bytes = 0;
      int weights_count = 0;
      int host_count = 0;
      bool saw_embedding = false;
      for (const MemoryReport::Change &change : changes.value()) {
        if (change.kind != ELLM_MEMORY_CHANGE_ALLOCATION) {
          continue;
        }
        total += change.capacity_bytes;
        if (change.cls == AllocationClass::weights) {
          ++weights_count;
          weights_bytes += change.capacity_bytes;
          if (change.capacity_bytes == expected_embedding) {
            saw_embedding = true;
          }
        } else if (change.cls == AllocationClass::host) {
          ++host_count;
          host_bytes += change.capacity_bytes;
        }
      }
      CHECK(total == quote.extra_resident_bytes);
      CHECK(weights_count == 2);
      CHECK(saw_embedding);
      CHECK(weights_bytes == total - host_bytes);
      CHECK(host_count == 1 && host_bytes == kMetadataBytes);
    }
    CHECK(session.close().has_value());
  }

  const auto after = hash_tree(root);
  CHECK(after.has_value());
  CHECK(before.has_value() && after.has_value() &&
        before.value() == after.value());
}

} // namespace

int main() {
  bool any = false;
  for (const ModelCase &model : kCases) {
    const char *root = std::getenv(model.env);
    if (root == nullptr || *root == '\0') {
      std::fprintf(stderr, "T-M2-06.mlx_load: %s=%s NOT_RUN (env unset)\n",
                   model.name, model.env);
      continue;
    }
    any = true;
    verify_model(model, root);
  }
  if (!any) {
    std::fprintf(stderr,
                 "T-M2-06.mlx_load: NOT_RUN (no verified Qwen snapshot env)\n");
    return 77;
  }
  if (failures != 0) {
    std::fprintf(stderr, "T-M2-06.mlx_load: %d failures\n", failures);
    return 1;
  }
  std::printf("T-M2-06.mlx_load: pass\n");
  return 0;
}
