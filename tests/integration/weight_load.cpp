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

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <mlx/mlx.h>

#include <edgellm/types.hpp>

#include "model/spec.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"
#include "weights.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"
#include "weights/weight_manifest.hpp"

namespace {

namespace fs = std::filesystem;

using edgellm::LocalBudget;
using edgellm::MemoryEstimate;
using edgellm::MlxWeights;
using edgellm::ReaderLimits;
using edgellm::StatusCode;
using edgellm::ValidatedCheckpoint;
using edgellm::WeightManifest;

constexpr const char *kShardA = "model-00001-of-00002.safetensors";

WeightManifest load_manifest() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/m1-02/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, {});
  CHECK(spec.has_value());
  auto index = edgellm::parse_tensor_index(manifest_json, {});
  CHECK(index.has_value());
  if (!spec || !index) {
    return WeightManifest{};
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  CHECK(manifest.has_value());
  return manifest.has_value() ? std::move(manifest.value()) : WeightManifest{};
}

ValidatedCheckpoint open_fixture() {
  const WeightManifest manifest = load_manifest();
  edgellm::ModelRoot root{edgellm::test::source_path("fixtures/m1-02")};
  auto checkpoint = edgellm::open_checkpoint(root, manifest, ReaderLimits{});
  CHECK(checkpoint.has_value());
  return checkpoint.has_value() ? std::move(checkpoint.value())
                                : ValidatedCheckpoint{};
}

void test_load_and_tied_alias() {
  const ValidatedCheckpoint checkpoint = open_fixture();
  if (checkpoint.ranges.empty()) {
    return;
  }
  LocalBudget budget(8u << 20); // 8 MiB, comfortably above the fixture
  auto weights = edgellm::load_weights(checkpoint, budget);
  CHECK(weights.has_value());
  if (!weights) {
    return;
  }

  CHECK(weights.value().size() == 54);
  CHECK(MlxWeights::live_models() == 1);

  const mlx::core::array *embed =
      weights.value().find("model.embed_tokens.weight");
  CHECK(embed != nullptr);
  if (embed != nullptr) {
    CHECK(embed->dtype() == mlx::core::uint32);
    const auto &shape = embed->shape();
    CHECK(shape.size() == 2);
    CHECK(shape[0] == 260);
    CHECK(shape[1] == 4);
  }

  // Tied output resolves to the same storage, charged once.
  const mlx::core::array *lm_head = weights.value().find("lm_head.weight");
  CHECK(lm_head == embed);
  CHECK(lm_head != nullptr);
}

void test_load_unaligned_shard() {
  std::string temp_path =
      (fs::temp_directory_path() / "edgellm-unaligned-XXXXXX").string();
  const auto remove_directory = [](const char *path) {
    std::error_code ec;
    fs::remove_all(path, ec);
  };
  const std::unique_ptr<char, decltype(remove_directory)> temp(
      ::mkdtemp(temp_path.data()), remove_directory);
  CHECK(temp != nullptr);
  if (!temp) {
    return;
  }

  const auto shard_path = fs::path(temp_path) / "unaligned.safetensors";
  std::string header =
      R"({"packed":{"dtype":"U32","shape":[2],"data_offsets":[0,8]}})";
  while (header.size() % alignof(std::uint32_t) != 1) {
    header.push_back(' ');
  }
  const std::array<char, 8> header_len{static_cast<char>(header.size())};
  const std::array<unsigned char, 8> payload{0x67, 0x45, 0x23, 0x01,
                                             0xef, 0xcd, 0xab, 0x89};
  {
    std::ofstream shard(shard_path, std::ios::binary);
    shard.write(header_len.data(), header_len.size());
    shard.write(header.data(), header.size());
    shard.write(reinterpret_cast<const char *>(payload.data()), payload.size());
    shard.close();
    CHECK(shard.good());
    if (!shard) {
      return;
    }
  }

  const ValidatedCheckpoint checkpoint{
      temp_path,
      {{.name = "packed",
        .shard = shard_path.filename().string(),
        .offset = 0,
        .length = payload.size(),
        .dtype = edgellm::DType::uint32,
        .shape = {2},
        .logical_shape = {2}}},
      {},
      {}};
  LocalBudget budget(fs::file_size(shard_path) + payload.size());
  {
    const auto loaded = edgellm::load_weights(checkpoint, budget);
    CHECK(loaded.has_value());
    if (!loaded) {
      return;
    }
    const auto *packed = loaded.value().find("packed");
    CHECK(packed != nullptr && packed->dtype() == mlx::core::uint32 &&
          packed->size() == 2);
    if (packed && packed->dtype() == mlx::core::uint32 && packed->size() == 2) {
      CHECK(packed->data<std::uint32_t>()[0] == 0x01234567u);
      CHECK(packed->data<std::uint32_t>()[1] == 0x89abcdefu);
    }
    CHECK(budget.charged_resident_bytes() == payload.size());
    CHECK(budget.reserved_peak_bytes() == 0);
  }
  CHECK(budget.charged_resident_bytes() == 0);

  // The same checkpoint must fail closed if its shard shrinks after validation.
  fs::resize_file(shard_path, header_len.size() + header.size());
  const auto truncated = edgellm::load_weights(checkpoint, budget);
  CHECK(!truncated && truncated.error().code() == StatusCode::io_error);
  CHECK(budget.charged_resident_bytes() == 0);
  CHECK(budget.reserved_peak_bytes() == 0);
}

void test_injected_second_shard_failure() {
  const ValidatedCheckpoint checkpoint = open_fixture();
  if (checkpoint.ranges.empty()) {
    return;
  }

  const std::uint64_t shard_a_file = fs::file_size(
      edgellm::test::source_path("fixtures/m1-02") + "/" + kShardA);

  // The streaming loader reserves each shard's resident arrays plus its
  // bounded header frame; admitting shard one exactly leaves too little for
  // the second shard's resident arrays and frame.
  LocalBudget budget(shard_a_file);
  auto weights = edgellm::load_weights(checkpoint, budget);
  CHECK(!weights.has_value());
  CHECK(weights.error().code() == StatusCode::resource_exhausted);
  CHECK(MlxWeights::live_models() == 0);
  CHECK(budget.charged_resident_bytes() == 0);
}

void test_load_peak_boundary_and_leaks() {
  const ValidatedCheckpoint checkpoint = open_fixture();
  if (checkpoint.ranges.empty()) {
    return;
  }
  // Measure the combined load peak from the single-request ledger.
  std::uint64_t peak = 0;
  {
    LocalBudget measure(8u << 20);
    auto loaded = edgellm::load_weights(checkpoint, measure);
    CHECK(loaded.has_value());
    if (!loaded) {
      return;
    }
    peak = measure.peak_charge_bytes();
    CHECK(peak > 0);
    CHECK(measure.charged_resident_bytes() > 0);
  }
  CHECK(MlxWeights::live_models() == 0);

  // Exact combined peak succeeds and releases all resident charges after the
  // model is dropped.
  {
    LocalBudget budget(peak);
    {
      auto loaded = edgellm::load_weights(checkpoint, budget);
      CHECK(loaded.has_value());
      if (loaded) {
        CHECK(MlxWeights::live_models() == 1);
        CHECK(budget.peak_charge_bytes() <= peak);
        CHECK(budget.charged_resident_bytes() > 0);
      }
    }
    CHECK(MlxWeights::live_models() == 0);
    CHECK(budget.charged_resident_bytes() == 0);
    CHECK(budget.reserved_peak_bytes() == 0);
  }

  // One byte below the combined peak rejects with no published model, no
  // outstanding resident charge and no held transient peak.
  {
    LocalBudget budget(peak - 1);
    auto loaded = edgellm::load_weights(checkpoint, budget);
    CHECK(!loaded.has_value());
    if (!loaded) {
      CHECK(loaded.error().code() == StatusCode::resource_exhausted);
    }
    CHECK(MlxWeights::live_models() == 0);
    CHECK(budget.charged_resident_bytes() == 0);
    CHECK(budget.reserved_peak_bytes() == 0);
  }

  // Repeated load/unload cycles leak neither live models nor budget charges.
  {
    LocalBudget budget(peak);
    for (int iteration = 0; iteration < 5; ++iteration) {
      auto loaded = edgellm::load_weights(checkpoint, budget);
      CHECK(loaded.has_value());
      if (!loaded) {
        break;
      }
      CHECK(MlxWeights::live_models() == 1);
    }
    CHECK(MlxWeights::live_models() == 0);
    CHECK(budget.charged_resident_bytes() == 0);
    CHECK(budget.reserved_peak_bytes() == 0);
  }
}

void run_cycles(const std::string &out_path) {
  const ValidatedCheckpoint checkpoint = open_fixture();
  if (checkpoint.ranges.empty()) {
    return;
  }

  LocalBudget budget(8u << 20);
  mlx::core::reset_peak_memory();

  std::string json = "{\n  \"iterations\": 20,\n  \"cycles\": [\n";
  for (int i = 0; i < 20; ++i) {
    auto weights = edgellm::load_weights(checkpoint, budget);
    CHECK(weights.has_value());
    if (!weights) {
      continue;
    }
    char entry[256];
    std::snprintf(
        entry, sizeof(entry),
        "    {\"i\": %d, \"charged_live_bytes\": %llu, "
        "\"peak_bytes\": %zu, \"cache_bytes\": %zu}%s\n",
        i, static_cast<unsigned long long>(budget.charged_resident_bytes()),
        mlx::core::get_peak_memory(), mlx::core::get_cache_memory(),
        i == 19 ? "" : ",");
    json += entry;
  }
  json += "  ],\n";

  // Drain: drop the weights (already out of scope), clear the allocator cache.
  mlx::core::synchronize();
  mlx::core::clear_cache();
  const std::size_t post_drain_active = mlx::core::get_active_memory();
  const std::size_t post_drain_cache = mlx::core::get_cache_memory();

  char tail[256];
  std::snprintf(tail, sizeof(tail),
                "  \"post_drain_active_bytes\": %zu,\n"
                "  \"post_drain_cache_bytes\": %zu\n}\n",
                post_drain_active, post_drain_cache);
  json += tail;

  if (!out_path.empty()) {
    std::ofstream output(out_path, std::ios::binary);
    output << json;
  } else {
    std::printf("%s", json.c_str());
  }
}

} // namespace

int main(int argc, char **argv) {
  std::string mode = "all";
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "load" || arg == "cycles" || arg == "all") {
      mode = arg;
    }
  }

  if (mode != "cycles") {
    test_load_and_tied_alias();
    test_load_unaligned_shard();
    test_injected_second_shard_failure();
    test_load_peak_boundary_and_leaks();
  }
  if (mode != "load") {
    run_cycles(out_path);
  }
  return edgellm::test::failures == 0 ? 0 : 1;
}
