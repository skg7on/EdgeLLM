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

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/spec.hpp"
#include "test_support.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"
#include "weights/safetensors.hpp"
#include "weights/weight_manifest.hpp"

namespace {

using edgellm::DType;
using edgellm::ReaderLimits;
using edgellm::StatusCode;

std::string zeros(std::size_t count) { return std::string(count, '\0'); }

std::vector<std::uint8_t> make_container(std::string_view header_json,
                                         std::string_view data) {
  std::vector<std::uint8_t> bytes;
  const std::uint64_t header_len = header_json.size();
  for (int i = 0; i < 8; ++i) {
    bytes.push_back(static_cast<std::uint8_t>((header_len >> (8 * i)) & 0xFFu));
  }
  bytes.insert(bytes.end(), header_json.begin(), header_json.end());
  bytes.insert(bytes.end(), data.begin(), data.end());
  return bytes;
}

bool rejected(const edgellm::Result<edgellm::SafetensorsHeader> &header,
              StatusCode code) {
  return !header.has_value() && header.error().code() == code;
}

void test_valid_parse() {
  // F32 [2,3] = 24 bytes, then U32 [4] = 16 bytes.
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
      R"("c":{"dtype":"U32","shape":[4],"data_offsets":[24,40]}})";
  auto header =
      edgellm::parse_safetensors(make_container(header_json, zeros(40)),
                                 "model.safetensors", ReaderLimits{});
  CHECK(header.has_value());
  if (!header) {
    return;
  }
  CHECK(header.value().tensors.size() == 2);
  // Sorted by begin offset, independent of JSON key order.
  CHECK(header.value().tensors[0].name == "w");
  CHECK(header.value().tensors[0].dtype == DType::float32);
  CHECK(header.value().tensors[0].begin == 0);
  CHECK(header.value().tensors[0].end == 24);
  CHECK(header.value().tensors[1].name == "c");
  CHECK(header.value().tensors[1].dtype == DType::uint32);
  CHECK(header.value().tensors[1].begin == 24);
  CHECK(header.value().tensors[1].end == 40);
}

void test_metadata_skipped() {
  const std::string header_json =
      R"({"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[1],)"
      R"("data_offsets":[0,4]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", ReaderLimits{});
  CHECK(header.has_value());
  if (!header) {
    return;
  }
  CHECK(header.value().tensors.size() == 1);
  CHECK(header.value().tensors[0].name == "w");
}

void test_truncated_header() {
  std::vector<std::uint8_t> bytes = {0x01, 0x02, 0x03};
  auto header = edgellm::parse_safetensors(bytes, "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_header_over_cap() {
  ReaderLimits limits;
  limits.max_header_bytes = 16;
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", limits);
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_header_exceeds_file() {
  // Declared header length is 64 but the file only holds 8 + a small header.
  std::vector<std::uint8_t> bytes(16, 0);
  bytes[0] = 64; // header_len = 64 > bytes.size() - 8
  auto header = edgellm::parse_safetensors(bytes, "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_malformed_json_header() {
  const std::string header_json = "{not json";
  auto header = edgellm::parse_safetensors(make_container(header_json, ""), "m",
                                           ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_non_object_header() {
  const std::string header_json = "[1,2,3]";
  auto header = edgellm::parse_safetensors(make_container(header_json, ""), "m",
                                           ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_unsupported_dtype() {
  const std::string header_json =
      R"({"w":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(1)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::unsupported_capability));
}

void test_negative_shape() {
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_missing_offsets() {
  const std::string header_json = R"({"w":{"dtype":"F32","shape":[1]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_out_of_range_offset() {
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,100]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_reversed_offsets() {
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_byte_length_disagrees() {
  // 3 float32 = 12 bytes, but the range claims 4.
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[3],"data_offsets":[0,4]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(4)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_noncontiguous_storage() {
  const std::string header_json =
      R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
      R"("b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(12)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_overlapping_storage() {
  const std::string header_json =
      R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
      R"("b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(12)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_unindexed_trailing_bytes() {
  const std::string header_json =
      R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
  auto header = edgellm::parse_safetensors(
      make_container(header_json, zeros(8)), "m", ReaderLimits{});
  CHECK(rejected(header, StatusCode::invalid_argument));
}

void test_reconcile_conflict() {
  // A physical tensor whose shard disagrees with the manifest binding escapes
  // the model root; reconcile must reject it.
  edgellm::WeightManifest manifest;
  manifest.dense_dtype = DType::float32;
  edgellm::TensorBinding binding;
  binding.name = "model.embed_tokens.weight";
  binding.role = edgellm::TensorRole::packed_affine_weight;
  binding.dtype = DType::uint32;
  binding.shape = {260, 4};
  binding.logical_shape = {260, 32};
  binding.quantized = true;
  binding.shard = "model-00001-of-00002.safetensors";
  manifest.tensors.push_back(std::move(binding));

  edgellm::SafetensorsTensor tensor;
  tensor.name = "model.embed_tokens.weight";
  tensor.dtype = DType::uint32;
  tensor.shape = {260, 4};
  tensor.begin = 0;
  tensor.end = 4160;
  tensor.shard = "../escape.safetensors";

  auto checkpoint = edgellm::reconcile_checkpoint(manifest, {tensor}, "root");
  CHECK(!checkpoint.has_value());
  CHECK(checkpoint.error().code() == StatusCode::invalid_argument);
}

void test_open_checkpoint_fixture() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/m1-02/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, {});
  CHECK(spec.has_value());
  auto index = edgellm::parse_tensor_index(manifest_json, {});
  CHECK(index.has_value());
  if (!spec || !index) {
    return;
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  CHECK(manifest.has_value());
  if (!manifest) {
    return;
  }

  edgellm::ModelRoot root{edgellm::test::source_path("fixtures/m1-02")};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), ReaderLimits{});
  CHECK(checkpoint.has_value());
  if (!checkpoint) {
    return;
  }
  CHECK(checkpoint.value().ranges.size() == 54);
  CHECK(checkpoint.value().tied_aliases.size() == 1);
  CHECK(checkpoint.value().tied_aliases[0].alias == "lm_head.weight");
  bool has_embed = false;
  bool has_lm_head = false;
  for (const edgellm::ValidatedRange &range : checkpoint.value().ranges) {
    if (range.shard.empty() || range.shard.find('/') != std::string::npos ||
        range.shard.find("..") != std::string::npos) {
      CHECK(false);
    }
    has_embed = has_embed || range.name == "model.embed_tokens.weight";
    has_lm_head = has_lm_head || range.name == "lm_head.weight";
  }
  CHECK(has_embed);
  CHECK(!has_lm_head); // tied output is not a separate physical tensor
}

void test_open_checkpoint_bad_hash() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/m1-02/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, {});
  auto index = edgellm::parse_tensor_index(manifest_json, {});
  if (!spec || !index) {
    CHECK(false);
    return;
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  CHECK(manifest.has_value());
  if (!manifest) {
    return;
  }
  // Corrupt the recorded hash of the first shard file.
  manifest.value().files[0].sha256 =
      "sha256:0000000000000000000000000000000000000000000000000000000000000000";
  edgellm::ModelRoot root{edgellm::test::source_path("fixtures/m1-02")};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), ReaderLimits{});
  CHECK(!checkpoint.has_value());
  CHECK(checkpoint.error().code() == StatusCode::invalid_argument);
}

} // namespace

int main() {
  test_valid_parse();
  test_metadata_skipped();
  test_truncated_header();
  test_header_over_cap();
  test_header_exceeds_file();
  test_malformed_json_header();
  test_non_object_header();
  test_unsupported_dtype();
  test_negative_shape();
  test_missing_offsets();
  test_out_of_range_offset();
  test_reversed_offsets();
  test_byte_length_disagrees();
  test_noncontiguous_storage();
  test_overlapping_storage();
  test_unindexed_trailing_bytes();
  test_reconcile_conflict();
  test_open_checkpoint_fixture();
  test_open_checkpoint_bad_hash();
  return edgellm::test::failures == 0 ? 0 : 1;
}
