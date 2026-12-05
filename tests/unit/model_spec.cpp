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
#include "weights/manifest.hpp"

namespace {

using nlohmann::json;

json schema_fixture() {
  return json::parse(
      edgellm::test::read_file("fixtures/model-spec/schema-gqa.json"));
}

const edgellm::TensorRequirement &requirement(const edgellm::ModelSpec &spec,
                                              const std::string &name) {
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
    const std::string text =
        mutate(base, [](json &m) { m["config"]["num_key_value_heads"] = 4; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("config.num_attention_heads") !=
          std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["config"].erase("head_dim"); });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("config.head_dim") !=
          std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["config"]["architecture"] = "llama"; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.architecture") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["attention_mask"] = "sliding-window";
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.attention_mask") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(base, [](json &m) {
      m["config"]["rope_scaling"] = json::object({{"type", "yarn"}});
    });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.rope_scaling") !=
          std::string::npos);
  }
  {
    const std::string text = mutate(
        base, [](json &m) { m["config"]["max_position_embeddings"] = 0; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("config.max_position_embeddings") !=
          std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["config"]["hidden_size"] = 65537; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::resource_exhausted);
    CHECK(parsed.error().context().find("config.hidden_size") !=
          std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["config"]["qk_norm"] = true; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("config.qk_norm") != std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["quantization"]["mode"] = "gptq"; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("quantization.mode") !=
          std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["quantization"]["bits"] = 3; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::unsupported_capability);
    CHECK(parsed.error().context().find("quantization.bits") !=
          std::string::npos);
  }
  {
    const std::string text =
        mutate(base, [](json &m) { m["quantization"]["group_size"] = 24; });
    const auto parsed = edgellm::parse_model_spec(text, {});
    CHECK(!parsed.has_value());
    CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(parsed.error().context().find("quantization.group_size") !=
          std::string::npos);
  }
}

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
    inventory.erase(
        std::remove_if(inventory.begin(), inventory.end(),
                       [](const json &entry) {
                         return entry["name"] ==
                                "model.layers.0.self_attn.k_proj.biases";
                       }),
        inventory.end());
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("k_proj.biases") !=
          std::string::npos);
  }
  {
    json m = base;
    m["config"]["tie_word_embeddings"] = false;
    m["tied_aliases"] = json::array();
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    CHECK(spec.has_value());
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("lm_head.") != std::string::npos);
  }
  {
    json m = base;
    m["tensor_inventory"].push_back(json{{"dtype", "uint32"},
                                         {"name", "lm_head.weight"},
                                         {"quantized", true},
                                         {"role", "packed_affine_weight"},
                                         {"shape", {100, 8}}});
    const auto spec = edgellm::parse_model_spec(m.dump(), {});
    const auto index = edgellm::parse_tensor_index(m.dump(), {});
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("lm_head.weight") !=
          std::string::npos);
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
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("q_proj.weight") !=
          std::string::npos);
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
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::resource_exhausted);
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
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(!manifest.has_value());
    CHECK(manifest.error().code() == edgellm::StatusCode::invalid_argument);
    CHECK(manifest.error().context().find("q_proj.scales") !=
          std::string::npos);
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
       "sha256:"
       "24e324de44df76dff2ce27091b9510b83e52ba462db72a49d238ba8ff3641ee4",
       "sha256:"
       "027a8a56c930890102e597d1549bee3d9ea343d481942d7de6d42bbdc0301ff1"},
      {"fixtures/manifests/qwen2.5-1.5b-instruct.json",
       "sha256:"
       "cca50755bc93eb073234abf41d2f77cc06a0213b5a8c75c4a288a49b22915f5e",
       "sha256:"
       "afb1bcef241125189d9c076fbe61902ac2d79b439b5b1e8651a03aadd031c5e3"},
      {"fixtures/manifests/qwen3-4b.json",
       "sha256:"
       "3f5b7055cdb6db775321bda13fba7990b00403e86369821bdefd6790500265e3",
       "sha256:"
       "5e92b21ed077b86a24adc67d5942b23203f87d4ce67e30d50f598e3e7cce7941"},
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
    const auto manifest =
        edgellm::validate_inventory(spec.value(), index.value());
    CHECK(manifest.has_value());
    if (!manifest) {
      continue;
    }
    CHECK(manifest.value().inventory_digest ==
          lock["digests"]["inventory_sha256"].get<std::string>());
    CHECK(spec.value().required_tensors.size() == index.value().tensors.size());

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
  CHECK(manifest2.value().inventory_digest !=
        manifest0.value().inventory_digest);
  CHECK(manifest2.value().semantic_digest != manifest0.value().semantic_digest);
}

} // namespace

int main() {
  test_valid_recipe_and_projection_shapes();
  test_config_rejections();
  test_inventory_rejections();
  test_locked_manifest_digests();
  test_digest_stability_and_sensitivity();
  return edgellm::test::failures == 0 ? 0 : 1;
}
