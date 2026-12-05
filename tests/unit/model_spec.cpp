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

} // namespace

int main() {
  test_valid_recipe_and_projection_shapes();
  test_config_rejections();
  return edgellm::test::failures == 0 ? 0 : 1;
}
