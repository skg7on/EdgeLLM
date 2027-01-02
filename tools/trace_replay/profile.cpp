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

#include "trace_replay/profile.hpp"

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "model/canonical_json.hpp"
#include "model/checked_arith.hpp"
#include "model/sha256.hpp"

namespace edgellm::replay {
namespace {

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

template <std::size_t N>
Result<void> expect_exact_keys(const Json &object,
                               const std::array<std::string_view, N> &allowed,
                               const std::string &path) {
  if (!object.is_object()) {
    return fail<void>(invalid(path + ": expected an object"));
  }
  for (const auto &[key, value] : object.items()) {
    (void)value;
    bool known = false;
    for (const std::string_view candidate : allowed) {
      if (key == candidate) {
        known = true;
        break;
      }
    }
    if (!known) {
      return fail<void>(invalid(path + ": unknown field " + key));
    }
  }
  return ok();
}

[[nodiscard]] Result<std::uint64_t>
read_u64(const Json &object, std::string_view name, const std::string &path) {
  const auto it = object.find(std::string(name));
  if (it == object.end()) {
    return fail<std::uint64_t>(
        invalid(path + "." + std::string(name) + ": missing field"));
  }
  if (it->is_number_unsigned()) {
    return ok(it->get<std::uint64_t>());
  }
  if (it->is_number_integer()) {
    const auto value = it->get<std::int64_t>();
    if (value >= 0) {
      return ok(static_cast<std::uint64_t>(value));
    }
  }
  return fail<std::uint64_t>(
      invalid(path + "." + std::string(name) + ": expected an exact integer"));
}

[[nodiscard]] Result<std::uint32_t>
read_u32(const Json &object, std::string_view name, const std::string &path) {
  auto value = read_u64(object, name, path);
  if (!value) {
    return fail<std::uint32_t>(value.error());
  }
  if (value.value() > std::numeric_limits<std::uint32_t>::max()) {
    return fail<std::uint32_t>(
        invalid(path + "." + std::string(name) + ": exceeds 32 bits"));
  }
  return ok(static_cast<std::uint32_t>(value.value()));
}

} // namespace

Result<Profile> Profile::from(const Json &document) {
  if (auto keys =
          expect_exact_keys(document,
                            std::array<std::string_view, 7>{
                                "schema", "profile_version", "engine", "costs",
                                "memory", "generator", "stress"},
                            "profile");
      !keys) {
    return fail<Profile>(keys.error());
  }
  if (!document.contains("engine") || !document.contains("costs") ||
      !document.contains("memory") || !document.contains("generator")) {
    return fail<Profile>(
        invalid("profile: missing engine, costs, memory or generator section"));
  }
  Profile profile;
  auto schema = read_u64(document, "schema", "profile");
  if (!schema) {
    return fail<Profile>(schema.error());
  }
  auto version = read_u64(document, "profile_version", "profile");
  if (!version) {
    return fail<Profile>(version.error());
  }
  if (schema.value() != 1 || version.value() != 1) {
    return fail<Profile>(invalid("profile: unknown schema or version"));
  }
  profile.schema = 1;
  profile.profile_version = 1;

  const Json &engine = document.at("engine");
  if (auto keys = expect_exact_keys(
          engine,
          std::array<std::string_view, 12>{
              "slots", "ingress_count", "ingress_bytes", "mailbox_tokens",
              "max_prompt_tokens", "max_prompt_bytes", "max_new_tokens",
              "context", "query_limit", "vocab_size", "sampling", "seed"},
          "profile.engine");
      !keys) {
    return fail<Profile>(keys.error());
  }
  const auto read_engine_u32 = [&](std::string_view name,
                                   std::uint32_t &out) -> Result<void> {
    auto value = read_u32(engine, name, "profile.engine");
    if (!value) {
      return fail<void>(value.error());
    }
    out = value.value();
    return ok();
  };
  if (auto status = read_engine_u32("slots", profile.slots); !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_engine_u32("ingress_count", profile.ingress_count);
      !status) {
    return fail<Profile>(status.error());
  }
  {
    auto value = read_u64(engine, "ingress_bytes", "profile.engine");
    if (!value) {
      return fail<Profile>(value.error());
    }
    profile.ingress_bytes = value.value();
  }
  if (auto status = read_engine_u32("mailbox_tokens", profile.mailbox_tokens);
      !status) {
    return fail<Profile>(status.error());
  }
  if (auto status =
          read_engine_u32("max_prompt_tokens", profile.max_prompt_tokens);
      !status) {
    return fail<Profile>(status.error());
  }
  {
    auto value = read_u64(engine, "max_prompt_bytes", "profile.engine");
    if (!value) {
      return fail<Profile>(value.error());
    }
    profile.max_prompt_bytes = value.value();
  }
  if (auto status = read_engine_u32("max_new_tokens", profile.max_new_tokens);
      !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_engine_u32("context", profile.context); !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_engine_u32("query_limit", profile.query_limit);
      !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_engine_u32("vocab_size", profile.vocab_size);
      !status) {
    return fail<Profile>(status.error());
  }
  {
    const auto sampling = engine.find("sampling");
    if (sampling == engine.end() || !sampling->is_string() ||
        sampling->get<std::string>() != "greedy") {
      return fail<Profile>(
          invalid("profile.engine.sampling: only greedy is supported"));
    }
  }
  {
    auto value = read_u64(engine, "seed", "profile.engine");
    if (!value) {
      return fail<Profile>(value.error());
    }
    profile.seed = value.value();
  }

  const Json &costs = document.at("costs");
  if (auto keys = expect_exact_keys(
          costs,
          std::array<std::string_view, 4>{"base_ns", "per_query_ns",
                                          "per_context_ns", "per_item_ns"},
          "profile.costs");
      !keys) {
    return fail<Profile>(keys.error());
  }
  const auto read_cost = [&](std::string_view name,
                             std::uint64_t &out) -> Result<void> {
    auto value = read_u64(costs, name, "profile.costs");
    if (!value) {
      return fail<void>(value.error());
    }
    out = value.value();
    return ok();
  };
  if (auto status = read_cost("base_ns", profile.costs.base_ns); !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_cost("per_query_ns", profile.costs.per_query_ns);
      !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_cost("per_context_ns", profile.costs.per_context_ns);
      !status) {
    return fail<Profile>(status.error());
  }
  if (auto status = read_cost("per_item_ns", profile.costs.per_item_ns);
      !status) {
    return fail<Profile>(status.error());
  }

  const Json &memory = document.at("memory");
  if (auto keys = expect_exact_keys(
          memory,
          std::array<std::string_view, 3>{"application_bytes", "device_bytes",
                                          "slot_limit"},
          "profile.memory");
      !keys) {
    return fail<Profile>(keys.error());
  }
  {
    auto value = read_u64(memory, "application_bytes", "profile.memory");
    if (!value) {
      return fail<Profile>(value.error());
    }
    profile.application_bytes = value.value();
  }
  {
    auto value = read_u64(memory, "device_bytes", "profile.memory");
    if (!value) {
      return fail<Profile>(value.error());
    }
    profile.device_bytes = value.value();
  }
  {
    auto value = read_u64(memory, "slot_limit", "profile.memory");
    if (!value) {
      return fail<Profile>(value.error());
    }
    profile.slot_limit = value.value();
  }

  // Cross-field consistency. The mock has a fixed 260-token vocabulary and a
  // 64-position context ceiling; executable shapes are bounded by the profile.
  if (profile.slots == 0 || profile.ingress_count == 0 ||
      profile.ingress_bytes == 0 || profile.mailbox_tokens == 0 ||
      profile.max_prompt_tokens == 0 || profile.max_prompt_bytes == 0 ||
      profile.max_new_tokens == 0 || profile.context == 0 ||
      profile.query_limit == 0 || profile.vocab_size == 0) {
    return fail<Profile>(invalid("profile: zero capacity"));
  }
  if (profile.max_prompt_tokens > profile.context ||
      profile.max_new_tokens > profile.context ||
      profile.query_limit > profile.context) {
    return fail<Profile>(invalid("profile: shape exceeds context"));
  }
  if (profile.context > mock::kMaxContext) {
    return fail<Profile>(invalid("profile: context exceeds mock ceiling"));
  }
  if (profile.vocab_size != mock::kVocabSize) {
    return fail<Profile>(invalid("profile: mock vocabulary must be 260"));
  }
  {
    auto minimum_prompt_bytes = detail::checked_mul(
        profile.max_prompt_tokens, sizeof(TokenId), "profile: prompt bytes");
    if (!minimum_prompt_bytes) {
      return fail<Profile>(minimum_prompt_bytes.error());
    }
    if (profile.max_prompt_bytes < minimum_prompt_bytes.value()) {
      return fail<Profile>(
          invalid("profile: max prompt bytes below token capacity"));
    }
  }
  if (profile.application_bytes == 0 || profile.device_bytes == 0 ||
      profile.slot_limit < profile.slots) {
    return fail<Profile>(invalid("profile: invalid memory limits"));
  }

  const Json &generator = document.at("generator");
  if (auto keys = expect_exact_keys(
          generator,
          std::array<std::string_view, 4>{
              "version", "seeds", "actions_per_seed", "nightly_actions"},
          "profile.generator");
      !keys) {
    return fail<Profile>(keys.error());
  }
  {
    auto version = read_u32(generator, "version", "profile.generator");
    if (!version || version.value() != 1) {
      return fail<Profile>(
          invalid("profile.generator: unknown generator version"));
    }
    profile.generator_version = version.value();
  }
  {
    const auto seeds = generator.find("seeds");
    if (seeds == generator.end() || !seeds->is_array() || seeds->empty()) {
      return fail<Profile>(invalid("profile.generator: seeds required"));
    }
    for (const Json &value : *seeds) {
      if (!(value.is_number_unsigned() ||
            (value.is_number_integer() && value.get<std::int64_t>() >= 0))) {
        return fail<Profile>(invalid("profile.generator: bad seed"));
      }
      profile.campaign_seeds.push_back(
          value.is_number_unsigned()
              ? value.get<std::uint64_t>()
              : static_cast<std::uint64_t>(value.get<std::int64_t>()));
    }
  }
  {
    auto actions = read_u64(generator, "actions_per_seed", "profile.generator");
    if (!actions || actions.value() == 0) {
      return fail<Profile>(
          invalid("profile.generator: invalid actions per seed"));
    }
    profile.actions_per_seed = actions.value();
  }
  {
    auto nightly = read_u64(generator, "nightly_actions", "profile.generator");
    if (!nightly ||
        (nightly.value() != 0 && nightly.value() < profile.actions_per_seed)) {
      return fail<Profile>(
          invalid("profile.generator: invalid nightly actions"));
    }
    profile.nightly_actions = nightly.value();
  }
  const Json &stress = document.at("stress");
  if (auto keys =
          expect_exact_keys(stress,
                            std::array<std::string_view, 3>{
                                "application_bytes", "device_bytes", "rounds"},
                            "profile.stress");
      !keys) {
    return fail<Profile>(keys.error());
  }
  {
    auto application = read_u64(stress, "application_bytes", "profile.stress");
    auto device = read_u64(stress, "device_bytes", "profile.stress");
    auto rounds = read_u32(stress, "rounds", "profile.stress");
    if (!application || application.value() == 0 || !device ||
        device.value() == 0 || !rounds || rounds.value() == 0) {
      return fail<Profile>(invalid("profile.stress: invalid limits"));
    }
    profile.stress_application_bytes = application.value();
    profile.stress_device_bytes = device.value();
    profile.stress_rounds = rounds.value();
  }
  profile.digest = sha256_hex(canonical_json(document));
  return ok(std::move(profile));
}

} // namespace edgellm::replay
