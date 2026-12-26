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

#include "tokenizer/adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/json.hpp"
#include "model/manifest_parse.hpp"

namespace edgellm {

namespace {

using detail::invalid;
using detail::unsupported;

// Byte length of the UTF-8 code point beginning at text[offset], or 0 when the
// lead byte is not a valid code-point lead.
std::size_t utf8_code_point_len(std::string_view text, std::size_t offset) {
  const std::uint8_t lead = static_cast<std::uint8_t>(text[offset]);
  if (lead < 0x80) {
    return 1;
  }
  if ((lead & 0xE0) == 0xC0) {
    return 2;
  }
  if ((lead & 0xF0) == 0xE0) {
    return 3;
  }
  if ((lead & 0xF8) == 0xF0) {
    return 4;
  }
  return 0;
}

Result<std::optional<TokenId>> read_special_id(const Json &object,
                                               std::string_view name,
                                               const std::string &path) {
  const Json *entry = detail::member(object, name);
  if (entry == nullptr) {
    return ok(std::optional<TokenId>{});
  }
  if (!entry->is_object()) {
    return fail<std::optional<TokenId>>(
        invalid(path + "." + std::string(name) + ": expected an object"));
  }
  const Json *id = detail::member(*entry, "id");
  if (id == nullptr || !id->is_number_integer()) {
    return fail<std::optional<TokenId>>(
        invalid(path + "." + std::string(name) + ".id: expected an integer"));
  }
  return ok(std::optional<TokenId>{id->get<TokenId>()});
}

Result<std::vector<TokenId>> read_id_array(const Json &object,
                                           std::string_view name,
                                           const std::string &path) {
  std::vector<TokenId> ids;
  const Json *array = detail::member(object, name);
  if (array == nullptr) {
    return ok(std::move(ids));
  }
  if (!array->is_array()) {
    return fail<std::vector<TokenId>>(
        invalid(path + "." + std::string(name) + ": expected an array"));
  }
  for (const auto &value : *array) {
    if (!value.is_number_integer()) {
      return fail<std::vector<TokenId>>(
          invalid(path + "." + std::string(name) + "[]: expected an integer"));
    }
    ids.push_back(value.get<TokenId>());
  }
  return ok(std::move(ids));
}

} // namespace

Result<TokenizerConfig> parse_tokenizer(std::string_view json_text,
                                        const Limits &limits) {
  auto parsed = parse_bounded_json(json_text, limits);
  if (!parsed) {
    return fail<TokenizerConfig>(parsed.error());
  }
  const Json &root = parsed.value();

  TokenizerConfig config;
  const std::string path = "tokenizer";

  auto kind = detail::read_string(root, "kind", path);
  if (!kind) {
    return fail<TokenizerConfig>(kind.error());
  }
  config.kind = kind.value();

  auto normalization = detail::read_string(root, "normalization", path);
  if (!normalization) {
    return fail<TokenizerConfig>(normalization.error());
  }
  config.normalization = normalization.value();

  auto matching = detail::read_string(root, "special_token_matching", path);
  if (!matching) {
    return fail<TokenizerConfig>(matching.error());
  }
  config.special_token_matching = matching.value();

  const Json *byte_fallback = detail::member(root, "byte_fallback");
  if (byte_fallback == nullptr || !byte_fallback->is_boolean()) {
    return fail<TokenizerConfig>(
        invalid(path + ".byte_fallback: expected a boolean"));
  }
  config.byte_fallback = byte_fallback->get<bool>();

  const Json *added = detail::member(root, "added_tokens");
  if (added == nullptr || !added->is_array()) {
    return fail<TokenizerConfig>(
        invalid(path + ".added_tokens: expected an array"));
  }
  for (const auto &entry : *added) {
    AddedToken token;
    auto text = detail::read_string(entry, "token", path + ".added_tokens[]");
    if (!text) {
      return fail<TokenizerConfig>(text.error());
    }
    token.token = text.value();
    if (token.token.empty()) {
      return fail<TokenizerConfig>(
          invalid(path + ".added_tokens[]: empty token"));
    }
    const Json *id = detail::member(entry, "id");
    if (id == nullptr || !id->is_number_integer()) {
      return fail<TokenizerConfig>(
          invalid(path + ".added_tokens[].id: expected an integer"));
    }
    token.id = id->get<TokenId>();
    const Json *special = detail::member(entry, "special");
    token.special =
        special != nullptr && special->is_boolean() && special->get<bool>();
    config.added_tokens.push_back(std::move(token));
  }

  const Json *special_tokens = detail::member(root, "special_tokens");
  if (special_tokens != nullptr && special_tokens->is_object()) {
    auto bos =
        read_special_id(*special_tokens, "bos", path + ".special_tokens");
    if (!bos) {
      return fail<TokenizerConfig>(bos.error());
    }
    config.bos = bos.value();

    auto eos =
        read_special_id(*special_tokens, "eos", path + ".special_tokens");
    if (!eos) {
      return fail<TokenizerConfig>(eos.error());
    }
    config.eos = eos.value();

    auto pad =
        read_special_id(*special_tokens, "pad", path + ".special_tokens");
    if (!pad) {
      return fail<TokenizerConfig>(pad.error());
    }
    config.pad = pad.value();
  }

  const Json *template_object = detail::member(root, "template");
  if (template_object != nullptr && template_object->is_object()) {
    auto prefix =
        read_id_array(*template_object, "prefix_ids", path + ".template");
    if (!prefix) {
      return fail<TokenizerConfig>(prefix.error());
    }
    config.template_prefix_ids = prefix.value();

    auto suffix =
        read_id_array(*template_object, "suffix_ids", path + ".template");
    if (!suffix) {
      return fail<TokenizerConfig>(suffix.error());
    }
    config.template_suffix_ids = suffix.value();
  }

  return ok(std::move(config));
}

Tokenizer::Tokenizer(TokenizerConfig config) noexcept
    : config_(std::move(config)) {
  // Longest-first so a scan takes the longest added-token match.
  std::stable_sort(config_.added_tokens.begin(), config_.added_tokens.end(),
                   [](const AddedToken &left, const AddedToken &right) {
                     return left.token.size() > right.token.size();
                   });
}

Result<Tokenizer> Tokenizer::from_config(TokenizerConfig config) {
  if (config.kind != "byte-level") {
    return fail<Tokenizer>(
        unsupported("tokenizer: unsupported kind '" + config.kind + "'"));
  }
  if (config.normalization != "none") {
    return fail<Tokenizer>(unsupported(
        "tokenizer: unsupported normalization '" + config.normalization + "'"));
  }
  if (config.special_token_matching != "added-only") {
    return fail<Tokenizer>(
        unsupported("tokenizer: unsupported special-token matching '" +
                    config.special_token_matching + "'"));
  }
  return ok(Tokenizer(std::move(config)));
}

Result<std::vector<TokenId>> Tokenizer::encode(std::string_view text) const {
  std::vector<TokenId> ids;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const AddedToken *match = nullptr;
    for (const AddedToken &added : config_.added_tokens) {
      if (added.token.size() <= text.size() - offset &&
          text.substr(offset, added.token.size()) == added.token) {
        match = &added;
        break;
      }
    }
    if (match != nullptr) {
      ids.push_back(match->id);
      offset += match->token.size();
      continue;
    }
    const std::size_t length = utf8_code_point_len(text, offset);
    if (length == 0 || offset + length > text.size()) {
      return fail<std::vector<TokenId>>(invalid("tokenizer: invalid UTF-8"));
    }
    for (std::size_t index = 0; index < length; ++index) {
      ids.push_back(static_cast<TokenId>(
          static_cast<std::uint8_t>(text[offset + index])));
    }
    offset += length;
  }
  return ok(std::move(ids));
}

Result<std::vector<TokenId>>
Tokenizer::apply_template(std::string_view text) const {
  auto encoded = encode(text);
  if (!encoded) {
    return encoded;
  }
  std::vector<TokenId> ids;
  ids.reserve(config_.template_prefix_ids.size() + encoded.value().size() +
              config_.template_suffix_ids.size());
  ids.insert(ids.end(), config_.template_prefix_ids.begin(),
             config_.template_prefix_ids.end());
  ids.insert(ids.end(), encoded.value().begin(), encoded.value().end());
  ids.insert(ids.end(), config_.template_suffix_ids.begin(),
             config_.template_suffix_ids.end());
  return ok(std::move(ids));
}

std::optional<std::uint8_t> Tokenizer::byte_token(TokenId id) const noexcept {
  if (id < 0 || id > 255) {
    return std::nullopt;
  }
  return static_cast<std::uint8_t>(id);
}

Result<std::string> Tokenizer::decode_piece(TokenId id) const {
  if (id < 0) {
    return fail<std::string>(invalid("tokenizer: invalid token id"));
  }
  if (id <= 255) {
    return ok(std::string(1, static_cast<char>(id)));
  }
  for (const AddedToken &added : config_.added_tokens) {
    if (added.id == id) {
      return ok(std::string());
    }
  }
  for (const std::optional<TokenId> &special :
       {config_.bos, config_.eos, config_.pad}) {
    if (special.has_value() && special.value() == id) {
      return ok(std::string());
    }
  }
  return fail<std::string>(invalid("tokenizer: invalid token id"));
}

} // namespace edgellm
