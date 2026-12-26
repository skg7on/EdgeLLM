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

struct AddedToken {
  std::string token;
  TokenId id = -1;
  bool special = false;
};

// A tokenizer policy document, as parsed from a standalone tokenizer.json. The
// `fixtures` member of that document is test-only and is not represented here.
struct TokenizerConfig {
  std::string kind;          // "byte-level"
  std::string normalization; // "none"
  bool byte_fallback = false;
  std::string special_token_matching; // "added-only"
  std::vector<AddedToken> added_tokens;
  std::optional<TokenId> bos;
  std::optional<TokenId> eos;
  std::optional<TokenId> pad;
  std::vector<TokenId> template_prefix_ids;
  std::vector<TokenId> template_suffix_ids;
};

// Parses a standalone tokenizer.json policy document. Bounded: limits cap the
// document and its containers. Field types and token-ID ranges are validated;
// the semantic kind/normalization/matching values are validated by
// Tokenizer::from_config, which owns the supported-configuration gate.
Result<TokenizerConfig> parse_tokenizer(std::string_view json_text,
                                        const Limits &limits);

// A byte-level tokenizer. A Tokenizer that exists only supports the verified
// configuration (kind "byte-level", normalization "none", special matching
// "added-only"); anything else is rejected as unsupported_capability.
class Tokenizer {
public:
  static Result<Tokenizer> from_config(TokenizerConfig config);

  const TokenizerConfig &config() const noexcept { return config_; }
  std::optional<TokenId> bos_id() const noexcept { return config_.bos; }
  std::optional<TokenId> eos_id() const noexcept { return config_.eos; }

  // Encodes text: at each code-point boundary match the longest added token,
  // otherwise emit the code point's UTF-8 bytes as IDs (byte values 0..255).
  Result<std::vector<TokenId>> encode(std::string_view text) const;

  // prefix_ids + encode(text) + suffix_ids.
  Result<std::vector<TokenId>> apply_template(std::string_view text) const;

  // Byte-level decode: IDs 0..255 carry their byte value; special/added IDs
  // carry no text and return nullopt.
  std::optional<std::uint8_t> byte_token(TokenId id) const noexcept;

  // Whole-piece decode for the shared CLI renderer: byte tokens yield their
  // single byte, special/added tokens carry no text, unknown IDs fail.
  Result<std::string> decode_piece(TokenId id) const;

private:
  explicit Tokenizer(TokenizerConfig config) noexcept;
  TokenizerConfig config_;
};

} // namespace edgellm
