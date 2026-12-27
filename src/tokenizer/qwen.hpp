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
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <edgellm/types.hpp>

#include "model/local_recipe.hpp"
#include "model/spec.hpp"
#include "weights/loader.hpp"

namespace edgellm {

// Offline Qwen byte-level BPE tokenizer and pinned Qwen2.5/Qwen3 chat
// templates. Loading verifies all six locked tokenizer files and the
// template/component digests before text encoding; plain token IDs never need
// to construct one.
class QwenTokenizer {
public:
  static Result<QwenTokenizer> load(const ModelRoot &root,
                                    const LocalRecipe &recipe);

  // Encodes raw UTF-8 text without adding BOS/EOS. Added tokens are matched
  // according to their locked normalization/spacing flags; remaining text is
  // NFC-normalized, pretokenized with the pinned Qwen split, byte-mapped and
  // merged with the locked BPE ranks.
  Result<std::vector<TokenId>> encode(std::string_view text) const;

  // Renders one user message with the pinned Qwen2.5 or Qwen3 chat policy and
  // encodes it with no automatic BOS. Qwen3 defaults to thinking off and
  // supports the explicit thinking-on variant; Qwen2.5 rejects `thinking`.
  Result<std::vector<TokenId>> encode_user(std::string_view user_text,
                                           bool thinking = false) const;

  Result<std::string> render_user(std::string_view user_text,
                                  bool thinking = false) const;

  // Decodes one token ID to its whole raw byte sequence. Multi-byte UTF-8
  // characters may be split across tokens; StreamDecoder holds and completes
  // them. Special added tokens return their literal content bytes; the caller
  // suppresses EOS/stop text policy.
  Result<std::string> decode_piece(TokenId token_id) const;

  const std::vector<TokenId> &ordered_stop_ids() const noexcept {
    return ordered_stop_ids_;
  }

private:
  struct AddedToken {
    std::string content;
    TokenId id = -1;
    bool special = false;
    bool normalized = false;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
  };

  QwenTokenizer() = default;

  Result<void> encode_piece(std::string_view piece,
                            std::vector<TokenId> &ids) const;
  Result<void> encode_text_segment(std::string_view text,
                                   std::vector<TokenId> &ids) const;
  std::vector<std::string> pretokenize(std::string_view text) const;

  Architecture architecture_ = Architecture::qwen2;
  std::vector<TokenId> ordered_stop_ids_;
  std::vector<AddedToken> added_tokens_;
  std::unordered_map<TokenId, std::string> added_token_text_;
  std::unordered_map<std::string, TokenId> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::vector<bool> has_token_;
  std::unordered_map<std::string, std::uint32_t> merge_ranks_;
  std::array<std::string, 256> byte_to_glyph_;
  std::unordered_map<std::uint32_t, std::uint8_t> glyph_to_byte_;
};

// Streaming text state matching the final rendered bytes of the locked
// MLX-LM BPEStreamingDetokenizer (Qwen clean_up_tokenization_spaces=false): it
// trims one leading space of the first emitted text and finalizes a trailing
// incomplete sequence as U+FFFD. Bytes are emitted as soon as they can no
// longer change, so at most one incomplete UTF-8 sequence (three raw bytes) is
// pending at a time; deferred standalone spaces and decided replacement
// characters are never buffered. The raw BPE byte mapping stays in
// decode_piece; here a raw NUL byte reproduces the locked detokenizer's
// streaming byte decoder, which UTF-8 encodes the byte-zero glyph (token 188).
class QwenStreamingDetokenizer {
public:
  static constexpr std::size_t kMaxPendingBytes = 3;

  void reset() noexcept {
    pending_.clear();
    leading_resolved_ = false;
  }

  // Consumes one token's whole raw bytes and returns newly emitted safe UTF-8.
  std::string add_piece(std::string_view raw_bytes);

  // Finalizes pending bytes as Python bytes.decode("utf-8", "replace") does.
  std::string finalize();

  [[nodiscard]] std::size_t pending_bytes() const noexcept {
    return pending_.size();
  }

private:
  std::string consume(std::string_view raw_bytes, bool final);
  std::string pending_;
  bool leading_resolved_ = false;
};

Result<QwenTokenizer> load_qwen_tokenizer(const ModelRoot &root,
                                          const LocalRecipe &recipe);

} // namespace edgellm
