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

#include "tokenizer/qwen.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/file_io.hpp"
#include "model/json.hpp"
#include "model/manifest_parse.hpp"
#include "model/sha256.hpp"
#include "tokenizer/unicode_nfc.hpp"
#include "unicode_nfc_tables.hpp"

namespace edgellm {

using namespace detail;
using namespace unicode_data;

namespace {

namespace fs = std::filesystem;

constexpr std::array<std::string_view, 6> kRequiredTokenizerFiles = {
    "added_tokens.json",       "merges.txt",
    "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json",   "vocab.json",
};

constexpr std::string_view kQwenRegex =
    R"REGEX((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)REGEX";

constexpr std::string_view kQwen25SystemPolicy =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

bool in_ranges(std::uint32_t code_point, const CodePointRange *ranges,
               std::size_t count) {
  std::size_t low = 0;
  std::size_t high = count;
  while (low < high) {
    const std::size_t middle = low + (high - low) / 2;
    if (code_point < ranges[middle].first) {
      high = middle;
    } else if (code_point > ranges[middle].last) {
      low = middle + 1;
    } else {
      return true;
    }
  }
  return false;
}

bool is_letter(std::uint32_t code_point) {
  return in_ranges(code_point, kLetterRanges, kLetterRangeCount);
}

bool is_number(std::uint32_t code_point) {
  return in_ranges(code_point, kNumberRanges, kNumberRangeCount);
}

bool is_whitespace(std::uint32_t code_point) {
  if (code_point >= 0x0009 && code_point <= 0x000D) {
    return true;
  }
  if (code_point == 0x0020 || code_point == 0x0085 || code_point == 0x00A0 ||
      code_point == 0x1680) {
    return true;
  }
  if (code_point >= 0x2000 && code_point <= 0x200A) {
    return true;
  }
  return code_point == 0x2028 || code_point == 0x2029 || code_point == 0x202F ||
         code_point == 0x205F || code_point == 0x3000;
}

struct CodePointSpan {
  std::uint32_t value = 0;
  std::size_t begin = 0;
  std::size_t end = 0;
};

// Decodes already-validated UTF-8 into code points with byte spans.
std::vector<CodePointSpan> decode_spans(std::string_view text) {
  std::vector<CodePointSpan> spans;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const auto lead = static_cast<std::uint8_t>(text[offset]);
    std::size_t length = 1;
    std::uint32_t value = lead;
    if (lead >= 0x80) {
      if ((lead & 0xE0) == 0xC0) {
        length = 2;
        value = lead & 0x1F;
      } else if ((lead & 0xF0) == 0xE0) {
        length = 3;
        value = lead & 0x0F;
      } else {
        length = 4;
        value = lead & 0x07;
      }
      for (std::size_t index = 1; index < length; ++index) {
        value = (value << 6) |
                (static_cast<std::uint8_t>(text[offset + index]) & 0x3F);
      }
    }
    spans.push_back(CodePointSpan{value, offset, offset + length});
    offset += length;
  }
  return spans;
}

bool decode_next_code_point(std::string_view text, std::size_t offset,
                            std::uint32_t &value, std::size_t &length) {
  if (offset >= text.size()) {
    return false;
  }
  const auto lead = static_cast<std::uint8_t>(text[offset]);
  if (lead < 0x80) {
    value = lead;
    length = 1;
    return true;
  }
  if ((lead & 0xE0) == 0xC0) {
    length = 2;
    value = lead & 0x1F;
  } else if ((lead & 0xF0) == 0xE0) {
    length = 3;
    value = lead & 0x0F;
  } else if ((lead & 0xF8) == 0xF0) {
    length = 4;
    value = lead & 0x07;
  } else {
    return false;
  }
  if (offset + length > text.size()) {
    return false;
  }
  for (std::size_t index = 1; index < length; ++index) {
    value =
        (value << 6) | (static_cast<std::uint8_t>(text[offset + index]) & 0x3F);
  }
  return true;
}

bool code_point_before(std::string_view text, std::size_t offset,
                       std::uint32_t &value) {
  if (offset == 0) {
    return false;
  }
  std::size_t begin = offset - 1;
  while (begin > 0 && (static_cast<std::uint8_t>(text[begin]) & 0xC0) == 0x80) {
    --begin;
  }
  std::size_t length = 0;
  return decode_next_code_point(text, begin, value, length) &&
         begin + length == offset;
}

std::string_view trim_right_whitespace(std::string_view text) {
  std::size_t end = text.size();
  while (end > 0) {
    std::size_t begin = end - 1;
    while (begin > 0 &&
           (static_cast<std::uint8_t>(text[begin]) & 0xC0) == 0x80) {
      --begin;
    }
    std::uint32_t value = 0;
    std::size_t length = 0;
    if (!decode_next_code_point(text, begin, value, length) ||
        begin + length != end || !is_whitespace(value)) {
      break;
    }
    end = begin;
  }
  return text.substr(0, end);
}

std::size_t skip_whitespace(std::string_view text, std::size_t offset) {
  while (offset < text.size()) {
    std::uint32_t value = 0;
    std::size_t length = 0;
    if (!decode_next_code_point(text, offset, value, length) ||
        !is_whitespace(value)) {
      break;
    }
    offset += length;
  }
  return offset;
}

bool is_word_character(std::uint32_t value) {
  return is_letter(value) || is_number(value) || value == '_';
}

bool read_bool_field(const Json &object, std::string_view name,
                     const std::string &path, bool default_value) {
  (void)path;
  const Json *value = member(object, name);
  if (value == nullptr) {
    return default_value;
  }
  if (!value->is_boolean()) {
    return default_value;
  }
  return value->get<bool>();
}

bool require_bool(const Json &object, std::string_view name,
                  const std::string &path, bool expected) {
  (void)path;
  const Json *value = member(object, name);
  if (value == nullptr || !value->is_boolean() ||
      value->get<bool>() != expected) {
    return false;
  }
  return true;
}

bool is_byte_level(const Json &object) {
  const Json *type = member(object, "type");
  if (type == nullptr || !type->is_string() ||
      type->get<std::string>() != "ByteLevel") {
    return false;
  }
  return require_bool(object, "add_prefix_space", "byte_level", false) &&
         require_bool(object, "trim_offsets", "byte_level", false) &&
         require_bool(object, "use_regex", "byte_level", false);
}

void build_byte_maps(
    std::array<std::string, 256> &byte_to_glyph,
    std::unordered_map<std::uint32_t, std::uint8_t> &glyph_to_byte) {
  std::array<std::uint32_t, 256> byte_to_cp{};
  std::uint32_t next = 256;
  for (std::uint32_t byte = 0; byte < 256; ++byte) {
    if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
        (byte >= 174 && byte <= 255)) {
      byte_to_cp[byte] = byte;
    } else {
      byte_to_cp[byte] = next++;
    }
    glyph_to_byte.emplace(byte_to_cp[byte], static_cast<std::uint8_t>(byte));
  }
  for (std::uint32_t byte = 0; byte < 256; ++byte) {
    const std::uint32_t code_point = byte_to_cp[byte];
    std::string glyph;
    if (code_point < 0x80) {
      glyph.push_back(static_cast<char>(code_point));
    } else if (code_point < 0x800) {
      glyph.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
      glyph.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else {
      glyph.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
      glyph.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
      glyph.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    }
    byte_to_glyph[byte] = std::move(glyph);
  }
}

std::string merge_key(std::string_view left, std::string_view right) {
  std::string key;
  key.reserve(left.size() + right.size() + 1);
  key.append(left);
  key.push_back('\0');
  key.append(right);
  return key;
}

// Returns the end code-point index of the pinned Qwen regex match beginning at
// `position`, or `position` when no alternative matches.
std::size_t match_qwen_piece(const std::vector<CodePointSpan> &spans,
                             std::size_t position) {
  const std::size_t count = spans.size();
  if (position >= count) {
    return position;
  }
  auto lower_ascii = [](std::uint32_t value) {
    if (value >= 'A' && value <= 'Z') {
      return value + ('a' - 'A');
    }
    return value;
  };
  // Alternative 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (spans[position].value == '\'' && position + 1 < count) {
    const std::uint32_t next = lower_ascii(spans[position + 1].value);
    if (next == 's' || next == 't' || next == 'm' || next == 'd') {
      return position + 2;
    }
    if (position + 2 < count) {
      const std::uint32_t third = lower_ascii(spans[position + 2].value);
      if ((next == 'r' && third == 'e') || (next == 'v' && third == 'e') ||
          (next == 'l' && third == 'l')) {
        return position + 3;
      }
    }
  }
  // Alternative 2: [^\r\n\p{L}\p{N}]?\p{L}+
  if (is_letter(spans[position].value)) {
    std::size_t end = position;
    while (end < count && is_letter(spans[end].value)) {
      ++end;
    }
    return end;
  }
  {
    const std::uint32_t first = spans[position].value;
    const bool qualifies = first != '\r' && first != '\n' &&
                           !is_letter(first) && !is_number(first);
    if (qualifies && position + 1 < count &&
        is_letter(spans[position + 1].value)) {
      std::size_t end = position + 1;
      while (end < count && is_letter(spans[end].value)) {
        ++end;
      }
      return end;
    }
  }
  // Alternative 3: \p{N}
  if (is_number(spans[position].value)) {
    return position + 1;
  }
  // Alternative 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
  auto non_word_non_space = [](std::uint32_t value) {
    return !is_whitespace(value) && !is_letter(value) && !is_number(value);
  };
  {
    std::size_t start = position;
    if (spans[start].value == ' ' && start + 1 < count &&
        non_word_non_space(spans[start + 1].value)) {
      ++start;
    }
    if (start < count && non_word_non_space(spans[start].value)) {
      std::size_t end = start;
      while (end < count && non_word_non_space(spans[end].value)) {
        ++end;
      }
      while (end < count &&
             (spans[end].value == '\r' || spans[end].value == '\n')) {
        ++end;
      }
      return end;
    }
  }
  // Alternatives 5-7 operate on whitespace runs.
  std::size_t run_end = position;
  while (run_end < count && is_whitespace(spans[run_end].value)) {
    ++run_end;
  }
  if (run_end > position) {
    // Alternative 5: \s*[\r\n]+
    std::optional<std::size_t> last_newline;
    for (std::size_t index = position; index < run_end; ++index) {
      if (spans[index].value == '\r' || spans[index].value == '\n') {
        last_newline = index;
      }
    }
    if (last_newline.has_value()) {
      return last_newline.value() + 1;
    }
    // Alternative 6: \s+(?!\S)
    if (run_end == count) {
      return run_end;
    }
    if (run_end - position >= 2) {
      return run_end - 1;
    }
    // Alternative 7: \s+
    return run_end;
  }
  return position;
}

} // namespace

Result<QwenTokenizer> QwenTokenizer::load(const ModelRoot &root,
                                          const LocalRecipe &recipe) {
  if (recipe.tiny) {
    return fail<QwenTokenizer>(unsupported("tokenizer: Qwen recipe required"));
  }
  if (recipe.spec.architecture != Architecture::qwen2 &&
      recipe.spec.architecture != Architecture::qwen3) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unsupported architecture"));
  }
  if (recipe.tokenizer_files.size() != kRequiredTokenizerFiles.size()) {
    return fail<QwenTokenizer>(
        invalid("tokenizer: expected six locked tokenizer files"));
  }
  std::unordered_map<std::string, const ManifestFile *> files;
  for (const ManifestFile &file : recipe.tokenizer_files) {
    if (!safe_relative_file_name(file.path)) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: unsafe locked tokenizer file path"));
    }
    if (!files.emplace(file.path, &file).second) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: duplicate locked tokenizer file " + file.path));
    }
  }
  for (const std::string_view required : kRequiredTokenizerFiles) {
    if (files.find(std::string(required)) == files.end()) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: missing locked file " + std::string(required)));
    }
  }

  std::uint64_t max_file_bytes = 0;
  for (const ManifestFile &file : recipe.tokenizer_files) {
    max_file_bytes = std::max(max_file_bytes, file.bytes);
  }
  Limits tokenizer_limits;
  tokenizer_limits.max_manifest_bytes = std::max<std::uint64_t>(
      tokenizer_limits.max_manifest_bytes, max_file_bytes);
  tokenizer_limits.max_json_nodes =
      std::max<std::uint64_t>(tokenizer_limits.max_json_nodes, max_file_bytes);
  tokenizer_limits.max_json_string_bytes = std::max<std::uint64_t>(
      tokenizer_limits.max_json_string_bytes, max_file_bytes);

  const fs::path root_path(root.path);
  std::string tokenizer_json_text;
  std::string tokenizer_config_text;
  for (const ManifestFile &file : recipe.tokenizer_files) {
    const fs::path path = root_path / file.path;
    auto bytes = read_bounded_file(path, file.bytes, file.path);
    if (!bytes) {
      return fail<QwenTokenizer>(bytes.error());
    }
    if (bytes.value().size() != file.bytes) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: locked file length mismatch for " + file.path));
    }
    const std::string digest = "sha256:" + sha256_hex(bytes.value());
    if (digest != file.sha256) {
      return fail<QwenTokenizer>(unsupported(
          "tokenizer: locked file digest mismatch for " + file.path));
    }
    if (file.path == "tokenizer.json") {
      tokenizer_json_text = std::move(bytes.value());
    } else if (file.path == "tokenizer_config.json") {
      tokenizer_config_text = std::move(bytes.value());
    }
  }

  auto config_document =
      parse_bounded_json(tokenizer_config_text, tokenizer_limits);
  if (!config_document) {
    return fail<QwenTokenizer>(config_document.error());
  }
  const Json &config = config_document.value();
  const Json *template_field = member(config, "chat_template");
  if (template_field == nullptr || !template_field->is_string()) {
    return fail<QwenTokenizer>(
        invalid("tokenizer_config.json: expected a chat_template string"));
  }
  const std::string template_text = template_field->get<std::string>();
  if ("sha256:" + sha256_hex(template_text) != recipe.template_sha256) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unverified template digest"));
  }

  auto tokenizer_document =
      parse_bounded_json(tokenizer_json_text, tokenizer_limits);
  if (!tokenizer_document) {
    return fail<QwenTokenizer>(tokenizer_document.error());
  }
  const Json &json = tokenizer_document.value();
  if (!json.is_object()) {
    return fail<QwenTokenizer>(invalid("tokenizer.json: expected an object"));
  }
  const Json *normalizer = member(json, "normalizer");
  if (normalizer == nullptr || !normalizer->is_object() ||
      !normalizer->contains("type") || !(*normalizer)["type"].is_string() ||
      (*normalizer)["type"].get<std::string>() != "NFC") {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: expected NFC normalization"));
  }
  const Json *pre_tokenizer = member(json, "pre_tokenizer");
  if (pre_tokenizer == nullptr || !pre_tokenizer->is_object() ||
      !pre_tokenizer->contains("type") ||
      !(*pre_tokenizer)["type"].is_string() ||
      (*pre_tokenizer)["type"].get<std::string>() != "Sequence") {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unsupported pre-tokenizer"));
  }
  const Json *pretokenizers = member(*pre_tokenizer, "pretokenizers");
  if (pretokenizers == nullptr || !pretokenizers->is_array() ||
      pretokenizers->size() != 2) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: expected two pre-tokenizers"));
  }
  const Json &split = (*pretokenizers)[0];
  const Json &byte_level = (*pretokenizers)[1];
  const Json *split_type = member(split, "type");
  const Json *split_behavior = member(split, "behavior");
  const Json *split_pattern = member(split, "pattern");
  const Json *regex =
      split_pattern == nullptr ? nullptr : member(*split_pattern, "Regex");
  if (split_type == nullptr || !split_type->is_string() ||
      split_type->get<std::string>() != "Split" || split_behavior == nullptr ||
      !split_behavior->is_string() ||
      split_behavior->get<std::string>() != "Isolated" || regex == nullptr ||
      !regex->is_string() || regex->get<std::string>() != kQwenRegex ||
      !is_byte_level(byte_level)) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unsupported pre-tokenizer configuration"));
  }
  const Json *decoder = member(json, "decoder");
  const Json *post_processor = member(json, "post_processor");
  if (decoder == nullptr || !is_byte_level(*decoder) ||
      post_processor == nullptr || !is_byte_level(*post_processor)) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unsupported decoder configuration"));
  }

  const Json *model = member(json, "model");
  if (model == nullptr || !model->is_object()) {
    return fail<QwenTokenizer>(invalid("tokenizer.json: missing model object"));
  }
  const Json *model_type = member(*model, "type");
  if (model_type == nullptr || !model_type->is_string() ||
      model_type->get<std::string>() != "BPE") {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unsupported model type"));
  }
  const Json *byte_fallback = member(*model, "byte_fallback");
  const Json *ignore_merges = member(*model, "ignore_merges");
  const Json *fuse_unk = member(*model, "fuse_unk");
  const Json *prefix = member(*model, "continuing_subword_prefix");
  const Json *suffix = member(*model, "end_of_word_suffix");
  const Json *unk = member(*model, "unk_token");
  if (byte_fallback == nullptr || !byte_fallback->is_boolean() ||
      byte_fallback->get<bool>() || ignore_merges == nullptr ||
      !ignore_merges->is_boolean() || ignore_merges->get<bool>() ||
      (fuse_unk != nullptr &&
       (!fuse_unk->is_boolean() || fuse_unk->get<bool>())) ||
      prefix == nullptr || !prefix->is_string() ||
      !prefix->get<std::string>().empty() || suffix == nullptr ||
      !suffix->is_string() || !suffix->get<std::string>().empty() ||
      unk == nullptr || !unk->is_null()) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unsupported BPE configuration"));
  }

  const Json *vocab = member(*model, "vocab");
  const Json *merges = member(*model, "merges");
  if (vocab == nullptr || !vocab->is_object() || merges == nullptr ||
      !merges->is_array()) {
    return fail<QwenTokenizer>(
        invalid("tokenizer.json: missing vocab or merges"));
  }
  if ("sha256:" + sha256_hex(canonical_json(*vocab)) != recipe.vocab_sha256) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unverified vocab digest"));
  }
  if ("sha256:" + sha256_hex(canonical_json(*merges)) != recipe.merges_sha256) {
    return fail<QwenTokenizer>(
        unsupported("tokenizer: unverified merges digest"));
  }

  QwenTokenizer tokenizer;
  tokenizer.architecture_ = recipe.spec.architecture;
  tokenizer.ordered_stop_ids_ = recipe.ordered_stop_ids;
  build_byte_maps(tokenizer.byte_to_glyph_, tokenizer.glyph_to_byte_);

  std::unordered_map<TokenId, bool> seen_ids;
  TokenId max_base_id = -1;
  for (auto it = vocab->begin(); it != vocab->end(); ++it) {
    const std::string &token = it.key();
    const Json &value = it.value();
    std::int64_t raw = -1;
    if (value.is_number_unsigned()) {
      const std::uint64_t unsigned_raw = value.get<std::uint64_t>();
      if (unsigned_raw >
          static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max())) {
        return fail<QwenTokenizer>(
            invalid("tokenizer: vocabulary id out of range"));
      }
      raw = static_cast<std::int64_t>(unsigned_raw);
    } else if (value.is_number_integer()) {
      raw = value.get<std::int64_t>();
    } else {
      return fail<QwenTokenizer>(
          invalid("tokenizer: vocabulary id is not an integer"));
    }
    if (raw < 0 || static_cast<std::uint64_t>(raw) >= recipe.spec.vocab_size) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: vocabulary id out of range"));
    }
    const TokenId id = static_cast<TokenId>(raw);
    if (!seen_ids.emplace(id, true).second) {
      return fail<QwenTokenizer>(invalid("tokenizer: duplicate vocabulary id"));
    }
    if (!tokenizer.token_to_id_.emplace(token, id).second) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: duplicate vocabulary token"));
    }
    max_base_id = std::max(max_base_id, id);
  }
  tokenizer.id_to_token_.resize(static_cast<std::size_t>(max_base_id) + 1);
  tokenizer.has_token_.assign(static_cast<std::size_t>(max_base_id) + 1, false);
  for (const auto &[token, id] : tokenizer.token_to_id_) {
    tokenizer.id_to_token_[static_cast<std::size_t>(id)] = token;
    tokenizer.has_token_[static_cast<std::size_t>(id)] = true;
  }

  std::uint32_t rank = 0;
  for (const Json &merge : *merges) {
    std::string left;
    std::string right;
    if (merge.is_string()) {
      const std::string text = merge.get<std::string>();
      const std::size_t space = text.find(' ');
      if (space == std::string::npos || space == 0 ||
          space + 1 >= text.size() ||
          text.find(' ', space + 1) != std::string::npos) {
        return fail<QwenTokenizer>(invalid("tokenizer: malformed merge entry"));
      }
      left = text.substr(0, space);
      right = text.substr(space + 1);
    } else if (merge.is_array() && merge.size() == 2 && merge[0].is_string() &&
               merge[1].is_string()) {
      // Qwen3's tokenizer.json stores merges as [left, right] string pairs.
      left = merge[0].get<std::string>();
      right = merge[1].get<std::string>();
      if (left.empty() || right.empty()) {
        return fail<QwenTokenizer>(invalid("tokenizer: malformed merge entry"));
      }
    } else {
      return fail<QwenTokenizer>(invalid("tokenizer: malformed merge entry"));
    }
    const std::string key = merge_key(left, right);
    if (!tokenizer.merge_ranks_.emplace(key, rank).second) {
      return fail<QwenTokenizer>(invalid("tokenizer: duplicate merge pair"));
    }
    ++rank;
  }

  const Json *added = member(json, "added_tokens");
  if (added == nullptr || !added->is_array()) {
    return fail<QwenTokenizer>(invalid("tokenizer.json: missing added_tokens"));
  }
  for (const Json &entry : *added) {
    if (!entry.is_object()) {
      return fail<QwenTokenizer>(
          invalid("tokenizer.json: added_tokens entry must be an object"));
    }
    AddedToken token;
    auto content = read_string(entry, "content", "added_tokens[].content");
    if (!content || content.value().empty()) {
      return fail<QwenTokenizer>(
          invalid("tokenizer.json: invalid added token content"));
    }
    token.content = content.value();
    const Json *id_value = member(entry, "id");
    if (id_value == nullptr || !id_value->is_number_integer()) {
      return fail<QwenTokenizer>(
          invalid("tokenizer.json: invalid added token id"));
    }
    if (id_value->is_number_unsigned()) {
      const std::uint64_t raw = id_value->get<std::uint64_t>();
      if (raw >
          static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max())) {
        return fail<QwenTokenizer>(
            invalid("tokenizer.json: added token id out of range"));
      }
      token.id = static_cast<TokenId>(raw);
    } else {
      token.id = id_value->get<TokenId>();
    }
    if (token.id < 0 ||
        static_cast<std::uint64_t>(token.id) >= recipe.spec.vocab_size) {
      return fail<QwenTokenizer>(
          invalid("tokenizer.json: added token id out of range"));
    }
    if (!seen_ids.emplace(token.id, true).second) {
      return fail<QwenTokenizer>(invalid("tokenizer.json: duplicate token id"));
    }
    token.special = read_bool_field(entry, "special", "", false);
    token.normalized = read_bool_field(entry, "normalized", "", false);
    token.lstrip = read_bool_field(entry, "lstrip", "", false);
    token.rstrip = read_bool_field(entry, "rstrip", "", false);
    token.single_word = read_bool_field(entry, "single_word", "", false);
    if (!tokenizer.added_token_text_.emplace(token.id, token.content).second) {
      return fail<QwenTokenizer>(
          invalid("tokenizer.json: duplicate added token id"));
    }
    tokenizer.added_tokens_.push_back(std::move(token));
  }
  std::stable_sort(tokenizer.added_tokens_.begin(),
                   tokenizer.added_tokens_.end(),
                   [](const AddedToken &left, const AddedToken &right) {
                     return left.content.size() > right.content.size();
                   });

  if (recipe.spec.special_tokens.eos.has_value() &&
      !tokenizer.added_token_text_.contains(
          recipe.spec.special_tokens.eos.value()) &&
      !tokenizer.has_token_.at(
          static_cast<std::size_t>(recipe.spec.special_tokens.eos.value()))) {
    return fail<QwenTokenizer>(
        invalid("tokenizer: configured EOS id is not in the vocabulary"));
  }
  for (const TokenId stop : tokenizer.ordered_stop_ids_) {
    const bool exists =
        tokenizer.added_token_text_.contains(stop) ||
        (stop >= 0 &&
         static_cast<std::size_t>(stop) < tokenizer.has_token_.size() &&
         tokenizer.has_token_[static_cast<std::size_t>(stop)]);
    if (!exists) {
      return fail<QwenTokenizer>(
          invalid("tokenizer: ordered stop id is not in the vocabulary"));
    }
  }
  return ok(std::move(tokenizer));
}

Result<QwenTokenizer> load_qwen_tokenizer(const ModelRoot &root,
                                          const LocalRecipe &recipe) {
  return QwenTokenizer::load(root, recipe);
}

Result<void> QwenTokenizer::encode_piece(std::string_view piece,
                                         std::vector<TokenId> &ids) const {
  if (piece.empty()) {
    return ok();
  }
  std::vector<std::string> symbols;
  symbols.reserve(piece.size());
  for (const char character : piece) {
    symbols.push_back(byte_to_glyph_[static_cast<std::uint8_t>(character)]);
  }
  while (symbols.size() > 1) {
    std::size_t best_position = std::string::npos;
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
      const auto found =
          merge_ranks_.find(merge_key(symbols[index], symbols[index + 1]));
      if (found != merge_ranks_.end() && found->second < best_rank) {
        best_rank = found->second;
        best_position = index;
      }
    }
    if (best_position == std::string::npos) {
      break;
    }
    symbols[best_position] += symbols[best_position + 1];
    symbols.erase(symbols.begin() +
                  static_cast<std::ptrdiff_t>(best_position + 1));
  }
  for (const std::string &symbol : symbols) {
    const auto found = token_to_id_.find(symbol);
    if (found == token_to_id_.end()) {
      return fail<void>(
          invalid("tokenizer: merged token is absent from the vocabulary"));
    }
    ids.push_back(found->second);
  }
  return ok();
}

std::vector<std::string>
QwenTokenizer::pretokenize(std::string_view text) const {
  const std::vector<CodePointSpan> spans = decode_spans(text);
  std::vector<std::string> pieces;
  std::size_t position = 0;
  while (position < spans.size()) {
    const std::size_t end = match_qwen_piece(spans, position);
    if (end <= position) {
      ++position;
      continue;
    }
    const std::size_t begin_byte = spans[position].begin;
    const std::size_t end_byte = spans[end - 1].end;
    pieces.emplace_back(text.substr(begin_byte, end_byte - begin_byte));
    position = end;
  }
  return pieces;
}

Result<void>
QwenTokenizer::encode_text_segment(std::string_view text,
                                   std::vector<TokenId> &ids) const {
  if (text.empty()) {
    return ok();
  }
  auto normalized = normalize_nfc(text);
  if (!normalized) {
    return fail<void>(normalized.error());
  }
  const std::string &value = normalized.value();
  std::size_t offset = 0;
  std::size_t pending = 0;
  while (offset < value.size()) {
    const AddedToken *match = nullptr;
    for (const AddedToken &token : added_tokens_) {
      if (!token.normalized || token.content.size() > value.size() - offset ||
          value.compare(offset, token.content.size(), token.content) != 0) {
        continue;
      }
      if (token.single_word) {
        std::uint32_t before = 0;
        const bool has_before = code_point_before(value, offset, before);
        std::uint32_t after = 0;
        std::size_t length = 0;
        const bool has_after = decode_next_code_point(
            value, offset + token.content.size(), after, length);
        if ((has_before && is_word_character(before)) ||
            (has_after && is_word_character(after))) {
          continue;
        }
      }
      match = &token;
      break;
    }
    if (match != nullptr) {
      std::string_view chunk =
          std::string_view(value).substr(pending, offset - pending);
      if (match->lstrip) {
        chunk = trim_right_whitespace(chunk);
      }
      for (const std::string &piece : pretokenize(chunk)) {
        if (auto status = encode_piece(piece, ids); !status) {
          return status;
        }
      }
      ids.push_back(match->id);
      offset += match->content.size();
      if (match->rstrip) {
        offset = skip_whitespace(value, offset);
      }
      pending = offset;
      continue;
    }
    std::uint32_t value_cp = 0;
    std::size_t length = 0;
    if (!decode_next_code_point(value, offset, value_cp, length)) {
      return fail<void>(invalid("tokenizer: invalid UTF-8"));
    }
    offset += length;
  }
  std::string_view tail =
      std::string_view(value).substr(pending, value.size() - pending);
  for (const std::string &piece : pretokenize(tail)) {
    if (auto status = encode_piece(piece, ids); !status) {
      return status;
    }
  }
  return ok();
}

Result<std::vector<TokenId>>
QwenTokenizer::encode(std::string_view text) const {
  auto validated = decode_utf8(text);
  if (!validated) {
    return fail<std::vector<TokenId>>(validated.error());
  }
  std::vector<TokenId> ids;
  std::size_t offset = 0;
  std::size_t pending = 0;
  while (offset < text.size()) {
    const AddedToken *match = nullptr;
    for (const AddedToken &token : added_tokens_) {
      if (token.normalized || token.content.size() > text.size() - offset ||
          text.compare(offset, token.content.size(), token.content) != 0) {
        continue;
      }
      if (token.single_word) {
        std::uint32_t before = 0;
        const bool has_before = code_point_before(text, offset, before);
        std::uint32_t after = 0;
        std::size_t length = 0;
        const bool has_after = decode_next_code_point(
            text, offset + token.content.size(), after, length);
        if ((has_before && is_word_character(before)) ||
            (has_after && is_word_character(after))) {
          continue;
        }
      }
      match = &token;
      break;
    }
    if (match != nullptr) {
      std::string_view chunk = text.substr(pending, offset - pending);
      if (match->lstrip) {
        chunk = trim_right_whitespace(chunk);
      }
      if (auto status = encode_text_segment(chunk, ids); !status) {
        return fail<std::vector<TokenId>>(status.error());
      }
      ids.push_back(match->id);
      offset += match->content.size();
      if (match->rstrip) {
        offset = skip_whitespace(text, offset);
      }
      pending = offset;
      continue;
    }
    std::uint32_t value = 0;
    std::size_t length = 0;
    if (!decode_next_code_point(text, offset, value, length)) {
      return fail<std::vector<TokenId>>(invalid("tokenizer: invalid UTF-8"));
    }
    offset += length;
  }
  if (auto status = encode_text_segment(text.substr(pending), ids); !status) {
    return fail<std::vector<TokenId>>(status.error());
  }
  return ok(std::move(ids));
}

Result<std::string> QwenTokenizer::render_user(std::string_view user_text,
                                               bool thinking) const {
  if (architecture_ != Architecture::qwen2 &&
      architecture_ != Architecture::qwen3) {
    return fail<std::string>(
        unsupported("tokenizer: unsupported architecture"));
  }
  if (architecture_ == Architecture::qwen2 && thinking) {
    return fail<std::string>(
        unsupported("tokenizer: Qwen2.5 has no thinking template variant"));
  }
  auto validated = decode_utf8(user_text);
  if (!validated) {
    return fail<std::string>(validated.error());
  }
  std::string rendered;
  rendered.reserve(user_text.size() + 256);
  if (architecture_ == Architecture::qwen3) {
    // Pinned single-user Qwen3 ChatML template with the assistant generation
    // prefix. Thinking off (the default) appends the exact empty thinking
    // block; thinking on stops at the generation prefix. No implicit BOS and
    // no generated-tag stripping are applied.
    rendered += "<|im_start|>user\n";
    rendered.append(user_text);
    rendered += "<|im_end|>\n<|im_start|>assistant\n";
    if (!thinking) {
      rendered += "<think>\n\n</think>\n\n";
    }
    return ok(std::move(rendered));
  }
  rendered += "<|im_start|>system\n";
  rendered.append(kQwen25SystemPolicy);
  rendered += "<|im_end|>\n<|im_start|>user\n";
  rendered.append(user_text);
  rendered += "<|im_end|>\n<|im_start|>assistant\n";
  return ok(std::move(rendered));
}

Result<std::vector<TokenId>>
QwenTokenizer::encode_user(std::string_view user_text, bool thinking) const {
  auto rendered = render_user(user_text, thinking);
  if (!rendered) {
    return fail<std::vector<TokenId>>(rendered.error());
  }
  return encode(rendered.value());
}

namespace {

void append_replacement(std::string &out) { out += "\xEF\xBF\xBD"; }

void append_code_point(std::string &out, std::uint32_t code_point) {
  if (code_point < 0x80) {
    out.push_back(static_cast<char>(code_point));
  } else if (code_point < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else if (code_point < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  }
}

} // namespace

std::string QwenStreamingDetokenizer::consume(std::string_view raw_bytes,
                                              bool final) {
  // Mirror the locked _decode_bytes mapping quirk: the byte-zero glyph maps
  // to raw 0x00 through decode_piece, while the locked streaming decoder
  // UTF-8-encodes that glyph (U+0100, c4 80) instead of appending a NUL byte.
  std::string input;
  input.reserve(pending_.size() + raw_bytes.size() * 2);
  input.append(pending_);
  pending_.clear();
  for (const char character : raw_bytes) {
    if (character == '\0') {
      input.push_back(static_cast<char>(0xC4));
      input.push_back(static_cast<char>(0x80));
    } else {
      input.push_back(character);
    }
  }

  // Equivalent to Python bytes.decode("utf-8", "replace") with maximal-subpart
  // replacement, except a valid incomplete trailing sequence is kept pending
  // until more bytes arrive or finalize() replaces it with U+FFFD.
  std::string out;
  out.reserve(input.size());
  std::size_t index = 0;
  while (index < input.size()) {
    const auto b0 = static_cast<std::uint8_t>(input[index]);
    if (b0 < 0x80) {
      out.push_back(static_cast<char>(b0));
      ++index;
      continue;
    }
    std::size_t length = 0;
    std::uint8_t second_min = 0x80;
    std::uint8_t second_max = 0xBF;
    if (b0 >= 0xC2 && b0 <= 0xDF) {
      length = 2;
    } else if (b0 >= 0xE0 && b0 <= 0xEF) {
      length = 3;
      if (b0 == 0xE0) {
        second_min = 0xA0;
      } else if (b0 == 0xED) {
        second_max = 0x9F;
      }
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
      length = 4;
      if (b0 == 0xF0) {
        second_min = 0x90;
      } else if (b0 == 0xF4) {
        second_max = 0x8F;
      }
    } else {
      append_replacement(out);
      ++index;
      continue;
    }
    if (index + 1 >= input.size()) {
      if (!final) {
        pending_.assign(input.substr(index));
        break;
      }
      append_replacement(out);
      ++index;
      continue;
    }
    const auto b1 = static_cast<std::uint8_t>(input[index + 1]);
    if (b1 < second_min || b1 > second_max) {
      append_replacement(out);
      ++index;
      continue;
    }
    if (length == 2) {
      append_code_point(out, ((b0 & 0x1F) << 6) | (b1 & 0x3F));
      index += 2;
      continue;
    }
    if (index + 2 >= input.size()) {
      if (!final) {
        pending_.assign(input.substr(index));
        break;
      }
      append_replacement(out);
      index += 2;
      continue;
    }
    const auto b2 = static_cast<std::uint8_t>(input[index + 2]);
    if ((b2 & 0xC0) != 0x80) {
      append_replacement(out);
      index += 2;
      continue;
    }
    if (length == 3) {
      append_code_point(out,
                        ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F));
      index += 3;
      continue;
    }
    if (index + 3 >= input.size()) {
      if (!final) {
        pending_.assign(input.substr(index));
        break;
      }
      append_replacement(out);
      index += 3;
      continue;
    }
    const auto b3 = static_cast<std::uint8_t>(input[index + 3]);
    if ((b3 & 0xC0) != 0x80) {
      append_replacement(out);
      index += 3;
      continue;
    }
    append_code_point(out, ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                               ((b2 & 0x3F) << 6) | (b3 & 0x3F));
    index += 4;
  }
  if (final) {
    pending_.clear();
  }
  if (!leading_resolved_ && !out.empty()) {
    leading_resolved_ = true;
    if (out.front() == ' ') {
      out.erase(out.begin());
    }
  }
  return out;
}

std::string QwenStreamingDetokenizer::add_piece(std::string_view raw_bytes) {
  return consume(raw_bytes, false);
}

std::string QwenStreamingDetokenizer::finalize() { return consume({}, true); }

Result<std::string> QwenTokenizer::decode_piece(TokenId token_id) const {
  if (token_id < 0) {
    return fail<std::string>(invalid("tokenizer: invalid token id"));
  }
  const auto added = added_token_text_.find(token_id);
  if (added != added_token_text_.end()) {
    return ok(added->second);
  }
  const auto numeric_id = static_cast<std::size_t>(token_id);
  if (numeric_id >= id_to_token_.size() || !has_token_[numeric_id]) {
    return fail<std::string>(invalid("tokenizer: invalid token id"));
  }
  auto decoded = decode_utf8(id_to_token_[numeric_id]);
  if (!decoded) {
    return fail<std::string>(decoded.error());
  }
  std::string bytes;
  bytes.reserve(decoded.value().size());
  for (const std::uint32_t code_point : decoded.value()) {
    const auto found = glyph_to_byte_.find(code_point);
    if (found == glyph_to_byte_.end()) {
      return fail<std::string>(
          invalid("tokenizer: token contains an undecodable character"));
    }
    bytes.push_back(static_cast<char>(found->second));
  }
  return ok(std::move(bytes));
}

} // namespace edgellm
