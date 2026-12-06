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

#include "tokenizer/stream_decoder.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "model/manifest_parse.hpp"

namespace edgellm {

namespace {

using detail::invalid;

// Number of trailing bytes that form an incomplete UTF-8 code point, else 0.
std::size_t incomplete_utf8_suffix_len(std::string_view text) {
  const std::size_t size = text.size();
  if (size == 0) {
    return 0;
  }
  std::size_t continuations = 0;
  while (continuations < size) {
    const std::uint8_t byte =
        static_cast<std::uint8_t>(text[size - 1 - continuations]);
    if ((byte & 0xC0) != 0x80) {
      break;
    }
    ++continuations;
  }
  if (continuations == 0) {
    const std::uint8_t lead = static_cast<std::uint8_t>(text[size - 1]);
    return lead < 0x80 ? 0 : 1; // ASCII is complete; a multi-byte lead is not
  }
  if (continuations >= size) {
    return 0; // orphaned continuation bytes carry no decodable lead
  }
  const std::uint8_t lead =
      static_cast<std::uint8_t>(text[size - 1 - continuations]);
  std::size_t expected = 0;
  if ((lead & 0xE0) == 0xC0) {
    expected = 2;
  } else if ((lead & 0xF0) == 0xE0) {
    expected = 3;
  } else if ((lead & 0xF8) == 0xF0) {
    expected = 4;
  } else {
    return 0; // the preceding byte is not a valid multi-byte lead
  }
  const std::size_t have = continuations + 1;
  return have < expected ? have : 0;
}

// Longest suffix of `text` that is a prefix of some stop string.
std::size_t
longest_stop_prefix_suffix_len(std::string_view text,
                               const std::vector<std::string> &stop_strings) {
  std::size_t best = 0;
  for (const std::string &stop : stop_strings) {
    const std::size_t max_len = std::min(text.size(), stop.size());
    for (std::size_t length = max_len; length > best; --length) {
      if (text.substr(text.size() - length, length) == stop.substr(0, length)) {
        best = length;
        break;
      }
    }
  }
  return best;
}

bool valid_utf8(std::string_view text) {
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::uint8_t lead = static_cast<std::uint8_t>(text[offset]);
    std::size_t length = 0;
    if (lead < 0x80) {
      length = 1;
    } else if ((lead & 0xE0) == 0xC0) {
      length = 2;
    } else if ((lead & 0xF0) == 0xE0) {
      length = 3;
    } else if ((lead & 0xF8) == 0xF0) {
      length = 4;
    } else {
      return false;
    }
    if (offset + length > text.size()) {
      return false;
    }
    for (std::size_t index = 1; index < length; ++index) {
      if ((static_cast<std::uint8_t>(text[offset + index]) & 0xC0) != 0x80) {
        return false;
      }
    }
    offset += length;
  }
  return true;
}

} // namespace

Result<StreamDecoder>
StreamDecoder::create(std::vector<std::string> stop_strings) {
  for (const std::string &stop : stop_strings) {
    if (stop.empty()) {
      return fail<StreamDecoder>(invalid("stream: empty stop string"));
    }
    if (!valid_utf8(stop)) {
      return fail<StreamDecoder>(invalid("stream: stop string is not UTF-8"));
    }
  }
  return ok(StreamDecoder(std::move(stop_strings)));
}

StreamDecoder::StreamDecoder(std::vector<std::string> stop_strings)
    : stop_strings_(std::move(stop_strings)) {}

std::string StreamDecoder::feed(std::string_view bytes) {
  if (matched_stop_) {
    return {};
  }
  buffer_.append(bytes);

  std::size_t match_start = std::string::npos;
  for (const std::string &stop : stop_strings_) {
    const std::size_t position = buffer_.find(stop);
    if (position != std::string::npos &&
        (match_start == std::string::npos || position < match_start)) {
      match_start = position;
    }
  }
  if (match_start != std::string::npos) {
    matched_stop_ = true;
    std::string emitted = buffer_.substr(0, match_start);
    const std::size_t incomplete = incomplete_utf8_suffix_len(emitted);
    if (incomplete > 0) {
      emitted.resize(emitted.size() - incomplete);
    }
    buffer_.clear();
    return emitted;
  }

  const std::size_t keep =
      std::max(incomplete_utf8_suffix_len(buffer_),
               longest_stop_prefix_suffix_len(buffer_, stop_strings_));
  const std::size_t emit_length = buffer_.size() - keep;
  std::string emitted = buffer_.substr(0, emit_length);
  buffer_.erase(0, emit_length);
  return emitted;
}

std::string StreamDecoder::finish() {
  const std::size_t incomplete = incomplete_utf8_suffix_len(buffer_);
  std::string emitted = buffer_.substr(0, buffer_.size() - incomplete);
  buffer_.clear();
  return emitted;
}

} // namespace edgellm
