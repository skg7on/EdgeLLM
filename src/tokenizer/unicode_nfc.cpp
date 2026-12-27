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

#include "tokenizer/unicode_nfc.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/manifest_parse.hpp"
#include "unicode_nfc_tables.hpp"

namespace edgellm {

using namespace detail;

namespace {

using unicode_data::CombiningClass;
using unicode_data::Composition;
using unicode_data::Decomposition;

const Decomposition *find_decomposition(std::uint32_t code_point) {
  const auto *begin = unicode_data::kDecompositions;
  const auto *end = begin + unicode_data::kDecompositionCount;
  const auto it =
      std::lower_bound(begin, end, code_point,
                       [](const Decomposition &entry, std::uint32_t value) {
                         return entry.code_point < value;
                       });
  if (it == end || it->code_point != code_point) {
    return nullptr;
  }
  return it;
}

std::uint8_t combining_class(std::uint32_t code_point) {
  const auto *begin = unicode_data::kCombiningClasses;
  const auto *end = begin + unicode_data::kCombiningClassCount;
  const auto it =
      std::lower_bound(begin, end, code_point,
                       [](const CombiningClass &entry, std::uint32_t value) {
                         return entry.code_point < value;
                       });
  if (it == end || it->code_point != code_point) {
    return 0;
  }
  return it->value;
}

std::optional<std::uint32_t> compose_pair(std::uint32_t first,
                                          std::uint32_t second) {
  // Hangul composition (Unicode Standard §3.12).
  if (first >= 0x1100 && first <= 0x1112 && second >= 0x1161 &&
      second <= 0x1175) {
    const std::uint32_t l = first - 0x1100;
    const std::uint32_t v = second - 0x1161;
    return 0xAC00 + (l * 21 + v) * 28;
  }
  if (first >= 0xAC00 && first <= 0xD7A3 && (first - 0xAC00) % 28 == 0 &&
      second >= 0x11A8 && second <= 0x11C2) {
    return first + (second - 0x11A7);
  }
  const auto *begin = unicode_data::kCompositions;
  const auto *end = begin + unicode_data::kCompositionCount;
  const auto it =
      std::lower_bound(begin, end, std::pair{first, second},
                       [](const Composition &entry,
                          const std::pair<std::uint32_t, std::uint32_t> &key) {
                         if (entry.first != key.first) {
                           return entry.first < key.first;
                         }
                         return entry.second < key.second;
                       });
  if (it == end || it->first != first || it->second != second) {
    return std::nullopt;
  }
  return it->composite;
}

void decompose_code_point(std::uint32_t code_point,
                          std::vector<std::uint32_t> &out) {
  if (code_point >= 0xAC00 && code_point <= 0xD7A3) {
    const std::uint32_t index = code_point - 0xAC00;
    const std::uint32_t l = 0x1100 + index / 588;
    const std::uint32_t v = 0x1161 + (index % 588) / 28;
    const std::uint32_t t = index % 28;
    out.push_back(l);
    out.push_back(v);
    if (t != 0) {
      out.push_back(0x11A7 + t);
    }
    return;
  }
  if (const Decomposition *entry = find_decomposition(code_point)) {
    for (std::uint32_t index = 0; index < entry->length; ++index) {
      out.push_back(unicode_data::kDecompositionPool[entry->offset + index]);
    }
    return;
  }
  out.push_back(code_point);
}

} // namespace

Result<std::vector<std::uint32_t>> decode_utf8(std::string_view text) {
  std::vector<std::uint32_t> code_points;
  code_points.reserve(text.size());
  std::size_t offset = 0;
  while (offset < text.size()) {
    const auto lead = static_cast<std::uint8_t>(text[offset]);
    std::uint32_t code_point = 0;
    std::size_t extra = 0;
    std::uint32_t minimum = 0;
    if (lead < 0x80) {
      code_points.push_back(lead);
      ++offset;
      continue;
    }
    if ((lead & 0xE0) == 0xC0) {
      code_point = lead & 0x1F;
      extra = 1;
      minimum = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
      code_point = lead & 0x0F;
      extra = 2;
      minimum = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
      code_point = lead & 0x07;
      extra = 3;
      minimum = 0x10000;
    } else {
      return fail<std::vector<std::uint32_t>>(
          invalid("tokenizer: invalid UTF-8"));
    }
    if (offset + extra >= text.size()) {
      return fail<std::vector<std::uint32_t>>(
          invalid("tokenizer: invalid UTF-8"));
    }
    for (std::size_t index = 1; index <= extra; ++index) {
      const auto continuation = static_cast<std::uint8_t>(text[offset + index]);
      if ((continuation & 0xC0) != 0x80) {
        return fail<std::vector<std::uint32_t>>(
            invalid("tokenizer: invalid UTF-8"));
      }
      code_point = (code_point << 6) | (continuation & 0x3F);
    }
    if (code_point < minimum || code_point > 0x10FFFF ||
        (code_point >= 0xD800 && code_point <= 0xDFFF)) {
      return fail<std::vector<std::uint32_t>>(
          invalid("tokenizer: invalid UTF-8"));
    }
    code_points.push_back(code_point);
    offset += extra + 1;
  }
  return ok(std::move(code_points));
}

Result<std::string> encode_utf8(std::vector<std::uint32_t> code_points) {
  std::string out;
  out.reserve(code_points.size());
  for (const std::uint32_t code_point : code_points) {
    if (code_point > 0x10FFFF ||
        (code_point >= 0xD800 && code_point <= 0xDFFF)) {
      return fail<std::string>(invalid("tokenizer: invalid code point"));
    }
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
  return ok(std::move(out));
}

Result<std::string> normalize_nfc(std::string_view utf8) {
  auto decoded = decode_utf8(utf8);
  if (!decoded) {
    return fail<std::string>(decoded.error());
  }
  std::vector<std::uint32_t> decomposed;
  decomposed.reserve(decoded.value().size());
  for (const std::uint32_t code_point : decoded.value()) {
    decompose_code_point(code_point, decomposed);
  }
  std::size_t index = 0;
  while (index < decomposed.size()) {
    if (combining_class(decomposed[index]) == 0) {
      ++index;
      continue;
    }
    const std::size_t run_start = index;
    while (index < decomposed.size() &&
           combining_class(decomposed[index]) != 0) {
      ++index;
    }
    std::stable_sort(decomposed.begin() +
                         static_cast<std::ptrdiff_t>(run_start),
                     decomposed.begin() + static_cast<std::ptrdiff_t>(index),
                     [](std::uint32_t left, std::uint32_t right) {
                       return combining_class(left) < combining_class(right);
                     });
  }

  std::vector<std::uint32_t> composed;
  composed.reserve(decomposed.size());
  std::optional<std::size_t> starter_index;
  std::uint8_t last_cc = 0;
  for (const std::uint32_t code_point : decomposed) {
    const std::uint8_t cc = combining_class(code_point);
    if (starter_index.has_value() && (last_cc == 0 || last_cc < cc)) {
      if (const auto composite =
              compose_pair(composed[starter_index.value()], code_point)) {
        composed[starter_index.value()] = composite.value();
        continue;
      }
    }
    if (cc == 0) {
      starter_index = composed.size();
      last_cc = 0;
    } else {
      last_cc = cc;
    }
    composed.push_back(code_point);
  }
  return encode_utf8(std::move(composed));
}

} // namespace edgellm
