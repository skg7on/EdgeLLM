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

#include "model/canonical_json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace edgellm {
namespace {

void append_u_escape(std::uint32_t code_point, std::string &out) {
  char buffer[32];
  if (code_point <= 0xFFFF) {
    std::snprintf(buffer, sizeof buffer, "\\u%04x", code_point);
    out += buffer;
    return;
  }
  const std::uint32_t adjusted = code_point - 0x10000;
  std::snprintf(buffer, sizeof buffer, "\\u%04x\\u%04x",
                0xD800 + (adjusted >> 10), 0xDC00 + (adjusted & 0x3FF));
  out += buffer;
}

void append_escaped(std::string_view text, std::string &out) {
  out.push_back('"');
  std::size_t i = 0;
  while (i < text.size()) {
    const auto byte = static_cast<unsigned char>(text[i]);
    switch (byte) {
    case '"':
      out += "\\\"";
      ++i;
      break;
    case '\\':
      out += "\\\\";
      ++i;
      break;
    case '\b':
      out += "\\b";
      ++i;
      break;
    case '\f':
      out += "\\f";
      ++i;
      break;
    case '\n':
      out += "\\n";
      ++i;
      break;
    case '\r':
      out += "\\r";
      ++i;
      break;
    case '\t':
      out += "\\t";
      ++i;
      break;
    default:
      if (byte < 0x20 || byte == 0x7F) {
        append_u_escape(byte, out);
        ++i;
      } else if (byte < 0x80) {
        out.push_back(static_cast<char>(byte));
        ++i;
      } else {
        std::uint32_t code_point = 0;
        std::size_t extra = 0;
        if ((byte & 0xE0) == 0xC0) {
          code_point = byte & 0x1F;
          extra = 1;
        } else if ((byte & 0xF0) == 0xE0) {
          code_point = byte & 0x0F;
          extra = 2;
        } else {
          code_point = byte & 0x07;
          extra = 3;
        }
        for (std::size_t j = 1; j <= extra; ++j) {
          code_point = (code_point << 6) |
                       (static_cast<unsigned char>(text[i + j]) & 0x3F);
        }
        append_u_escape(code_point, out);
        i += extra + 1;
      }
      break;
    }
  }
  out.push_back('"');
}

void append_value(const Json &value, std::string &out) {
  switch (value.type()) {
  case Json::value_t::null:
    out += "null";
    break;
  case Json::value_t::boolean:
    out += value.get<bool>() ? "true" : "false";
    break;
  case Json::value_t::number_integer:
    out += std::to_string(value.get<std::int64_t>());
    break;
  case Json::value_t::number_unsigned:
    out += std::to_string(value.get<std::uint64_t>());
    break;
  case Json::value_t::number_float:
    out += python_float_repr(value.get<double>());
    break;
  case Json::value_t::string:
    append_escaped(value.get_ref<const std::string &>(), out);
    break;
  case Json::value_t::array: {
    out.push_back('[');
    bool first = true;
    for (const Json &element : value) {
      if (!first) {
        out.push_back(',');
      }
      first = false;
      append_value(element, out);
    }
    out.push_back(']');
    break;
  }
  case Json::value_t::object: {
    std::vector<std::string> keys;
    keys.reserve(value.size());
    for (auto it = value.begin(); it != value.end(); ++it) {
      keys.push_back(it.key());
    }
    std::sort(keys.begin(), keys.end());
    out.push_back('{');
    bool first = true;
    for (const std::string &key : keys) {
      if (!first) {
        out.push_back(',');
      }
      first = false;
      append_escaped(key, out);
      out.push_back(':');
      append_value(value.at(key), out);
    }
    out.push_back('}');
    break;
  }
  default:
    // Binary and discarded values cannot come from parse_bounded_json. An
    // internal invariant failure must not silently become JSON null.
    std::abort();
  }
}

} // namespace

void append_json_string(std::string_view text, std::string &out) {
  append_escaped(text, out);
}

std::string python_float_repr(double value) {
  if (value == 0.0) {
    return std::signbit(value) ? "-0.0" : "0.0";
  }
  char buffer[64];
  const auto converted = std::to_chars(buffer, buffer + sizeof buffer, value,
                                       std::chars_format::scientific);
  const std::string_view scientific(
      buffer, static_cast<std::size_t>(converted.ptr - buffer));
  bool negative = false;
  std::size_t begin = 0;
  if (scientific.front() == '-') {
    negative = true;
    begin = 1;
  }
  const std::size_t exponent_at = scientific.find('e', begin);
  std::string digits;
  for (std::size_t i = begin; i < exponent_at; ++i) {
    if (scientific[i] != '.') {
      digits.push_back(scientific[i]);
    }
  }
  while (digits.size() > 1 && digits.back() == '0') {
    digits.pop_back();
  }
  int exponent = 0;
  const char *exp_begin = scientific.data() + exponent_at + 1;
  if (*exp_begin == '+') {
    ++exp_begin;
  }
  std::from_chars(exp_begin, scientific.data() + scientific.size(), exponent);

  std::string out;
  if (negative) {
    out.push_back('-');
  }
  if (exponent >= -4 && exponent < 16) {
    if (exponent >= 0) {
      const auto integer_digits = static_cast<std::size_t>(exponent) + 1;
      if (digits.size() <= integer_digits) {
        out += digits;
        out.append(integer_digits - digits.size(), '0');
        out += ".0";
      } else {
        out.append(digits, 0, integer_digits);
        out.push_back('.');
        out.append(digits, integer_digits, std::string::npos);
      }
    } else {
      out += "0.";
      out.append(static_cast<std::size_t>(-exponent - 1), '0');
      out += digits;
    }
  } else {
    out.push_back(digits[0]);
    if (digits.size() > 1) {
      out.push_back('.');
      out.append(digits, 1, std::string::npos);
    }
    out.push_back('e');
    out.push_back(exponent < 0 ? '-' : '+');
    const int magnitude = exponent < 0 ? -exponent : exponent;
    if (magnitude < 10) {
      out.push_back('0');
    }
    out += std::to_string(magnitude);
  }
  return out;
}

std::string canonical_json(const Json &value) {
  std::string out;
  append_value(value, out);
  return out;
}

} // namespace edgellm
