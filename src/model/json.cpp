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

#include "model/json.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace edgellm {
namespace {

Error invalid(std::string message) {
  return Error(StatusCode::invalid_argument, std::move(message));
}

bool valid_utf8(std::string_view text) {
  std::size_t i = 0;
  while (i < text.size()) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::size_t extra = 0;
    std::uint32_t code_point = 0;
    std::uint32_t minimum = 0;
    if (lead < 0x80) {
      ++i;
      continue;
    } else if ((lead & 0xE0) == 0xC0) {
      extra = 1;
      code_point = lead & 0x1F;
      minimum = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
      extra = 2;
      code_point = lead & 0x0F;
      minimum = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
      extra = 3;
      code_point = lead & 0x07;
      minimum = 0x10000;
    } else {
      return false;
    }
    if (i + extra >= text.size()) {
      return false;
    }
    for (std::size_t j = 1; j <= extra; ++j) {
      const auto continuation = static_cast<unsigned char>(text[i + j]);
      if ((continuation & 0xC0) != 0x80) {
        return false;
      }
      code_point = (code_point << 6) | (continuation & 0x3F);
    }
    if (code_point < minimum || code_point > 0x10FFFF ||
        (code_point >= 0xD800 && code_point <= 0xDFFF)) {
      return false;
    }
    i += extra + 1;
  }
  return true;
}

class BoundedSax final : public nlohmann::json_sax<Json> {
public:
  explicit BoundedSax(const Limits &limits) : limits_(limits) {}

  bool null() override { return value(Json(nullptr)); }
  bool boolean(bool val) override { return value(Json(val)); }
  bool number_integer(number_integer_t val) override {
    return value(Json(val));
  }
  bool number_unsigned(number_unsigned_t val) override {
    return value(Json(val));
  }
  bool number_float(number_float_t val, const string_t &) override {
    if (!std::isfinite(val)) {
      return reject("non-finite number is not valid JSON");
    }
    return value(Json(val));
  }
  bool string(string_t &val) override {
    if (!check_string(val)) {
      return false;
    }
    return value(Json(val));
  }
  bool binary(binary_t &) override {
    return reject("binary values are not supported");
  }
  bool start_object(std::size_t) override {
    return start(Json::object(), true);
  }
  bool key(string_t &val) override {
    if (stack_.empty() || !stack_.back().is_object) {
      return reject("object key outside object");
    }
    if (!check_string(val)) {
      return false;
    }
    if (!stack_.back().keys.insert(val).second) {
      return reject("duplicate key \"" + val + "\"");
    }
    stack_.back().pending_key = val;
    stack_.back().has_key = true;
    return true;
  }
  bool end_object() override { return end(); }
  bool start_array(std::size_t) override { return start(Json::array(), false); }
  bool end_array() override { return end(); }
  bool parse_error(std::size_t position, const std::string &,
                   const nlohmann::detail::exception &ex) override {
    return reject("malformed JSON at byte " + std::to_string(position) + ": " +
                  ex.what());
  }

  [[nodiscard]] const Error &error() const { return error_; }

  Result<Json> finish() {
    if (error_.ok() && root_seen_ && stack_.empty()) {
      return ok(std::move(root_));
    }
    if (!error_.ok()) {
      return fail<Json>(error_);
    }
    return fail<Json>(invalid("document has no single root value"));
  }

private:
  struct Frame {
    Json value;
    bool is_object = false;
    std::unordered_set<std::string> keys;
    std::string pending_key;
    bool has_key = false;
  };

  bool reject(std::string message) {
    if (error_.ok()) {
      error_ = invalid(std::move(message));
    }
    return false;
  }

  bool check_string(const std::string &text) {
    if (text.size() > limits_.max_json_string_bytes) {
      return reject("string exceeds max_json_string_bytes");
    }
    if (!valid_utf8(text)) {
      return reject("string is not valid UTF-8");
    }
    return true;
  }

  bool start(Json value, bool is_object) {
    if (stack_.size() >= limits_.max_json_depth) {
      return reject("document exceeds max_json_depth");
    }
    if (++node_count_ > limits_.max_json_nodes) {
      return reject("document exceeds max_json_nodes");
    }
    stack_.push_back(Frame{std::move(value), is_object, {}, {}, false});
    return true;
  }

  bool value(Json value) {
    if (++node_count_ > limits_.max_json_nodes) {
      return reject("document exceeds max_json_nodes");
    }
    return attach(std::move(value));
  }

  // Attaches an already-counted value. end() uses this so a container is not
  // counted twice (once at start, once at end).
  bool attach(Json value) {
    if (stack_.empty()) {
      if (root_seen_) {
        return reject("document has more than one root value");
      }
      root_ = std::move(value);
      root_seen_ = true;
      return true;
    }
    Frame &top = stack_.back();
    if (top.is_object) {
      if (!top.has_key) {
        return reject("object value without a key");
      }
      top.value[top.pending_key] = std::move(value);
      top.pending_key.clear();
      top.has_key = false;
    } else {
      top.value.push_back(std::move(value));
    }
    return true;
  }

  bool end() {
    if (stack_.empty()) {
      return reject("unbalanced object or array");
    }
    Frame frame = std::move(stack_.back());
    stack_.pop_back();
    if (frame.is_object && frame.has_key) {
      return reject("object has a key without a value");
    }
    return attach(std::move(frame.value));
  }

  const Limits &limits_;
  std::vector<Frame> stack_;
  Json root_;
  bool root_seen_ = false;
  std::uint64_t node_count_ = 0;
  Error error_;
};

} // namespace

Result<Json> parse_bounded_json(std::string_view text, const Limits &limits) {
  if (text.size() > limits.max_manifest_bytes) {
    return fail<Json>(Error(StatusCode::resource_exhausted,
                            "manifest exceeds max_manifest_bytes"));
  }
  const std::string input(text);
  BoundedSax sax(limits);
  const bool parsed = Json::sax_parse(input, &sax);
  if (!parsed) {
    return fail<Json>(sax.error());
  }
  return sax.finish();
}

} // namespace edgellm
