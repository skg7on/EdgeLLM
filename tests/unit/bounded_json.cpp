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

// T-M1-01.json: the manifest reader enforces byte, depth, string and node
// limits and rejects duplicate object keys before any model type is built.

#include <string>

#include "model/json.hpp"
#include "test_support.hpp"

namespace {

edgellm::Limits small_limits() {
  edgellm::Limits limits;
  limits.max_manifest_bytes = 1024;
  limits.max_json_depth = 3;
  // 16 leaves room for the 12-byte "architecture" key used below, so only the
  // deliberately oversized string value in test_string_limit trips the check.
  limits.max_json_string_bytes = 16;
  limits.max_json_nodes = 16;
  return limits;
}

void test_valid_object() {
  auto parsed = edgellm::parse_bounded_json(
      R"({"architecture":"qwen2","layers":28})", small_limits());
  CHECK(parsed.has_value());
  CHECK(parsed.value().is_object());
  CHECK(parsed.value().at("architecture") == "qwen2");
  CHECK(parsed.value().at("layers") == 28);
}

void test_duplicate_key_rejected() {
  auto parsed = edgellm::parse_bounded_json(
      R"({"architecture":"qwen2","architecture":"qwen3"})", small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(parsed.error().context().find("duplicate key") != std::string::npos);
  CHECK(parsed.error().context().find("architecture") != std::string::npos);
}

void test_depth_limit() {
  const std::string at_limit = R"({"a":{"b":{"c":1}}})";
  auto ok = edgellm::parse_bounded_json(at_limit, small_limits());
  CHECK(ok.has_value());

  const std::string over_limit = R"({"a":{"b":{"c":{"d":1}}}})";
  auto bad = edgellm::parse_bounded_json(over_limit, small_limits());
  CHECK(!bad.has_value());
  CHECK(bad.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(bad.error().context().find("depth") != std::string::npos);
}

void test_string_limit() {
  auto parsed = edgellm::parse_bounded_json(R"({"name":"12345678901234567"})",
                                            small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(parsed.error().context().find("string") != std::string::npos);
}

void test_byte_limit() {
  const std::string too_big(2048, ' ');
  auto parsed = edgellm::parse_bounded_json(too_big, small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::resource_exhausted);
  CHECK(parsed.error().context().find("bytes") != std::string::npos);
}

void test_malformed_and_trailing_garbage() {
  auto malformed = edgellm::parse_bounded_json(R"({"a":})", small_limits());
  CHECK(!malformed.has_value());
  CHECK(malformed.error().code() == edgellm::StatusCode::invalid_argument);

  auto trailing =
      edgellm::parse_bounded_json(R"({"a":1} junk)", small_limits());
  CHECK(!trailing.has_value());
  CHECK(trailing.error().code() == edgellm::StatusCode::invalid_argument);
}

void test_invalid_utf8_rejected() {
  std::string text = R"({"name":")";
  text.push_back(static_cast<char>(0xFF));
  text += R"("})";
  auto parsed = edgellm::parse_bounded_json(text, small_limits());
  CHECK(!parsed.has_value());
  CHECK(parsed.error().code() == edgellm::StatusCode::invalid_argument);
}

} // namespace

int main() {
  test_valid_object();
  test_duplicate_key_rejected();
  test_depth_limit();
  test_string_limit();
  test_byte_limit();
  test_malformed_and_trailing_garbage();
  test_invalid_utf8_rejected();
  return edgellm::test::failures == 0 ? 0 : 1;
}
