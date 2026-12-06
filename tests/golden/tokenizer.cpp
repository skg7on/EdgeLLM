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

// T-M1-06.tokenizer: byte-level tokenizer and template fixture parity.

#include <cstdio>
#include <string>
#include <vector>

#include "model/json.hpp"
#include "tokenizer/adapter.hpp"
#include "tokenizer/stream_decoder.hpp"
#include "test_support.hpp"

using edgellm::Json;
using edgellm::Limits;
using edgellm::StreamDecoder;
using edgellm::Tokenizer;
using edgellm::TokenId;
using edgellm::parse_tokenizer;

namespace {

bool check_ids(const std::vector<TokenId>& actual,
               const std::vector<TokenId>& expected, const char* label) {
  edgellm::test::check(actual == expected, label, __LINE__);
  return actual == expected;
}

} // namespace

int main() {
  const std::string text =
      edgellm::test::read_file("fixtures/tiny-gqa/tokenizer.json");
  const auto config = parse_tokenizer(text, Limits{});
  CHECK(config.has_value());
  if (!config) {
    return 1;
  }
  const auto tokenizer = Tokenizer::from_config(config.value());
  CHECK(tokenizer.has_value());
  if (!tokenizer) {
    return 1;
  }

  const auto document = edgellm::parse_bounded_json(text, Limits{});
  CHECK(document.has_value());
  if (!document) {
    return 1;
  }
  const Json& fixtures = document.value().at("fixtures");

  std::size_t checked = 0;
  for (const auto& fixture : fixtures) {
    const std::string name = fixture.at("name").get<std::string>();
    const std::string input = fixture.at("text").get<std::string>();
    const bool rendered = fixture.at("rendered").get<bool>();
    const auto expected =
        fixture.at("ids").get<std::vector<TokenId>>();

    if (name == "bos_only") {
      // Literal BOS-only empty-prompt policy: config.bos == [256].
      CHECK(tokenizer.value().bos_id().has_value());
      if (tokenizer.value().bos_id()) {
        CHECK(tokenizer.value().bos_id().value() == expected.front());
      }
      ++checked;
      continue;
    }

    const auto actual = rendered ? tokenizer.value().apply_template(input)
                                 : tokenizer.value().encode(input);
    CHECK(actual.has_value());
    if (actual) {
      check_ids(actual.value(), expected, name.c_str());
    }
    ++checked;
  }

  CHECK(checked == 12);

  // Streaming detokenizer: split UTF-8, split stop strings, overlapping stops,
  // held-back stop prefixes, and end-of-stream incomplete-byte handling.
  {
    auto decoder = StreamDecoder::create({}).value();
    CHECK(decoder.feed("\xC3") == "");
    CHECK(decoder.feed("\xA9") == "\xC3\xA9");
    CHECK(decoder.finish() == "");
  }
  {
    auto decoder = StreamDecoder::create({"<|stop|>"}).value();
    CHECK(decoder.feed("hello <|st") == "hello ");
    CHECK(decoder.feed("op|> world") == "");
    CHECK(decoder.matched_stop());
  }
  {
    auto decoder = StreamDecoder::create({"ab", "bc"}).value();
    CHECK(decoder.feed("a") == "");
    CHECK(decoder.feed("b") == "");
    CHECK(decoder.matched_stop());
  }
  {
    auto decoder = StreamDecoder::create({"###"}).value();
    CHECK(decoder.feed("ok#") == "ok");
    CHECK(decoder.buffered() == "#");
    CHECK(decoder.feed("##") == "");
    CHECK(decoder.matched_stop());
  }
  {
    auto decoder = StreamDecoder::create({}).value();
    CHECK(decoder.feed("a\xC3") == "a");
    CHECK(decoder.finish() == "");
  }
  {
    CHECK(!StreamDecoder::create({""}));
    CHECK(!StreamDecoder::create({"\xC3"})); // invalid UTF-8 stop string
  }

  if (edgellm::test::failures == 0) {
    std::printf("tokenizer: pass\n");
    return 0;
  }
  std::fprintf(stderr, "tokenizer: %d failures\n", edgellm::test::failures);
  return 1;
}
