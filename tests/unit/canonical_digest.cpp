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

// T-M1-01.digest: SHA-256 and canonical JSON are byte-compatible with the
// M0.03 Python lock tooling.

#include <string>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/sha256.hpp"
#include "test_support.hpp"

namespace {

void test_sha256_vectors() {
  CHECK(edgellm::sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(edgellm::sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(edgellm::sha256_hex(
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK(edgellm::sha256_hex("The quick brown fox jumps over the lazy dog") ==
        "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592");
}

void test_python_float_repr() {
  CHECK(edgellm::python_float_repr(1e-6) == "1e-06");
  CHECK(edgellm::python_float_repr(1e-5) == "1e-05");
  CHECK(edgellm::python_float_repr(1e-4) == "0.0001");
  CHECK(edgellm::python_float_repr(1e-3) == "0.001");
  CHECK(edgellm::python_float_repr(0.0) == "0.0");
  CHECK(edgellm::python_float_repr(-0.0) == "-0.0");
  CHECK(edgellm::python_float_repr(1.0) == "1.0");
  CHECK(edgellm::python_float_repr(1.5) == "1.5");
  CHECK(edgellm::python_float_repr(123.456) == "123.456");
  CHECK(edgellm::python_float_repr(10000.0) == "10000.0");
  CHECK(edgellm::python_float_repr(1000000.0) == "1000000.0");
  CHECK(edgellm::python_float_repr(1e15) == "1000000000000000.0");
  CHECK(edgellm::python_float_repr(1e16) == "1e+16");
  CHECK(edgellm::python_float_repr(1.5e16) == "1.5e+16");
  CHECK(edgellm::python_float_repr(1.2345678901234567) ==
        "1.2345678901234567");
  CHECK(edgellm::python_float_repr(1.2345678901234567e20) ==
        "1.2345678901234567e+20");
  CHECK(edgellm::python_float_repr(2.2250738585072014e-308) ==
        "2.2250738585072014e-308");
}

void test_canonical_key_order_and_escaping() {
  edgellm::Json value = edgellm::Json::parse(
      R"({"b":1,"a":{"z":true,"y":null},"s":"a\"b\\c\nd"})");
  CHECK(edgellm::canonical_json(value) ==
        R"({"a":{"y":null,"z":true},"b":1,"s":"a\"b\\c\nd"})");
}

void test_canonical_arrays_preserve_order() {
  edgellm::Json value = edgellm::Json::parse(R"({"a":[3,1,2]})");
  CHECK(edgellm::canonical_json(value) == R"({"a":[3,1,2]})");
}

void test_canonical_non_ascii_is_escaped() {
  edgellm::Json value =
      edgellm::Json::parse("{\"s\":\"\\u00e9\",\"t\":\"\\ud83c\\udf0d\"}");
  CHECK(edgellm::canonical_json(value) ==
        "{\"s\":\"\\u00e9\",\"t\":\"\\ud83c\\udf0d\"}");
}

void test_canonical_control_characters_are_escaped() {
  CHECK(edgellm::canonical_json(edgellm::Json::parse(R"("\u007f")")) ==
        R"("\u007f")");
  CHECK(edgellm::canonical_json(edgellm::Json::parse(R"("\u0001")")) ==
        R"("\u0001")");
}

void test_canonical_float_matches_python() {
  edgellm::Json value = edgellm::Json::parse(
      R"({"eps":1e-06,"theta":1000000.0,"zero":0.0})");
  CHECK(edgellm::canonical_json(value) ==
        R"({"eps":1e-06,"theta":1000000.0,"zero":0.0})");
}

} // namespace

int main() {
  test_sha256_vectors();
  test_python_float_repr();
  test_canonical_key_order_and_escaping();
  test_canonical_arrays_preserve_order();
  test_canonical_non_ascii_is_escaped();
  test_canonical_control_characters_are_escaped();
  test_canonical_float_matches_python();
  return edgellm::test::failures == 0 ? 0 : 1;
}
