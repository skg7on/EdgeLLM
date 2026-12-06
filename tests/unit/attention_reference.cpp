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

#include "ops.hpp"
#include "tensor.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#include "test_support.hpp"

namespace {
using edgellm::cpuref::affine_unpack;
using edgellm::cpuref::gqa_attention;
using edgellm::cpuref::linear;
using edgellm::cpuref::rms_norm;
using edgellm::cpuref::rope;

void test_linear_rejects_inconsistent_shapes() {
  const std::vector<float> x = {1.0f, 2.0f};
  const edgellm::cpuref::DenseMatrix missing_column{{3.0f}, 1, 1};
  const edgellm::cpuref::DenseMatrix short_storage{{3.0f}, 1, 2};
  const auto wrong_input = linear(x, missing_column);
  const auto wrong_weights = linear(x, short_storage);
  CHECK(!wrong_input &&
        wrong_input.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(!wrong_weights &&
        wrong_weights.error().code() == edgellm::StatusCode::invalid_argument);
}

void test_rms_norm_rejects_empty_or_mismatched_vectors() {
  const std::vector<float> x = {1.0f, 2.0f};
  const std::vector<float> weight = {1.0f};
  const auto mismatched = rms_norm(x, weight, 1e-5f);
  const auto empty = rms_norm({}, {}, 1e-5f);
  CHECK(!mismatched &&
        mismatched.error().code() == edgellm::StatusCode::invalid_argument);
  CHECK(!empty &&
        empty.error().code() == edgellm::StatusCode::invalid_argument);
}

void test_gqa_analytic() {
  // Hq=4, Hkv=2, head_dim=1, two causal keys, zero attention scores.
  // KV head 0 values [1,3]; KV head 1 values [10,14].
  const std::vector<float> k = {0, 0, 0, 0}; // [2 kv_heads][2 keys][1]
  const std::vector<float> v = {1, 3, 10, 14};
  const std::vector<float> q = {0, 0, 0, 0, 0, 0, 0, 0}; // [2 q][4 heads][1]
  auto out = gqa_attention(q, k, v, /*heads=*/4, /*kv_heads=*/2,
                           /*head_dim=*/1, /*prior_kv=*/0, /*valid_rows=*/2);
  CHECK(out && out.value().size() == 8);
  const auto &o = out.value();
  // first query (1 valid key): [1,1,10,10]
  CHECK(std::fabs(o[0] - 1) < 1e-5f && std::fabs(o[1] - 1) < 1e-5f &&
        std::fabs(o[2] - 10) < 1e-5f && std::fabs(o[3] - 10) < 1e-5f);
  // final query (2 valid keys): [2,2,12,12]
  CHECK(std::fabs(o[4] - 2) < 1e-5f && std::fabs(o[5] - 2) < 1e-5f &&
        std::fabs(o[6] - 12) < 1e-5f && std::fabs(o[7] - 12) < 1e-5f);
}

void test_rope_nonzero_position() {
  // head_dim=2 (one pair), theta=1 -> angle = position.
  const std::vector<float> x = {1.0f, 0.0f};
  auto zero = rope(x, 0, 1.0); // identity
  auto one = rope(x, 1, 1.0);  // [cos(1), sin(1)]
  CHECK(zero.size() == 2 && std::fabs(zero[0] - 1) < 1e-6f &&
        std::fabs(zero[1] - 0) < 1e-6f);
  CHECK(std::fabs(one[0] - std::cos(1.0)) < 1e-5f &&
        std::fabs(one[1] - std::sin(1.0)) < 1e-5f);
}

void test_padded_query_rows() {
  // valid_rows=1 with q_len=2: the padding row is all zeros, row 0 unchanged.
  const std::vector<float> k = {0, 0};
  const std::vector<float> v = {5, 7};
  const std::vector<float> q = {0, 0}; // [2 q][1 head][1] (heads=1,kv_heads=1)
  auto out = gqa_attention(q, k, v, /*heads=*/1, /*kv_heads=*/1,
                           /*head_dim=*/1, /*prior_kv=*/0, /*valid_rows=*/1);
  CHECK(out && out.value().size() == 2);
  CHECK(std::fabs(out.value()[0] - 5) < 1e-5f); // row 0 sees key0 only
  CHECK(out.value()[1] == 0.0f);                // padding row -> finite zero
}

void test_affine_unpack_nonzero_bias() {
  // One row, one group, 4-bit. q=[3,7], scale=2.0, bias=0.5 -> [6.5, 14.5].
  edgellm::cpuref::PackedMatrix m;
  m.rows = 1;
  m.cols = 8;
  m.group_size = 8;
  m.bits = 4;
  // word: q0 in low nibble, q1 in next nibble, rest zero.
  m.words = {3u | (7u << 4)};
  m.scales = {2.0f};
  m.biases = {0.5f};
  auto d = affine_unpack(m);
  CHECK(d && d.value().data.size() == 8);
  CHECK(std::fabs(d.value().data[0] - 6.5f) < 1e-5f);
  CHECK(std::fabs(d.value().data[1] - 14.5f) < 1e-5f);
}

} // namespace

int main() {
  test_linear_rejects_inconsistent_shapes();
  test_rms_norm_rejects_empty_or_mismatched_vectors();
  test_gqa_analytic();
  test_rope_nonzero_position();
  test_padded_query_rows();
  test_affine_unpack_nonzero_bias();
  if (edgellm::test::failures == 0) {
    std::printf("attention_ref: pass\n");
    return 0;
  }
  std::fprintf(stderr, "attention_ref: %d failures\n", edgellm::test::failures);
  return 1;
}
