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

// T-M1-04.attention: the MLX absolute-position RoPE and causal GQA SDPA match
// the independent cpuref reference for a split-prompt offset (prior_kv > 0).

#include <cmath>
#include <cstdio>
#include <vector>

#include <mlx/mlx.h>

#include "model/decoder.hpp"
#include "ops.hpp"
#include "runtime/context.hpp"
#include "tensor.hpp"
#include "test_support.hpp"

namespace {

using edgellm::cpuref::f32;

constexpr int kHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 8;
constexpr int kQLen = 2;
constexpr std::uint32_t kPriorKv = 3;
constexpr int kKvLen = static_cast<int>(kPriorKv) + kQLen;
constexpr float kRopeTheta = 10000.0F;
// MLX's fused SDPA accumulates in float32 while cpuref computes in double, so
// the attention check uses a loose tolerance that still catches layout and
// mask bugs (which are O(1)); the golden test uses the oracle's tighter
// per-stage tolerances.
constexpr double kAtol = 1e-3;
constexpr double kRtol = 1e-3;

// MLX flat layouts: [1, H, Q, D] and [1, Hkv, K, D], row-major.
std::size_t q_mlx_index(int head, int token, int dim) {
  return (static_cast<std::size_t>(head) * kQLen + token) * kHeadDim + dim;
}
std::size_t kv_mlx_index(int head, int pos, int dim) {
  return (static_cast<std::size_t>(head) * kKvLen + pos) * kHeadDim + dim;
}
// cpuref flat layouts: q [Q][Hq][D], cache [Hkv][K][D], row-major.
std::size_t q_ref_index(int token, int head, int dim) {
  return (static_cast<std::size_t>(token) * kHeads + head) * kHeadDim + dim;
}
std::size_t kv_ref_index(int head, int pos, int dim) {
  return (static_cast<std::size_t>(head) * kKvLen + pos) * kHeadDim + dim;
}

float q_value(int head, int token, int dim) {
  return f32(static_cast<double>((head + token + dim) % 5) / 2.0 - 1.0);
}
float kv_value(int head, int pos, int dim) {
  return f32(static_cast<double>((head + pos + dim) % 7) / 3.0 - 1.0);
}

mlx::core::array make_array(const std::vector<float> &values,
                            const mlx::core::Shape &shape) {
  return mlx::core::array(values.data(), shape, mlx::core::float32);
}

std::vector<float> read_floats(const mlx::core::array &value) {
  mlx::core::array readback = mlx::core::contiguous(value);
  mlx::core::eval(readback);
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

void require_close(const std::string &label, const std::vector<float> &actual,
                   const std::vector<float> &expected) {
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "FAIL: %s size %zu != %zu\n", label.c_str(),
                 actual.size(), expected.size());
    ++edgellm::test::failures;
    return;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
    if (diff > kAtol + kRtol * std::fabs(expected[i])) {
      std::fprintf(stderr, "FAIL: %s[%zu] actual=%g expected=%g\n",
                   label.c_str(), i, static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      ++edgellm::test::failures;
      return;
    }
  }
}

void check_rope(edgellm::mlx_backend::MlxContext &ctx) {
  std::vector<float> x(static_cast<std::size_t>(kHeads) * kQLen * kHeadDim);
  for (int head = 0; head < kHeads; ++head) {
    for (int token = 0; token < kQLen; ++token) {
      for (int dim = 0; dim < kHeadDim; ++dim) {
        x[q_mlx_index(head, token, dim)] = q_value(head, token, dim);
      }
    }
  }
  mlx::core::array xa = make_array(x, {1, kHeads, kQLen, kHeadDim});
  mlx::core::array ya = edgellm::mlx_backend::apply_rope(
      xa, kHeadDim, /*traditional=*/true, kRopeTheta, kPriorKv);

  std::vector<float> expected(x.size());
  for (int token = 0; token < kQLen; ++token) {
    for (int head = 0; head < kHeads; ++head) {
      std::vector<float> vec(kHeadDim);
      for (int dim = 0; dim < kHeadDim; ++dim) {
        vec[dim] = x[q_mlx_index(head, token, dim)];
      }
      const auto rotated = edgellm::cpuref::rope(
          vec, kPriorKv + static_cast<std::uint32_t>(token), kRopeTheta);
      for (int dim = 0; dim < kHeadDim; ++dim) {
        expected[q_mlx_index(head, token, dim)] = rotated[dim];
      }
    }
  }
  ctx.submit({ya});
  ctx.synchronize();
  require_close("rope", read_floats(ya), expected);
}

void check_sdpa(edgellm::mlx_backend::MlxContext &ctx) {
  std::vector<float> q(static_cast<std::size_t>(kHeads) * kQLen * kHeadDim);
  std::vector<float> k(static_cast<std::size_t>(kKvHeads) * kKvLen * kHeadDim);
  std::vector<float> v(static_cast<std::size_t>(kKvHeads) * kKvLen * kHeadDim);
  for (int head = 0; head < kHeads; ++head) {
    for (int token = 0; token < kQLen; ++token) {
      for (int dim = 0; dim < kHeadDim; ++dim) {
        q[q_mlx_index(head, token, dim)] = q_value(head, token, dim);
      }
    }
  }
  for (int head = 0; head < kKvHeads; ++head) {
    for (int pos = 0; pos < kKvLen; ++pos) {
      for (int dim = 0; dim < kHeadDim; ++dim) {
        k[kv_mlx_index(head, pos, dim)] = kv_value(head, pos, dim);
        v[kv_mlx_index(head, pos, dim)] = kv_value(head, pos, dim) + 1.0F;
      }
    }
  }

  mlx::core::array qa = make_array(q, {1, kHeads, kQLen, kHeadDim});
  mlx::core::array ka = make_array(k, {1, kKvHeads, kKvLen, kHeadDim});
  mlx::core::array va = make_array(v, {1, kKvHeads, kKvLen, kHeadDim});
  mlx::core::array mask = edgellm::mlx_backend::causal_mask(kQLen, kPriorKv);
  mlx::core::array oa =
      edgellm::mlx_backend::gqa_attention(qa, ka, va, mask, kHeadDim);

  // Reorder into the cpuref flat layouts: q [Q][Hq][D], cache [Hkv][K][D].
  std::vector<float> q_ref(static_cast<std::size_t>(kHeads) * kQLen * kHeadDim);
  std::vector<float> k_ref(static_cast<std::size_t>(kKvHeads) * kKvLen *
                           kHeadDim);
  std::vector<float> v_ref(static_cast<std::size_t>(kKvHeads) * kKvLen *
                           kHeadDim);
  for (int head = 0; head < kHeads; ++head) {
    for (int token = 0; token < kQLen; ++token) {
      for (int dim = 0; dim < kHeadDim; ++dim) {
        q_ref[q_ref_index(token, head, dim)] = q[q_mlx_index(head, token, dim)];
      }
    }
  }
  for (int head = 0; head < kKvHeads; ++head) {
    for (int pos = 0; pos < kKvLen; ++pos) {
      for (int dim = 0; dim < kHeadDim; ++dim) {
        k_ref[kv_ref_index(head, pos, dim)] = k[kv_mlx_index(head, pos, dim)];
        v_ref[kv_ref_index(head, pos, dim)] = v[kv_mlx_index(head, pos, dim)];
      }
    }
  }
  const auto expected = edgellm::cpuref::gqa_attention(
      q_ref, k_ref, v_ref, kHeads, kKvHeads, kHeadDim, kPriorKv, kQLen);
  if (!expected) {
    std::fprintf(stderr, "FAIL: cpuref gqa_attention: %s\n",
                 std::string(expected.error().context()).c_str());
    ++edgellm::test::failures;
    return;
  }

  ctx.submit({oa});
  ctx.synchronize();

  // Reorder the cpuref output [Q][Hq][D] into the MLX [1, Hq, Q, D] order.
  std::vector<float> expected_mlx(expected.value().size());
  for (int head = 0; head < kHeads; ++head) {
    for (int token = 0; token < kQLen; ++token) {
      for (int dim = 0; dim < kHeadDim; ++dim) {
        expected_mlx[q_mlx_index(head, token, dim)] =
            expected.value()[q_ref_index(token, head, dim)];
      }
    }
  }
  require_close("sdpa", read_floats(oa), expected_mlx);
}

} // namespace

int main() {
  edgellm::mlx_backend::MlxContext ctx;
  check_rope(ctx);
  check_sdpa(ctx);

  if (edgellm::test::failures == 0) {
    std::printf("mlx_attention: pass\n");
    return 0;
  }
  std::fprintf(stderr, "mlx_attention: %d failures\n", edgellm::test::failures);
  return 1;
}
