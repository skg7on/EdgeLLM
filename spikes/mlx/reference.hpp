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

// Independent scalar references for the M0.02 MLX operator matrix.
//
// These routines are deliberately plain C++ loops. They do not call MLX and
// do not share code with the operations under test, so they are the
// independent oracle for this work package. The offline Python oracle belongs
// to M0.03 and is not available yet.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace edgellm::spike {

inline constexpr float kFp32Atol = 1e-5F;
inline constexpr float kFp32Rtol = 1e-5F;
inline constexpr float kFp16Atol = 5e-3F;
inline constexpr float kFp16Rtol = 5e-3F;
inline constexpr float kBf16Atol = 2e-2F;
inline constexpr float kBf16Rtol = 2e-2F;

// x is [B, Q, K]; w is [K, N]; returns [B, Q, N].
inline std::vector<float> matmul_ref(std::span<const float> x, int b, int q,
                                     int k, std::span<const float> w, int n) {
  std::vector<float> y(static_cast<std::size_t>(b) * q * n);
  for (int bi = 0; bi < b; ++bi) {
    for (int qi = 0; qi < q; ++qi) {
      for (int ni = 0; ni < n; ++ni) {
        double acc = 0.0;
        for (int ki = 0; ki < k; ++ki) {
          const std::size_t xi =
              (static_cast<std::size_t>(bi) * q + qi) * k + ki;
          acc += static_cast<double>(x[xi]) *
                 static_cast<double>(w[static_cast<std::size_t>(ki) * n + ni]);
        }
        y[(static_cast<std::size_t>(bi) * q + qi) * n + ni] =
            static_cast<float>(acc);
      }
    }
  }
  return y;
}

// Intended weights w are [M, K] with the transpose=true quantized layout, so
// the scalar reference is a plain dot product against each weight row.
inline std::vector<float> quantized_matmul_ref(std::span<const float> x, int b,
                                               int q, int k,
                                               std::span<const float> w,
                                               int m) {
  std::vector<float> y(static_cast<std::size_t>(b) * q * m);
  for (int bi = 0; bi < b; ++bi) {
    for (int qi = 0; qi < q; ++qi) {
      for (int mi = 0; mi < m; ++mi) {
        double acc = 0.0;
        for (int ki = 0; ki < k; ++ki) {
          const std::size_t xi =
              (static_cast<std::size_t>(bi) * q + qi) * k + ki;
          acc += static_cast<double>(x[xi]) *
                 static_cast<double>(w[static_cast<std::size_t>(mi) * k + ki]);
        }
        y[(static_cast<std::size_t>(bi) * q + qi) * m + mi] =
            static_cast<float>(acc);
      }
    }
  }
  return y;
}

// table is [vocab, dim]; ids is [B, Q]; returns [B, Q, dim].
inline std::vector<float> embedding_ref(std::span<const float> table, int vocab,
                                        int dim,
                                        std::span<const std::int32_t> ids,
                                        int b, int q) {
  std::vector<float> y(static_cast<std::size_t>(b) * q * dim);
  for (int bi = 0; bi < b; ++bi) {
    for (int qi = 0; qi < q; ++qi) {
      const std::int32_t id = ids[static_cast<std::size_t>(bi) * q + qi];
      if (id < 0 || id >= vocab) {
        return {};
      }
      for (int di = 0; di < dim; ++di) {
        y[(static_cast<std::size_t>(bi) * q + qi) * dim + di] =
            table[static_cast<std::size_t>(id) * dim + di];
      }
    }
  }
  return y;
}

// x is [B, Q, dim]; weight is [dim]; returns [B, Q, dim].
inline std::vector<float> rms_norm_ref(std::span<const float> x, int b, int q,
                                       int dim, std::span<const float> weight,
                                       float eps) {
  std::vector<float> y(x.size());
  for (int bi = 0; bi < b; ++bi) {
    for (int qi = 0; qi < q; ++qi) {
      const std::size_t base = (static_cast<std::size_t>(bi) * q + qi) * dim;
      double mean_square = 0.0;
      for (int di = 0; di < dim; ++di) {
        const double v = static_cast<double>(x[base + di]);
        mean_square += v * v;
      }
      mean_square /= static_cast<double>(dim);
      const double inv =
          1.0 / std::sqrt(mean_square + static_cast<double>(eps));
      for (int di = 0; di < dim; ++di) {
        y[base + di] =
            static_cast<float>(static_cast<double>(x[base + di]) * inv *
                               static_cast<double>(weight[di]));
      }
    }
  }
  return y;
}

// RoPE in the split-half (LLaMA/Qwen) convention MLX applies when
// traditional=false. The first `dims` channels are rotated; the remaining
// channels are copied. Position is offset + token index.
inline std::vector<float> rope_split_half_ref(std::span<const float> x, int b,
                                              int heads, int q, int dim,
                                              int dims, float base, float scale,
                                              int offset) {
  std::vector<float> y(x.begin(), x.end());
  const int half = dims / 2;
  for (int bi = 0; bi < b; ++bi) {
    for (int hi = 0; hi < heads; ++hi) {
      for (int qi = 0; qi < q; ++qi) {
        const std::size_t base_index =
            ((static_cast<std::size_t>(bi) * heads + hi) * q + qi) * dim;
        const int position = offset + qi;
        for (int ki = 0; ki < half; ++ki) {
          const double theta =
              std::pow(static_cast<double>(base), -2.0 * ki / dims);
          const double angle = static_cast<double>(position) *
                               static_cast<double>(scale) * theta;
          const float c = static_cast<float>(std::cos(angle));
          const float s = static_cast<float>(std::sin(angle));
          const float x0 = x[base_index + ki];
          const float x1 = x[base_index + ki + half];
          y[base_index + ki] = x0 * c - x1 * s;
          y[base_index + ki + half] = x1 * c + x0 * s;
        }
      }
    }
  }
  return y;
}

// Causal mask used by the offset GQA cases: query i may see key j when
// j <= i + offset (additive -inf elsewhere).
inline std::vector<float> causal_offset_mask_ref(int b, int q, int s,
                                                 int offset, float neg_inf) {
  std::vector<float> mask(static_cast<std::size_t>(b) * q * s, 0.0F);
  for (int bi = 0; bi < b; ++bi) {
    for (int qi = 0; qi < q; ++qi) {
      for (int si = 0; si < s; ++si) {
        if (si > qi + offset) {
          mask[(static_cast<std::size_t>(bi) * q + qi) * s + si] = neg_inf;
        }
      }
    }
  }
  return mask;
}

// q is [B, Hq, Q, D]; k and v are [B, Hkv, S, D]; mask is [B, 1, Q, S]
// additive (may be empty); GQA maps query head h to kv head h / (Hq / Hkv).
inline std::vector<float> sdpa_ref(std::span<const float> q, int b, int hq,
                                   int qlen, int dim, std::span<const float> k,
                                   int hkv, int slen, std::span<const float> v,
                                   std::span<const float> mask, float scale) {
  std::vector<float> y(static_cast<std::size_t>(b) * hq * qlen * dim);
  const int group = hq / hkv;
  for (int bi = 0; bi < b; ++bi) {
    for (int hi = 0; hi < hq; ++hi) {
      const int kv_head = hi / group;
      for (int qi = 0; qi < qlen; ++qi) {
        const std::size_t q_base =
            ((static_cast<std::size_t>(bi) * hq + hi) * qlen + qi) * dim;
        std::vector<double> scores(static_cast<std::size_t>(slen));
        double max_score = -std::numeric_limits<double>::infinity();
        for (int si = 0; si < slen; ++si) {
          const std::size_t k_base =
              ((static_cast<std::size_t>(bi) * hkv + kv_head) * slen + si) *
              dim;
          double dot = 0.0;
          for (int di = 0; di < dim; ++di) {
            dot += static_cast<double>(q[q_base + di]) *
                   static_cast<double>(k[k_base + di]);
          }
          double score = dot * static_cast<double>(scale);
          if (!mask.empty()) {
            score += static_cast<double>(
                mask[(static_cast<std::size_t>(bi) * qlen + qi) * slen + si]);
          }
          scores[static_cast<std::size_t>(si)] = score;
          max_score = std::max(max_score, score);
        }
        double denom = 0.0;
        for (int si = 0; si < slen; ++si) {
          double &score = scores[static_cast<std::size_t>(si)];
          score = std::isinf(score) && score < 0 ? 0.0
                                                 : std::exp(score - max_score);
          denom += score;
        }
        for (int di = 0; di < dim; ++di) {
          double acc = 0.0;
          for (int si = 0; si < slen; ++si) {
            const std::size_t v_base =
                ((static_cast<std::size_t>(bi) * hkv + kv_head) * slen + si) *
                dim;
            acc += scores[static_cast<std::size_t>(si)] *
                   static_cast<double>(v[v_base + di]);
          }
          y[q_base + di] = static_cast<float>(acc / denom);
        }
      }
    }
  }
  return y;
}

// logits is [B, Q, V]; returns the final query row as [B, V].
inline std::vector<float> final_row_ref(std::span<const float> logits, int b,
                                        int q, int v) {
  std::vector<float> y(static_cast<std::size_t>(b) * v);
  for (int bi = 0; bi < b; ++bi) {
    for (int vi = 0; vi < v; ++vi) {
      y[static_cast<std::size_t>(bi) * v + vi] =
          logits[(static_cast<std::size_t>(bi) * q + (q - 1)) * v + vi];
    }
  }
  return y;
}

inline double max_abs_error(std::span<const float> expected,
                            std::span<const float> observed) {
  const std::size_t n = std::min(expected.size(), observed.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(expected[i]) -
                                      static_cast<double>(observed[i])));
  }
  if (expected.size() != observed.size()) {
    return std::numeric_limits<double>::infinity();
  }
  return worst;
}

inline bool within_tolerance(std::span<const float> expected,
                             std::span<const float> observed, double atol,
                             double rtol) {
  if (expected.size() != observed.size()) {
    return false;
  }
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const double e = static_cast<double>(expected[i]);
    const double o = static_cast<double>(observed[i]);
    if (!std::isfinite(o)) {
      return false;
    }
    if (std::fabs(e - o) > atol + rtol * std::fabs(e)) {
      return false;
    }
  }
  return true;
}

} // namespace edgellm::spike
