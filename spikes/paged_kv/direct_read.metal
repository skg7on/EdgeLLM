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

// M0.05 direct physical reads. Every token below the committed length is
// translated through the logical page table, so discontiguous K/V slices are
// addressed without a dense history buffer. The contiguous mode is a
// deliberate negative control.

#include <metal_stdlib>

using namespace metal;

constant constexpr uint kPageSpan = 16u;
constant constexpr uint kLanesPerToken = 8u;
constant constexpr uint kWordsPerStride = 136u;
constant constexpr uint kGuardWords = 4u;
constant constexpr uint kMaxValid = 64u;

struct ReadParams {
  uint valid_len;
  uint capacity;
  uint contiguous;
  float scale;
};

struct SlotParams {
  uint position;
  uint capacity;
  uint contiguous;
};

struct GatherParams {
  uint valid_len;
  uint capacity;
};

inline uint page_for(constant uint *table, uint position, uint contiguous) {
  const uint logical = position / kPageSpan;
  return contiguous != 0u ? logical : table[logical];
}

kernel void direct_read(device const float *arena [[buffer(0)]],
                        constant uint *table [[buffer(1)]],
                        constant float *query [[buffer(2)]],
                        constant ReadParams &params [[buffer(3)]],
                        device float *output [[buffer(4)]],
                        uint tid [[thread_position_in_grid]]) {
  if (tid != 0u || params.valid_len == 0u || params.valid_len > kMaxValid) {
    return;
  }
  const float4 q = *reinterpret_cast<constant const float4 *>(query);
  float scores[kMaxValid];
  float maximum = -1e30f;
  for (uint token = 0u; token < params.valid_len; ++token) {
    const uint page = page_for(table, token, params.contiguous);
    const uint base =
        page * kWordsPerStride + kGuardWords + (token % kPageSpan) * kLanesPerToken;
    const float4 key =
        *reinterpret_cast<device const float4 *>(arena + base);
    const float score = params.scale * dot(q, key);
    scores[token] = score;
    maximum = max(maximum, score);
  }
  float denominator = 0.0f;
  for (uint token = 0u; token < params.valid_len; ++token) {
    scores[token] = exp(scores[token] - maximum);
    denominator += scores[token];
  }
  float4 accumulator = float4(0.0f);
  for (uint token = 0u; token < params.valid_len; ++token) {
    const uint page = page_for(table, token, params.contiguous);
    const uint base =
        page * kWordsPerStride + kGuardWords + (token % kPageSpan) * kLanesPerToken;
    const float4 value =
        *reinterpret_cast<device const float4 *>(arena + base + 4u);
    accumulator += scores[token] * value;
  }
  accumulator /= denominator;
  output[0] = accumulator.x;
  output[1] = accumulator.y;
  output[2] = accumulator.z;
  output[3] = accumulator.w;
}

kernel void read_slot(device const float *arena [[buffer(0)]],
                      constant uint *table [[buffer(1)]],
                      constant SlotParams &params [[buffer(2)]],
                      device float *output [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) {
    return;
  }
  const uint logical = params.position / kPageSpan;
  if (logical >= 3u) {
    return;
  }
  const uint page = page_for(table, params.position, params.contiguous);
  if (page >= params.capacity) {
    return;
  }
  const uint base =
      page * kWordsPerStride + kGuardWords + (params.position % kPageSpan) * kLanesPerToken;
  for (uint lane = 0u; lane < kLanesPerToken; ++lane) {
    output[lane] = arena[base + lane];
  }
}

// Traffic control: a deliberate dense history gather. The probe accounts the
// written bytes so a silent gather cannot hide inside a positive measurement.
kernel void dense_gather(device const float *arena [[buffer(0)]],
                         constant uint *table [[buffer(1)]],
                         constant GatherParams &params [[buffer(2)]],
                         device float *dense [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
  if (tid >= params.valid_len) {
    return;
  }
  const uint logical = tid / kPageSpan;
  if (logical >= 3u) {
    return;
  }
  const uint page = table[logical];
  if (page >= params.capacity) {
    return;
  }
  const uint base =
      page * kWordsPerStride + kGuardWords + (tid % kPageSpan) * kLanesPerToken;
  for (uint lane = 0u; lane < kLanesPerToken; ++lane) {
    dense[tid * kLanesPerToken + lane] = arena[base + lane];
  }
}
