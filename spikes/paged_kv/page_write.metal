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

// M0.05 private-slot scatter. The host validates page ownership before
// dispatch; the kernel repeats the bounds check and writes exactly the eight
// FP32 words of one KV slot.

#include <metal_stdlib>

using namespace metal;

struct WriteParams {
  uint position;
  uint capacity;
};

constant constexpr uint kPageSpan = 16u;
constant constexpr uint kLanesPerToken = 8u;
constant constexpr uint kWordsPerStride = 136u;
constant constexpr uint kGuardWords = 4u;

inline device float *slot_pointer(device float *arena, constant uint *table,
                                  uint position, uint capacity) {
  const uint logical = position / kPageSpan;
  if (logical >= 3u) {
    return nullptr;
  }
  const uint page = table[logical];
  if (page >= capacity) {
    return nullptr;
  }
  const uint slot = position % kPageSpan;
  return arena + page * kWordsPerStride + kGuardWords + slot * kLanesPerToken;
}

kernel void page_write_constant(device float *arena [[buffer(0)]],
                                constant uint *table [[buffer(1)]],
                                constant float *values [[buffer(2)]],
                                constant WriteParams &params [[buffer(3)]],
                                uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) {
    return;
  }
  device float *destination =
      slot_pointer(arena, table, params.position, params.capacity);
  if (destination == nullptr) {
    return;
  }
  for (uint lane = 0u; lane < kLanesPerToken; ++lane) {
    destination[lane] = values[lane];
  }
}

kernel void page_write_buffer(device float *arena [[buffer(0)]],
                              constant uint *table [[buffer(1)]],
                              device const float *values [[buffer(2)]],
                              constant WriteParams &params [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) {
    return;
  }
  device float *destination =
      slot_pointer(arena, table, params.position, params.capacity);
  if (destination == nullptr) {
    return;
  }
  for (uint lane = 0u; lane < kLanesPerToken; ++lane) {
    destination[lane] = values[lane];
  }
}
