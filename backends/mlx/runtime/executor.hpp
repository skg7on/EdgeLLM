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

#pragma once

#include "model/decoder.hpp"

namespace edgellm::mlx_backend {

// Builds the lazy dense candidate for one step. This is M1's full-root
// `forward_dense`, selected at row Q-1 of the frontier, followed by a strict
// shape/dtype audit: every K and V root must be
// [1, Hkv, prior_kv + Q, head_dim] float32, and the selected logits (when
// requested) must be [selected_rows, vocab] float32. Nothing is evaluated or
// enqueued here; the returned roots are handed to a DenseEvent.
[[nodiscard]] Result<MlxStep> prepare_dense(const MlxModel &model,
                                            const MlxPast &past,
                                            const StepInput &input);

} // namespace edgellm::mlx_backend
