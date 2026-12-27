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

#include <edgellm/types.hpp>

#include "model/decoder.hpp"
#include "model/weights.hpp"

namespace edgellm::cli {

// Validates the bound Qwen2.5 (28 layers, FP16) or Qwen3-4B (36 layers, BF16,
// per-head Q/K norms) profile: tied packed embedding projection, profile-
// specific biases/norms, shapes, packed words and scale-dtype tensors.
Status validate_qwen_model(const mlx_backend::MlxModel &model,
                           const MlxWeights &weights);

// Historical name retained for the M1.09 Qwen2.5 native test.
Status validate_qwen25_model(const mlx_backend::MlxModel &model,
                             const MlxWeights &weights);

} // namespace edgellm::cli
