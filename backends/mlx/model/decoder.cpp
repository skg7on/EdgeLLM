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

#include "decoder.hpp"

namespace edgellm::mlx_backend {

Result<MlxStep> forward_dense(const MlxModel &, const MlxPast &,
                              const StepInput &input) {
  if (input.token_ids.empty()) {
    return fail<MlxStep>(Error(StatusCode::invalid_argument,
                               "forward_dense: empty token sequence"));
  }
  return fail<MlxStep>(Error(StatusCode::unsupported_capability,
                             "forward_dense: not implemented"));
}

} // namespace edgellm::mlx_backend
