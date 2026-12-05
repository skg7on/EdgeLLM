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

#include <string_view>

#include <edgellm/types.hpp>

#include "model/spec.hpp"

namespace edgellm {

struct RecipeRules {
  Architecture architecture;
  bool requires_qk_norm;
  bool allows_attention_bias;
  bool allows_qk_norm;
};

Result<Architecture> resolve_architecture(std::string_view name);
const RecipeRules &recipe_rules(Architecture architecture);

} // namespace edgellm
