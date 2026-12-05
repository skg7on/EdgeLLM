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

#include "model/registry.hpp"

#include <string>

namespace edgellm {

Result<Architecture> resolve_architecture(std::string_view name) {
  if (name == "tiny-gqa")
    return ok(Architecture::tiny_gqa);
  if (name == "qwen2")
    return ok(Architecture::qwen2);
  if (name == "qwen3")
    return ok(Architecture::qwen3);
  return fail<Architecture>(
      Error(StatusCode::unsupported_capability,
            "config.architecture: unsupported architecture '" +
                std::string(name) + "'"));
}

const RecipeRules &recipe_rules(Architecture architecture) {
  static const RecipeRules tiny_gqa{Architecture::tiny_gqa, true, false, true};
  static const RecipeRules qwen2{Architecture::qwen2, false, true, false};
  static const RecipeRules qwen3{Architecture::qwen3, true, false, true};
  switch (architecture) {
  case Architecture::tiny_gqa:
    return tiny_gqa;
  case Architecture::qwen2:
    return qwen2;
  case Architecture::qwen3:
    return qwen3;
  }
  return tiny_gqa;
}

} // namespace edgellm
