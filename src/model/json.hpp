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

#include <nlohmann/json.hpp>

#include <edgellm/types.hpp>

#include "model/limits.hpp"

namespace edgellm {

using Json = nlohmann::json;

// Parses one UTF-8 JSON document. Rejects a document over max_manifest_bytes,
// nesting deeper than max_json_depth, a string over max_json_string_bytes,
// more than max_json_nodes values, duplicate object keys, binary values,
// non-finite numbers and invalid UTF-8. The input is untrusted.
Result<Json> parse_bounded_json(std::string_view text, const Limits &limits);

} // namespace edgellm
