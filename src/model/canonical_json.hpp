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

#include <string>
#include <string_view>

#include "model/json.hpp"

namespace edgellm {

// Canonical form used by tools/convert/lock_model.py: UTF-8, sorted object
// keys, no insignificant whitespace, preserved array order, finite numbers and
// Python-compatible float text. The value must already be valid UTF-8.
std::string canonical_json(const Json &value);

// Appends one JSON string literal in the exact escaped form canonical_json
// emits: quoted, control and non-ASCII bytes as \uXXXX escapes, valid UTF-8
// assumed for input.
void append_json_string(std::string_view text, std::string &out);

// Python float.__repr__/json.dumps text for a finite double.
std::string python_float_repr(double value);

} // namespace edgellm
