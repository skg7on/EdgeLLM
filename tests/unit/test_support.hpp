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

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace edgellm::test {

inline int failures = 0;

inline void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

inline std::string source_path(std::string_view relative) {
  return std::string(EDGELLM_SOURCE_DIR) + "/" + std::string(relative);
}

inline std::string read_file(std::string_view relative) {
  std::ifstream input(source_path(relative), std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "FAIL: cannot open %s\n",
                 source_path(relative).c_str());
    ++failures;
    return {};
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

} // namespace edgellm::test

#define CHECK(expression)                                                      \
  ::edgellm::test::check((expression), #expression, __LINE__)
