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

#include <edgellm/version.hpp>

#include <iostream>
#include <string_view>

int main() {
  const std::string_view version = edgellm::version_string();
  if (version.empty()) {
    std::cerr << "empty version\n";
    return 1;
  }
  std::cout << "version=" << version << '\n';
  return 0;
}
