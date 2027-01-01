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

// Writes one structured T-M2-05 result summary under EDGELLM_M205_RESULTS (or
// a build-local fallback directory) for offline evidence validation.

#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "model/canonical_json.hpp"
#include "model/json.hpp"

namespace edgellm::test::m205 {

inline void write_result(std::string_view name, const edgellm::Json &value) {
  const char *directory = std::getenv("EDGELLM_M205_RESULTS");
  const std::filesystem::path root =
      directory != nullptr && *directory != '\0'
          ? std::filesystem::path(directory)
          : std::filesystem::current_path() / "m205-results";
  std::error_code error;
  std::filesystem::create_directories(root, error);
  std::ofstream output(root / (std::string(name) + ".json"),
                       std::ios::binary | std::ios::trunc);
  const std::string text = edgellm::canonical_json(value) + "\n";
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace edgellm::test::m205
