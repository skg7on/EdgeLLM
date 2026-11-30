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

#include <algorithm>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace edgellm {

// Minimal built-in backend registration surface for the M0.01 bootstrap.
// M2 replaces this with the typed backend ABI and explicit registrar.
struct BackendDescriptor {
  std::string_view id;
  std::string_view device;
};

class BackendRegistry {
public:
  void add(BackendDescriptor descriptor) { backends_.push_back(descriptor); }

  [[nodiscard]] std::optional<BackendDescriptor>
  find(std::string_view id) const {
    const auto it =
        std::ranges::find_if(backends_, [id](const BackendDescriptor &entry) {
          return entry.id == id;
        });
    if (it == backends_.end()) {
      return std::nullopt;
    }
    return *it;
  }

  [[nodiscard]] std::span<const BackendDescriptor> all() const noexcept {
    return backends_;
  }

private:
  std::vector<BackendDescriptor> backends_;
};

// Registers the deterministic mock backend. Registration is explicit so
// static initialization order never decides which backends exist.
void register_mock(BackendRegistry &registry);

} // namespace edgellm
