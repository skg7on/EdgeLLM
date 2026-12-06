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
#include <vector>

#include <edgellm/types.hpp>

namespace edgellm {

// Incremental detokenizer. Consumes decoded UTF-8 bytes and emits complete
// UTF-8 text, holding back any trailing incomplete code point and the longest
// suffix that could begin one of the configured stop strings. When a stop
// string completes, matched_stop() becomes true and the text returned for that
// feed ends immediately before the stop string; later feed() calls return empty
// and finish() flushes whatever complete text remains.
class StreamDecoder {
public:
  static Result<StreamDecoder> create(std::vector<std::string> stop_strings);

  std::string feed(std::string_view bytes);
  std::string_view buffered() const noexcept { return buffer_; }
  bool matched_stop() const noexcept { return matched_stop_; }
  std::string finish();

private:
  explicit StreamDecoder(std::vector<std::string> stop_strings);

  std::vector<std::string> stop_strings_;
  std::string buffer_;
  bool matched_stop_ = false;
};

} // namespace edgellm
