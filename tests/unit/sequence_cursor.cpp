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

#include <cstdint>
#include <cstdio>
#include <vector>

#include "state/sequence_cursor.hpp"
#include "test_support.hpp"

namespace {

using edgellm::CompletedStep;
using edgellm::Cursor;
using edgellm::Sequence;
using edgellm::StatusCode;
using edgellm::TokenId;

// Five-token prompt, chunks 2/2/1, then one decode step.
void test_two_two_one_progression() {
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;

  CompletedStep chunk1{/*query_count=*/2, /*emitted_token=*/false,
                       /*terminal=*/false};
  CHECK(seq.value().commit(chunk1).has_value());
  const Cursor &c = seq.value().cursor();
  CHECK(c.committed_kv == 2 && c.history_len == 5 && c.emitted == 0);

  CompletedStep chunk2{2, false, false};
  CHECK(seq.value().commit(chunk2).has_value());
  CHECK(c.committed_kv == 4 && c.history_len == 5 && c.emitted == 0);

  CompletedStep final_chunk{1, true, false};
  CHECK(seq.value().commit(final_chunk).has_value());
  CHECK(c.committed_kv == 5 && c.history_len == 6 && c.emitted == 1);

  CompletedStep decode{1, true, false};
  CHECK(seq.value().commit(decode).has_value());
  CHECK(c.committed_kv == 6 && c.history_len == 7 && c.emitted == 2);
}

void test_emit_before_frontier_rejected() {
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;
  // Emitting after the first of three prompt chunks is not the frontier.
  CompletedStep early_emit{2, true, false};
  auto result = seq.value().commit(early_emit);
  CHECK(!result.has_value());
  if (!result)
    CHECK(result.error().code() == StatusCode::invalid_argument);
}

void test_over_commit_rejected() {
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;
  CompletedStep too_many{4, false, false}; // would exceed history_len == 3
  CHECK(!seq.value().commit(too_many).has_value());
}

void test_empty_prompt_rejected() {
  CHECK(!Sequence::from_prompt({}).has_value());
}

void test_replay_without_duplicate_emit() {
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;

  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{1, true, false}).has_value());
  // State is (committed=5, history=6, emitted=1).
  CHECK(seq.value().cursor().committed_kv == 5);
  CHECK(seq.value().cursor().emitted == 1);

  // A failed append invalidates the KV back to 0 without touching emitted.
  CHECK(seq.value().invalidate_kv(0).has_value());
  CHECK(seq.value().cursor().committed_kv == 0);
  CHECK(seq.value().cursor().history_len == 6);
  CHECK(seq.value().cursor().emitted == 1);

  // Replay the prompt: no emit at any intermediate or frontier step.
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{1, false, false}).has_value());
  CHECK(seq.value().cursor().committed_kv == 5);
  CHECK(seq.value().cursor().emitted == 1); // not re-emitted

  // Re-processing the already-emitted token reaches the frontier again; the
  // next emit is the second generated token, never a repeat of the first.
  CHECK(seq.value().commit(CompletedStep{1, true, false}).has_value());
  CHECK(seq.value().cursor().committed_kv == 6);
  CHECK(seq.value().cursor().history_len == 7);
  CHECK(seq.value().cursor().emitted == 2);
}

void test_terminal_suppresses_further_work() {
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;
  CHECK(seq.value().commit(CompletedStep{3, false, true}).has_value());
  CHECK(seq.value().terminal());
  // No commit is allowed after a terminal step.
  CHECK(!seq.value().commit(CompletedStep{1, false, false}).has_value());
}

} // namespace

int main() {
  test_two_two_one_progression();
  test_emit_before_frontier_rejected();
  test_over_commit_rejected();
  test_empty_prompt_rejected();
  test_replay_without_duplicate_emit();
  test_terminal_suppresses_further_work();
  if (edgellm::test::failures == 0) {
    std::printf("sequence_cursor: pass\n");
    return 0;
  }
  std::fprintf(stderr, "sequence_cursor: %d failures\n",
               edgellm::test::failures);
  return 1;
}
