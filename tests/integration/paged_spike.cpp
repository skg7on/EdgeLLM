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

// T-M0-05.fixture: portable page-table, ownership and dense-oracle checks.
//
// The contiguous reader is a deliberate negative control. It models a backend
// that ignores the logical page table and indexes physical storage linearly;
// at position 32 it reads page 2 instead of A's page 1 or B's page 7.

#include "fixture.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using edgellm::spike::paged_kv::PageTable;
using edgellm::spike::paged_kv::TokenKv;

class Checker {
public:
  void check(bool condition, std::string_view message) {
    ++checks_;
    if (!condition) {
      ++failures_;
      std::printf("FAIL: %s\n", std::string(message).c_str());
    }
  }

  void equal(double actual, double expected, std::string_view what) {
    const bool same = actual == expected;
    if (!same) {
      std::printf("FAIL: %s: expected %.9g, observed %.9g\n",
                  std::string(what).c_str(), expected, actual);
    }
    check(same, what);
  }

  void close(double actual, double expected, double tolerance,
             std::string_view what) {
    const bool same =
        std::isfinite(actual) && std::abs(actual - expected) <= tolerance;
    if (!same) {
      std::printf("FAIL: %s: expected %.12g, observed %.12g (tol %.3g)\n",
                  std::string(what).c_str(), expected, actual, tolerance);
    }
    check(same, what);
  }

  int finish() const {
    std::printf("checks=%d failures=%d\n", checks_, failures_);
    return failures_ == 0 ? 0 : 1;
  }

private:
  int checks_ = 0;
  int failures_ = 0;
};

std::span<const std::byte> as_bytes(const std::vector<std::byte> &arena) {
  return std::span<const std::byte>(arena);
}

std::span<std::byte> as_bytes(std::vector<std::byte> &arena) {
  return std::span<std::byte>(arena);
}

bool same_words(std::span<const std::byte> before,
                std::span<const std::byte> after, std::uint32_t first_page,
                std::uint32_t page_count) {
  constexpr auto kPageWords = edgellm::spike::paged_kv::kWordsPerStride;
  const std::size_t first = first_page * kPageWords;
  const std::size_t words = page_count * kPageWords;
  return std::memcmp(before.data() + first * sizeof(float),
                     after.data() + first * sizeof(float),
                     words * sizeof(float)) == 0;
}

bool contains_word(const std::vector<std::size_t> &words, std::size_t word) {
  for (const std::size_t candidate : words) {
    if (candidate == word) {
      return true;
    }
  }
  return false;
}

TokenKv read_token(const edgellm::spike::paged_kv::Fixture &fixture,
                   std::uint32_t page, std::uint32_t slot) {
  const auto value = edgellm::spike::paged_kv::token_at(fixture, page, slot);
  return value.value_or(TokenKv{});
}

void test_contiguous_control(Checker &check) {
  const auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const auto a32 = edgellm::spike::paged_kv::read_contiguous(
      fixture, 32, fixture.valid_len_b);
  const auto b32 = edgellm::spike::paged_kv::read_contiguous(
      fixture, 32, fixture.valid_len_b);
  check.check(a32.has_value() && b32.has_value(),
              "contiguous control returns a value");
  if (a32.has_value() && b32.has_value()) {
    check.equal(a32->v[0], 2.0, "contiguous A position 32 V[0]");
    check.equal(b32->v[0], 2.0, "contiguous B position 32 V[0]");
  }
}

void test_direct_sentinels(Checker &check) {
  const auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const auto a32 = edgellm::spike::paged_kv::read_physical_slot(
      fixture, fixture.table_a, 32);
  const auto b32 = edgellm::spike::paged_kv::read_physical_slot(
      fixture, fixture.table_b, 32);
  check.check(a32.has_value(), "direct A position 32 is mapped");
  check.check(b32.has_value(), "direct B position 32 is mapped");
  if (a32.has_value()) {
    check.equal(a32->v[0], 1.0, "direct A position 32 V[0]");
    check.equal(a32->k[0], 1.0 / 16.0, "direct A position 32 K[0]");
  }
  if (b32.has_value()) {
    check.equal(b32->v[0], 7.0, "direct B position 32 V[0]");
    check.equal(b32->k[0], 7.0 / 16.0, "direct B position 32 K[0]");
  }
  const auto direct_a = edgellm::spike::paged_kv::read_direct(
      fixture, fixture.table_a, 32, fixture.valid_len_a_after);
  const auto direct_b = edgellm::spike::paged_kv::read_direct(
      fixture, fixture.table_b, 32, fixture.valid_len_b);
  check.check(direct_a.has_value(),
              "mapped A position 32 is visible at valid_len 33");
  check.check(direct_b.has_value(),
              "mapped B position 32 is visible at valid_len 33");
  if (direct_a.has_value()) {
    check.equal(direct_a->v[0], 1.0, "mapped A position 32 V[0]");
  }
  if (direct_b.has_value()) {
    check.equal(direct_b->v[0], 7.0, "mapped B position 32 V[0]");
  }

  const auto reversed_a32 = edgellm::spike::paged_kv::read_physical_slot(
      fixture, fixture.reversed_a, 32);
  const auto reversed_b32 = edgellm::spike::paged_kv::read_physical_slot(
      fixture, fixture.reversed_b, 32);
  check.check(reversed_a32.has_value() && reversed_b32.has_value(),
              "reversed mapping position 32 is mapped");
  if (reversed_a32.has_value() && reversed_b32.has_value()) {
    check.equal(reversed_a32->v[0], 7.0, "reversed A position 32 V[0]");
    check.equal(reversed_b32->v[0], 1.0, "reversed B position 32 V[0]");
  }
}

void test_length_and_bounds(Checker &check) {
  const auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  check.check(!edgellm::spike::paged_kv::read_direct(
                   fixture, fixture.table_a, 32, fixture.valid_len_a_before)
                   .has_value(),
              "A position 32 is masked at valid_len 32");
  check.check(edgellm::spike::paged_kv::read_direct(fixture, fixture.table_b,
                                                    32, fixture.valid_len_b)
                  .has_value(),
              "B position 32 is visible at valid_len 33");
  check.check(!edgellm::spike::paged_kv::read_physical_slot(
                   fixture, PageTable{2, 5, 9}, 32)
                   .has_value(),
              "out-of-range physical page is not read");
  const auto error = edgellm::spike::paged_kv::validate_private_slot(
      fixture, PageTable{2, 5, 9}, fixture.table_b, 32);
  check.check(error.has_value() &&
                  error->find("out of range") != std::string::npos,
              "out-of-range write is rejected before dispatch");
  check.check(!edgellm::spike::paged_kv::read_physical_slot(fixture,
                                                            fixture.table_a, 64)
                   .has_value(),
              "logical page beyond the table is not read");
}

void test_shared_write_rejected(Checker &check) {
  auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const std::vector<std::byte> before = fixture.arena;
  const auto error = edgellm::spike::paged_kv::write_private(
      fixture, fixture.table_a, fixture.table_b, 16, fixture.append);
  check.check(error.has_value() && error->find("shared") != std::string::npos,
              "write into a shared page is rejected");
  check.check(std::memcmp(before.data(), fixture.arena.data(), before.size()) ==
                  0,
              "rejected shared write leaves the arena unchanged");
}

void test_private_append_exact_diff(Checker &check) {
  auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const std::vector<std::byte> before = fixture.arena;
  const auto error = edgellm::spike::paged_kv::write_private(
      fixture, fixture.table_a, fixture.table_b, fixture.valid_len_a_before,
      fixture.append);
  check.check(!error.has_value(), "private append is accepted");
  const auto offsets = edgellm::spike::paged_kv::append_word_offsets(
      fixture.table_a, fixture.valid_len_a_before);
  const auto changed = edgellm::spike::paged_kv::changed_words(
      as_bytes(before), as_bytes(fixture.arena));
  check.equal(static_cast<double>(changed.size()), 8.0,
              "append changes exactly eight FP32 words");
  bool exact = changed.size() == offsets.size();
  for (std::size_t index = 0; exact && index < offsets.size(); ++index) {
    exact = changed[index] == offsets[index];
  }
  check.check(exact, "append changes exactly page 1 slot 0 words 4..11");
  check.check(edgellm::spike::paged_kv::guards_intact(fixture),
              "every guard word survives the append");
  check.check(same_words(as_bytes(before), as_bytes(fixture.arena), 2, 1),
              "shared page 2 is unchanged");
  check.check(same_words(as_bytes(before), as_bytes(fixture.arena), 5, 1),
              "shared page 5 is unchanged");
  check.check(same_words(as_bytes(before), as_bytes(fixture.arena), 7, 1),
              "B private tail page 7 is unchanged");
  check.check(same_words(as_bytes(before), as_bytes(fixture.arena), 0, 1) &&
                  same_words(as_bytes(before), as_bytes(fixture.arena), 3, 1) &&
                  same_words(as_bytes(before), as_bytes(fixture.arena), 4, 1) &&
                  same_words(as_bytes(before), as_bytes(fixture.arena), 6, 1),
              "unused pages are unchanged");

  const auto appended = edgellm::spike::paged_kv::read_direct(
      fixture, fixture.table_a, 32, fixture.valid_len_a_after);
  check.check(appended.has_value(), "appended position is readable");
  if (appended.has_value()) {
    bool same = true;
    for (std::uint32_t lane = 0;
         same && lane < edgellm::spike::paged_kv::kHeadDim; ++lane) {
      same = appended->k[lane] == fixture.append.k[lane] &&
             appended->v[lane] == fixture.append.v[lane];
    }
    check.check(same, "appended K/V round-trips through physical addressing");
  }

  const auto contiguous = edgellm::spike::paged_kv::read_contiguous(
      fixture, 32, fixture.valid_len_a_after);
  check.check(contiguous.has_value() && contiguous->v[0] == 2.0,
              "contiguous reader still resolves position 32 to page 2");
  check.check(!contiguous.has_value() ||
                  contiguous->v[0] != fixture.append.v[0],
              "contiguous mutation is caught by the append assertion");
}

void test_oracle_anchors(Checker &check) {
  auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const auto old_rows = edgellm::spike::paged_kv::gather_direct(
      fixture, fixture.table_a, fixture.valid_len_a_before);
  const double old_lane =
      edgellm::spike::paged_kv::dense_oracle(old_rows, fixture.query)[0];
  check.close(old_lane, 3.816321321, 1e-8, "dense oracle old A V[0]");
  const auto old_gpu_lane =
      edgellm::spike::paged_kv::dense_oracle(old_rows, fixture.query);
  for (std::uint32_t lane = 0; lane < edgellm::spike::paged_kv::kHeadDim;
       ++lane) {
    check.check(std::isfinite(old_gpu_lane[lane]),
                "dense oracle old A output is finite");
  }

  const auto append_error = edgellm::spike::paged_kv::write_private(
      fixture, fixture.table_a, fixture.table_b, fixture.valid_len_a_before,
      fixture.append);
  check.check(!append_error.has_value(), "append before new-A oracle");
  const auto new_rows = edgellm::spike::paged_kv::gather_direct(
      fixture, fixture.table_a, fixture.valid_len_a_after);
  const double new_lane =
      edgellm::spike::paged_kv::dense_oracle(new_rows, fixture.query)[0];
  check.close(new_lane, 3.973954525, 1e-8, "dense oracle new A V[0]");

  const auto b_rows = edgellm::spike::paged_kv::gather_direct(
      fixture, fixture.table_b, fixture.valid_len_b);
  const double b_lane =
      edgellm::spike::paged_kv::dense_oracle(b_rows, fixture.query)[0];
  check.close(b_lane, 3.921428234, 1e-8, "dense oracle B V[0]");
}

void test_extra_write_detected(Checker &check) {
  auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const std::vector<std::byte> baseline = fixture.arena;
  const auto error = edgellm::spike::paged_kv::write_private(
      fixture, fixture.table_a, fixture.table_b, fixture.valid_len_a_before,
      fixture.append);
  check.check(!error.has_value(), "append before mutation control");
  auto bytes = as_bytes(fixture.arena);

  const std::size_t guard_word = edgellm::spike::paged_kv::page_word_base(1);
  edgellm::spike::paged_kv::store_word(bytes, guard_word, 0xdeadbeefU);
  auto changed = edgellm::spike::paged_kv::changed_words(
      as_bytes(baseline), as_bytes(fixture.arena));
  check.check(changed.size() == 9 && contains_word(changed, guard_word),
              "an extra guard write is detected as a ninth word");
  check.check(!edgellm::spike::paged_kv::guards_intact(fixture),
              "an extra guard write fails the guard assertion");
  edgellm::spike::paged_kv::store_word(
      bytes, guard_word, edgellm::spike::paged_kv::kGuardBeforeWord);

  const std::size_t adjacent_word =
      edgellm::spike::paged_kv::slot_word_offset(1, 1);
  edgellm::spike::paged_kv::store_float(bytes, adjacent_word, 42.0F);
  changed = edgellm::spike::paged_kv::changed_words(as_bytes(baseline),
                                                    as_bytes(fixture.arena));
  check.check(changed.size() == 9 && contains_word(changed, adjacent_word),
              "a write into the next slot is detected as a ninth word");
}

void test_poisoned_masked_slot(Checker &check) {
  auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  auto bytes = as_bytes(fixture.arena);
  const std::size_t masked_word =
      edgellm::spike::paged_kv::slot_word_offset(1, 0);
  edgellm::spike::paged_kv::store_float(
      bytes, masked_word, std::numeric_limits<float>::quiet_NaN());
  const auto rows = edgellm::spike::paged_kv::gather_direct(
      fixture, fixture.table_a, fixture.valid_len_a_before);
  const double lane =
      edgellm::spike::paged_kv::dense_oracle(rows, fixture.query)[0];
  check.close(lane, 3.816321321, 1e-8,
              "poisoned masked slot does not affect old A");
  check.check(!edgellm::spike::paged_kv::read_direct(
                   fixture, fixture.table_a, 32, fixture.valid_len_a_before)
                   .has_value(),
              "poisoned slot stays masked at valid_len 32");
  const auto visible = edgellm::spike::paged_kv::read_direct(
      fixture, fixture.table_a, 32, fixture.valid_len_a_after);
  check.check(visible.has_value() && std::isnan(visible->k[0]),
              "the poisoned slot would be read if the length admitted it");
}

void test_reversed_permutation(Checker &check) {
  auto fixture = edgellm::spike::paged_kv::build_fixture(8);
  const std::vector<std::byte> before = fixture.arena;
  const auto error = edgellm::spike::paged_kv::write_private(
      fixture, fixture.reversed_a, fixture.reversed_b,
      fixture.valid_len_a_before, fixture.append);
  check.check(!error.has_value(), "reversed append is accepted");
  const auto offsets = edgellm::spike::paged_kv::append_word_offsets(
      fixture.reversed_a, fixture.valid_len_a_before);
  const auto changed = edgellm::spike::paged_kv::changed_words(
      as_bytes(before), as_bytes(fixture.arena));
  bool exact = changed.size() == offsets.size();
  for (std::size_t index = 0; exact && index < offsets.size(); ++index) {
    exact = changed[index] == offsets[index];
  }
  check.check(exact, "reversed append changes exactly page 7 slot 0");
  check.check(edgellm::spike::paged_kv::guards_intact(fixture),
              "reversed append preserves every guard");
  check.check(same_words(as_bytes(before), as_bytes(fixture.arena), 1, 1),
              "reversed B private tail page 1 is unchanged");
  check.check(same_words(as_bytes(before), as_bytes(fixture.arena), 2, 1) &&
                  same_words(as_bytes(before), as_bytes(fixture.arena), 5, 1),
              "reversed shared pages are unchanged");

  // Explicitly concatenate the expected physical page order; this does not
  // reuse gather_direct or the host read path.
  std::vector<TokenKv> expected;
  for (const std::uint32_t page : {5U, 2U}) {
    for (std::uint32_t slot = 0; slot < 16; ++slot) {
      expected.push_back(read_token(fixture, page, slot));
    }
  }
  expected.push_back(read_token(fixture, 1, 0));
  const auto rows = edgellm::spike::paged_kv::gather_direct(
      fixture, fixture.reversed_b, fixture.valid_len_b);
  bool same_rows = rows.size() == expected.size();
  for (std::size_t index = 0; same_rows && index < rows.size(); ++index) {
    for (std::uint32_t lane = 0; same_rows && lane < 4; ++lane) {
      same_rows = rows[index].k[lane] == expected[index].k[lane] &&
                  rows[index].v[lane] == expected[index].v[lane];
    }
  }
  check.check(same_rows, "reversed B gathers the explicit page order 5, 2, 1");
}

} // namespace

int main() {
  Checker check;
  test_contiguous_control(check);
  test_direct_sentinels(check);
  test_length_and_bounds(check);
  test_shared_write_rejected(check);
  test_private_append_exact_diff(check);
  test_oracle_anchors(check);
  test_extra_write_detected(check);
  test_poisoned_masked_slot(check);
  test_reversed_permutation(check);
  return check.finish();
}
