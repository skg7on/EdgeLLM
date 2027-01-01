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

#include "state/allocator.hpp"

#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>

#include "model/checked_arith.hpp"

namespace edgellm {
Result<ReleaseProof> ReleaseProof::from(AllocationId id, ReleaseClaims claims) {
  if (id.generation == 0) {
    return fail<ReleaseProof>(
        Error(StatusCode::invalid_argument,
              "release proof: allocation generation must be positive"));
  }
  if (!claims.fenced && !claims.proven_no_work) {
    return fail<ReleaseProof>(
        Error(StatusCode::invalid_argument,
              "release proof: missing fence or no-work proof"));
  }
  if (!claims.physical_release && !claims.context_destroyed) {
    return fail<ReleaseProof>(Error(
        StatusCode::invalid_argument,
        "release proof: missing physical release or context destruction"));
  }
  return ok(ReleaseProof(id, claims));
}

Result<GraphCache> GraphCache::create(Limits limits) {
  const bool all_zero = limits.max_bytes == 0 && limits.max_entries == 0;
  const bool any_zero = limits.max_bytes == 0 || limits.max_entries == 0;
  if (any_zero && !all_zero) {
    return fail<GraphCache>(Error(
        StatusCode::invalid_argument,
        "graph cache: byte and entry limits must both be zero or positive"));
  }
  if (all_zero) {
    return ok(GraphCache(limits, false));
  }
  if (limits.max_entries > std::numeric_limits<std::size_t>::max()) {
    return fail<GraphCache>(Error(StatusCode::resource_exhausted,
                                  "graph cache: entry limit range"));
  }
  const auto table_bytes = detail::checked_mul(
      limits.max_entries, sizeof(Entry), "graph cache: entry table");
  if (!table_bytes) {
    return fail<GraphCache>(table_bytes.error());
  }
  try {
    GraphCache cache(limits, true);
    cache.entries_.resize(static_cast<std::size_t>(limits.max_entries));
    return ok(std::move(cache));
  } catch (const std::bad_alloc &) {
    return fail<GraphCache>(
        Error(StatusCode::resource_exhausted,
              "graph cache: entry table allocation failed"));
  } catch (const std::length_error &) {
    return fail<GraphCache>(Error(StatusCode::resource_exhausted,
                                  "graph cache: entry table length invalid"));
  }
}

GraphCache::Entry *GraphCache::find(const AllocationId &id) noexcept {
  for (Entry &entry : entries_) {
    if (entry.live && entry.id == id) {
      return &entry;
    }
  }
  return nullptr;
}

const GraphCache::Entry *
GraphCache::find(const AllocationId &id) const noexcept {
  for (const Entry &entry : entries_) {
    if (entry.live && entry.id == id) {
      return &entry;
    }
  }
  return nullptr;
}

Result<void> GraphCache::insert(const AllocationId &id, std::uint64_t bytes) {
  if (!enabled_) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "graph cache: cache is disabled"));
  }
  if (id.generation == 0) {
    return fail<void>(
        Error(StatusCode::invalid_argument,
              "graph cache: allocation generation must be positive"));
  }
  if (find(id) != nullptr) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "graph cache: duplicate entry identity"));
  }
  const auto next_bytes =
      detail::checked_add(bytes_, bytes, "graph cache: cached bytes");
  if (!next_bytes) {
    return fail<void>(next_bytes.error());
  }
  if (next_bytes.value() > limits_.max_bytes ||
      live_entries_ >= limits_.max_entries) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "graph cache: cache limit reached"));
  }
  if (next_order_ == std::numeric_limits<std::uint64_t>::max()) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "graph cache: insertion order overflow"));
  }
  for (Entry &entry : entries_) {
    if (entry.live) {
      continue;
    }
    entry.id = id;
    entry.bytes = bytes;
    entry.leases = 0;
    entry.order = next_order_;
    entry.live = true;
    next_order_ += 1;
    bytes_ = next_bytes.value();
    ++live_entries_;
    return ok();
  }
  return fail<void>(Error(StatusCode::resource_exhausted,
                          "graph cache: entry table exhausted"));
}

Result<void> GraphCache::lease(const AllocationId &id) {
  Entry *entry = find(id);
  if (entry == nullptr) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "graph cache: unknown entry identity"));
  }
  if (entry->leases == std::numeric_limits<std::uint32_t>::max()) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "graph cache: lease count overflow"));
  }
  ++entry->leases;
  return ok();
}

Result<void> GraphCache::unlease(const AllocationId &id) {
  Entry *entry = find(id);
  if (entry == nullptr) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "graph cache: unknown entry identity"));
  }
  if (entry->leases == 0) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "graph cache: entry has no lease"));
  }
  --entry->leases;
  return ok();
}

Result<AllocationId> GraphCache::evict_oldest() {
  if (!enabled_) {
    return fail<AllocationId>(Error(StatusCode::resource_exhausted,
                                    "graph cache: cache is disabled"));
  }
  Entry *victim = nullptr;
  for (Entry &entry : entries_) {
    if (!entry.live || entry.leases != 0) {
      continue;
    }
    if (victim == nullptr || entry.order < victim->order) {
      victim = &entry;
    }
  }
  if (victim == nullptr) {
    return fail<AllocationId>(
        Error(StatusCode::resource_exhausted,
              live_entries_ == 0 ? "graph cache: cache is empty"
                                 : "graph cache: every entry is leased"));
  }
  const AllocationId victim_id = victim->id;
  bytes_ -= victim->bytes;
  --live_entries_;
  *victim = Entry{};
  return ok(victim_id);
}

} // namespace edgellm
