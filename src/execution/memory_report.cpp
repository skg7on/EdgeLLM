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

#include "execution/memory_report.hpp"

#include <cstdint>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace edgellm {
namespace {

[[nodiscard]] Error invalid(const char *context) {
  return Error(StatusCode::invalid_argument, context);
}

[[nodiscard]] Error mismatch(const char *context) {
  return Error(StatusCode::abi_mismatch, context);
}

[[nodiscard]] bool known_change_kind(std::uint32_t kind) noexcept {
  return kind >= ELLM_MEMORY_CHANGE_ALLOCATION &&
         kind <= ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE;
}

[[nodiscard]] constexpr std::uint32_t known_sample_mask() noexcept {
  return ELLM_MEMORY_SAMPLE_ACTIVE | ELLM_MEMORY_SAMPLE_CACHE |
         ELLM_MEMORY_SAMPLE_PEAK | ELLM_MEMORY_SAMPLE_OWNED_DEVICE |
         ELLM_MEMORY_SAMPLE_RETAINED | ELLM_MEMORY_SAMPLE_RESERVED_ENVELOPE |
         ELLM_MEMORY_SAMPLE_PROCESS_FOOTPRINT | ELLM_MEMORY_SAMPLE_PRESSURE |
         ELLM_MEMORY_SAMPLE_SWAP;
}

[[nodiscard]] Result<std::string> copy_path(const char *data,
                                            std::uint64_t size) {
  if (data == nullptr || size == 0) {
    return fail<std::string>(invalid("memory report: empty model path"));
  }
  if (size > MemoryReport::kMaxPathBytes) {
    return fail<std::string>(
        Error(StatusCode::resource_exhausted,
              "memory report: model path exceeds bounded storage"));
  }
  try {
    return ok(std::string(data, static_cast<std::size_t>(size)));
  } catch (const std::bad_alloc &) {
    return fail<std::string>(Error(StatusCode::resource_exhausted,
                                   "memory report: path allocation failed"));
  }
}

} // namespace

Result<MemoryReport> MemoryReport::from(const ellm_memory_report_desc &desc) {
  if (ellm_check_header(&desc.base.header, static_cast<std::uint32_t>(sizeof(
                                               ellm_memory_report_desc))) !=
      ELLM_STATUS_OK) {
    return fail<MemoryReport>(mismatch("memory report: descriptor header"));
  }
  if (desc.reserved != 0) {
    return fail<MemoryReport>(
        invalid("memory report: reserved descriptor word is not zero"));
  }
  const ellm_handle device = desc.base.device;
  if (device == ELLM_HANDLE_INVALID ||
      ellm_handle_kind(device) != ELLM_HANDLE_DEVICE) {
    return fail<MemoryReport>(
        invalid("memory report: device handle is not a device"));
  }
  const std::uint32_t owner = ellm_handle_owner(device);

  MemoryReport report;
  report.device_ = device;

  switch (desc.tag) {
  case ELLM_MEMORY_REPORT_QUOTE_LOAD: {
    report.kind_ = Kind::quote_load;
    if (desc.source == nullptr || desc.estimate_out == nullptr) {
      return fail<MemoryReport>(
          invalid("memory report: quote_load requires source and estimate"));
    }
    if (ellm_check_header(&desc.source->header,
                          static_cast<std::uint32_t>(
                              sizeof(ellm_model_source))) != ELLM_STATUS_OK) {
      return fail<MemoryReport>(mismatch("memory report: model source header"));
    }
    if (ellm_check_header(&desc.estimate_out->header,
                          static_cast<std::uint32_t>(sizeof(
                              ellm_memory_estimate))) != ELLM_STATUS_OK) {
      return fail<MemoryReport>(mismatch("memory report: estimate header"));
    }
    auto manifest =
        copy_path(desc.source->manifest_path, desc.source->manifest_path_size);
    if (!manifest) {
      return fail<MemoryReport>(manifest.error());
    }
    auto fixture =
        copy_path(desc.source->fixture_path, desc.source->fixture_path_size);
    if (!fixture) {
      return fail<MemoryReport>(fixture.error());
    }
    report.manifest_path_ = std::move(manifest).value();
    report.fixture_path_ = std::move(fixture).value();
    report.quote_.extra_resident_bytes = desc.estimate_out->resident_delta;
    report.quote_.extra_peak_temp_bytes = desc.estimate_out->temporary_peak;
    report.quote_.required_free_slots = desc.estimate_out->slots;
    report.quote_.confidence_margin = desc.estimate_out->margin;
    return ok(std::move(report));
  }
  case ELLM_MEMORY_REPORT_CHANGES: {
    report.kind_ = Kind::changes;
    if (desc.change_count_out == nullptr) {
      return fail<MemoryReport>(
          invalid("memory report: changes requires change_count_out"));
    }
    const std::uint64_t count = *desc.change_count_out;
    if (desc.change_capacity != 0 && desc.changes == nullptr) {
      return fail<MemoryReport>(
          invalid("memory report: change buffer null with nonzero capacity"));
    }
    if (count > desc.change_capacity ||
        (count != 0 && desc.changes == nullptr)) {
      return fail<MemoryReport>(
          invalid("memory report: change count exceeds capacity"));
    }
    if (count > kMaxChanges) {
      return fail<MemoryReport>(
          Error(StatusCode::resource_exhausted,
                "memory report: change batch exceeds bounded storage"));
    }
    report.acknowledged_serial_ = desc.acknowledged_serial;
    std::uint64_t previous_serial = desc.acknowledged_serial;
    std::uint64_t lifetime = 0;
    bool have_lifetime = false;
    std::vector<Change> copied;
    try {
      copied.reserve(static_cast<std::size_t>(count));
      for (std::uint64_t index = 0; index < count; ++index) {
        const ellm_memory_change &raw = desc.changes[index];
        if (raw.reserved != 0) {
          return fail<MemoryReport>(
              invalid("memory report: change reserved word is not zero"));
        }
        if (!known_change_kind(raw.kind)) {
          return fail<MemoryReport>(
              invalid("memory report: unknown change kind"));
        }
        if (raw.class_id >
            static_cast<std::uint32_t>(AllocationClass::allocator_retained)) {
          return fail<MemoryReport>(
              invalid("memory report: unknown allocation class"));
        }
        if (raw.generation == 0 || raw.device_lifetime == 0) {
          return fail<MemoryReport>(
              invalid("memory report: zero generation or device lifetime"));
        }
        if (!have_lifetime) {
          lifetime = raw.device_lifetime;
          have_lifetime = true;
        } else if (raw.device_lifetime != lifetime) {
          return fail<MemoryReport>(
              invalid("memory report: mixed device lifetimes in one batch"));
        }
        if (raw.serial <= previous_serial) {
          return fail<MemoryReport>(invalid(
              "memory report: serials are not strictly increasing past the "
              "acknowledged serial"));
        }
        previous_serial = raw.serial;
        if (raw.subject == ELLM_HANDLE_INVALID ||
            ellm_handle_kind(raw.subject) == ELLM_HANDLE_NONE ||
            ellm_handle_kind(raw.subject) > ELLM_HANDLE_RESULT ||
            ellm_handle_owner(raw.subject) != owner) {
          return fail<MemoryReport>(
              invalid("memory report: change subject is not owned by the "
                      "reporting device"));
        }
        Change change;
        change.serial = raw.serial;
        change.device_lifetime = raw.device_lifetime;
        change.subject = raw.subject;
        change.subject_serial = raw.subject_serial;
        change.backing =
            AllocationId{raw.domain, raw.arena, raw.index, raw.generation};
        change.kind = raw.kind;
        change.cls = static_cast<AllocationClass>(raw.class_id);
        change.capacity_bytes = raw.capacity_bytes;
        copied.push_back(change);
      }
    } catch (const std::bad_alloc &) {
      return fail<MemoryReport>(Error(StatusCode::resource_exhausted,
                                      "memory report: change copy failed"));
    }
    report.changes_ = std::move(copied);
    return ok(std::move(report));
  }
  case ELLM_MEMORY_REPORT_SAMPLE: {
    report.kind_ = Kind::sample;
    if (desc.sample_out == nullptr) {
      return fail<MemoryReport>(
          invalid("memory report: sample requires sample_out"));
    }
    const ellm_memory_sample &raw = *desc.sample_out;
    if (ellm_check_header(&raw.header, static_cast<std::uint32_t>(
                                           sizeof(ellm_memory_sample))) !=
        ELLM_STATUS_OK) {
      return fail<MemoryReport>(mismatch("memory report: sample header"));
    }
    if ((raw.available & ~known_sample_mask()) != 0) {
      return fail<MemoryReport>(
          invalid("memory report: unknown sample availability bit"));
    }
    const auto unavailable = [&](std::uint32_t flag, std::uint64_t value) {
      return (raw.available & flag) == 0 && value != 0;
    };
    if (unavailable(ELLM_MEMORY_SAMPLE_ACTIVE, raw.active_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_CACHE, raw.cache_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_PEAK, raw.peak_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_OWNED_DEVICE, raw.owned_device_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_RETAINED, raw.retained_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_RESERVED_ENVELOPE, raw.reserved_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_PROCESS_FOOTPRINT,
                    raw.process_footprint_bytes) ||
        unavailable(ELLM_MEMORY_SAMPLE_SWAP, raw.swap_bytes) ||
        ((raw.available & ELLM_MEMORY_SAMPLE_PRESSURE) == 0 &&
         raw.pressure_level != 0)) {
      return fail<MemoryReport>(
          invalid("memory report: unavailable observation carries a value"));
    }
    if (raw.device_lifetime == 0) {
      return fail<MemoryReport>(
          invalid("memory report: sample has no device lifetime"));
    }
    report.sample_.device_lifetime = raw.device_lifetime;
    report.sample_.serial = raw.serial;
    report.sample_.available = raw.available;
    report.sample_.pressure_level = raw.pressure_level;
    report.sample_.active_bytes = raw.active_bytes;
    report.sample_.cache_bytes = raw.cache_bytes;
    report.sample_.peak_bytes = raw.peak_bytes;
    report.sample_.owned_device_bytes = raw.owned_device_bytes;
    report.sample_.retained_bytes = raw.retained_bytes;
    report.sample_.reserved_bytes = raw.reserved_bytes;
    report.sample_.process_footprint_bytes = raw.process_footprint_bytes;
    report.sample_.swap_bytes = raw.swap_bytes;
    return ok(std::move(report));
  }
  default:
    return fail<MemoryReport>(invalid("memory report: unknown descriptor tag"));
  }
}

} // namespace edgellm
