#!/usr/bin/env python3
# Copyright 2026 EdgeLLM contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate the compact Unicode NFC tables used by the offline Qwen tokenizer."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def build_tables():
    decompositions = []
    pool = []
    compositions = []
    combining = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        ccc = unicodedata.combining(ch)
        if ccc:
            combining.append((cp, ccc))
        if 0xAC00 <= cp <= 0xD7A3:
            continue
        nfd = unicodedata.normalize("NFD", ch)
        if nfd != ch:
            values = [ord(item) for item in nfd]
            decompositions.append((cp, len(pool), len(values)))
            pool.extend(values)
        if (len(nfd) == 2 and
                unicodedata.normalize("NFC", nfd) == ch):
            compositions.append((ord(nfd[0]), ord(nfd[1]), cp))
    compositions.sort(key=lambda item: (item[0], item[1]))
    return decompositions, pool, compositions, combining


def category_ranges(prefixes):
    ranges = []
    start = None
    previous = None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        if unicodedata.category(chr(cp))[0] in prefixes:
            if start is None:
                start = cp
            previous = cp
        elif start is not None:
            ranges.append((start, previous))
            start = None
            previous = None
    if start is not None:
        ranges.append((start, previous))
    return ranges


def emit(tables, output):
    decompositions, pool, compositions, combining = tables
    letters = category_ranges("L")
    numbers = category_ranges("N")
    lines = [
        "// Generated from Unicode 16.0.0 data by "
        "tools/convert/generate_unicode_nfc.py; do not edit.",
        "// SPDX-License-Identifier: Unicode-3.0",
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace edgellm::unicode_data {",
        "",
        "struct Decomposition {",
        "  std::uint32_t code_point;",
        "  std::uint32_t offset;",
        "  std::uint16_t length;",
        "};",
        "",
        "struct Composition {",
        "  std::uint32_t first;",
        "  std::uint32_t second;",
        "  std::uint32_t composite;",
        "};",
        "",
        "struct CombiningClass {",
        "  std::uint32_t code_point;",
        "  std::uint8_t value;",
        "};",
        "",
        "struct CodePointRange {",
        "  std::uint32_t first;",
        "  std::uint32_t last;",
        "};",
        "",
        "inline constexpr std::uint32_t kDecompositionPool[] = {",
    ]
    for index in range(0, len(pool), 12):
        lines.append("    " + ", ".join(f"0x{value:05x}u" for value in pool[index:index + 12]) + ",")
    lines += ["};", "", "inline constexpr Decomposition kDecompositions[] = {"]
    for cp, offset, length in decompositions:
        lines.append(f"    {{0x{cp:05x}u, {offset}u, {length}u}},")
    lines += ["};", "", "inline constexpr Composition kCompositions[] = {"]
    for first, second, composite in compositions:
        lines.append(f"    {{0x{first:05x}u, 0x{second:05x}u, 0x{composite:05x}u}},")
    lines += ["};", "", "inline constexpr CombiningClass kCombiningClasses[] = {"]
    for cp, value in combining:
        lines.append(f"    {{0x{cp:05x}u, {value}u}},")
    lines += ["};", "", "inline constexpr CodePointRange kLetterRanges[] = {"]
    for first, last in letters:
        lines.append(f"    {{0x{first:05x}u, 0x{last:05x}u}},")
    lines += ["};", "", "inline constexpr CodePointRange kNumberRanges[] = {"]
    for first, last in numbers:
        lines.append(f"    {{0x{first:05x}u, 0x{last:05x}u}},")
    lines += [
        "};",
        "",
        "inline constexpr std::size_t kDecompositionCount =",
        "    sizeof(kDecompositions) / sizeof(kDecompositions[0]);",
        "inline constexpr std::size_t kCompositionCount =",
        "    sizeof(kCompositions) / sizeof(kCompositions[0]);",
        "inline constexpr std::size_t kCombiningClassCount =",
        "    sizeof(kCombiningClasses) / sizeof(kCombiningClasses[0]);",
        "inline constexpr std::size_t kLetterRangeCount =",
        "    sizeof(kLetterRanges) / sizeof(kLetterRanges[0]);",
        "inline constexpr std::size_t kNumberRangeCount =",
        "    sizeof(kNumberRanges) / sizeof(kNumberRanges[0]);",
        "",
        "} // namespace edgellm::unicode_data",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")
    return {
        "decompositions": len(decompositions),
        "pool_entries": len(pool),
        "compositions": len(compositions),
        "combining_classes": len(combining),
        "letter_ranges": len(letters),
        "number_ranges": len(numbers),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = emit(build_tables(), args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"unicode_version": unicodedata.unidata_version,
                      "output_sha256": digest, **counts}, sort_keys=True))


if __name__ == "__main__":
    main()
