# Source License Headers

**Category:** compliance
**Enforcement:** mandatory — every covered source file MUST carry the header

## Rule

Every source, header, script, and build file committed to this repository MUST
begin with the project license header below. EdgeLLM is licensed under the
Apache License, Version 2.0 (see `LICENSE`); the header carries the full notice
so the licensing terms travel with each file.

The header is fixed text. Copy it verbatim — do not paraphrase, rewrap, or
abbreviate it.

### C/C++ family (`//`)

```cpp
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
```

### Python, CMake, and shell (`#`)

The same text, with each line prefixed by `#` instead of `//`:

```python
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
```

The copyright line names `EdgeLLM contributors` and the year of first
publication. Do not update the year when editing an existing file.

## Covered file types

| Comment syntax | Files |
| --- | --- |
| `//` | `.c` `.cc` `.cpp` `.cxx` `.h` `.hh` `.hpp` `.hxx` `.ipp` `.m` `.mm` `.cu` `.cuh` `.metal` `.td` |
| `#` | `.py` `.pyi` `.sh` `.bash` `.zsh`, every `CMakeLists.txt`, every `*.cmake` |

Adding a new language or source type requires extending this table before its
first file is merged, using the new language's line-comment syntax.

## Placement

- The header is the first content in the file. Only a shebang line (`#!...`) may
  precede it, and only in scripts that use one.
- The header precedes include guards, `#pragma once`, `#include`/`import`
  statements, Python module docstrings, and all build commands.
- Separate the header from the code that follows with exactly one blank line.

## New and modified files

- Every new covered file MUST include the header.
- When a change touches an existing covered file that lacks the header, add it in
  the same commit.
- Do not reformat or reflow header lines. `.clang-format` sets
  `ReflowComments: false` so the block stays byte-identical; changing the
  header's shape is a violation of this rule, not a formatting preference.

## Exemptions

- Documentation and prose: `.md` files, `LICENSE`, `README`, and `docs/`.
- Data and configuration that cannot carry comments: `.json`, `.yaml`, `.yml`,
  `.toml`, `.txt`, and fixtures.
- Vendored third-party code: retain the upstream header; never replace or strip
  it.
- Generated files bearing an explicit "generated — do not edit" marker.
- Binary assets, empty files, and build outputs.

## Enforcement status

**Not automated yet.** `.githooks/pre-commit` calls
`python3 scripts/check-license-headers.py`, but that script does not exist in
the repository, and `core.hooksPath` is not configured. Until the checker is
implemented and the hook enabled, this rule is mandatory but unverified — do not
describe the header as automatically enforced. Implementing the checker is a
tracked follow-up.

## Example

A new C++ header begins:

```cpp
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
```

A new Python script begins:

```python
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

"""Module docstring follows the header."""
```
