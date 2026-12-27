Workflow, style, and contribution rules
=======================================

Work packages and vertical slices
---------------------------------

Work is organized in vertical slices tied to a work package (``Mx.yy``)
defined in :repo:`docs/implementation/detailed/README.md` and its linked
milestone plan. Each package is one epic with narrow pull requests and an
evidence directory under ``artifacts/Mx/Mx.yy/``.

The loop for a work package is:

#. Read the architecture contracts, predecessor ADRs, predecessor evidence,
   and the package acceptance criteria before designing changes.
#. Write or update the failing test or golden fixture first, then run its
   command. A missing implementation or wrong result should explain the
   failure. A CTest filter matching zero tests is an error.
#. Make the smallest implementation that satisfies the test and keeps
   predecessor cases passing.
#. Run the relevant package and regression tests on the affected presets.
#. Record evidence under ``artifacts/Mx/Mx.yy/`` (``README.md``,
   ``gate.json``, ``gate-inputs.json``, structured results) before merging.
#. Update dependent plans, ADRs, capability matrices, and user/developer
   documentation when behavior or interfaces change.

Definition of done
------------------

1. Builds on required targets with C++20; no Python runtime dependency and no
   MLX header in the core.
2. Capability gating, error propagation, cancellation, and buffer ownership
   are tested for new paths.
3. No undocumented change in dtype, context, prompt handling, or sampling
   semantics.
4. Unit and integration tests pass, or an explicit unresolved mandatory
   failure is reported. Experimental capability is default-off.
5. Performance changes include a matched baseline, summarized measurements,
   precision/cache/thermal controls, and a rollback path.
6. Architecture changes are reflected in an ADR, the architecture document,
   public interface comments, and the capability matrix.

Worktree isolation
------------------

Every design or implementation write happens in an isolated git worktree. The
main checkout is for read-only inspection. Create worktrees under
``.claude/worktrees/`` and use kebab-case branch names matching
``<category>/<short-description>``, where ``<category>`` is one of ``docs``,
``feat``, ``fix``, ``refactor``, or ``exp``:

.. code-block:: sh

   git worktree add .claude/worktrees/my-change -b feat/my-change origin/main

Commit incrementally inside the worktree, push the branch, and open a pull
request. After merge, delete the worktree and branch. Delete an abandoned
worktree and branch immediately. The full rule is in
:repo:`.claude/rules/worktree-isolation.md`.

Pull request and commit titles
------------------------------

Pull request titles follow:

.. code-block:: text

   <type>(<scope>): [<task-tag>] <imperative subject>

``<type>`` is one of ``feat``, ``fix``, ``docs``, ``test``, ``refactor``,
``perf``, ``build``, ``ci``, ``chore``, or ``dev``. The scope and task tag are
optional; the task tag comes immediately after the prefix, never at the start.
The subject is lowercase, imperative, with no trailing period, and roughly
within 72 characters. Issue references go at the end in parentheses.

Examples of valid titles:

.. code-block:: text

   feat: [M1.09] add native Qwen2.5 text generation (#92)
   docs: [M1.10] record Qwen3-4B native evidence and support status (#93)
   fix(mlx): [M1.06] validate dense KV byte products and materialize commits

The type reflects the primary change, not the largest diff. See
:repo:`.claude/rules/pr-naming.md`.

License headers
---------------

Every covered source file must begin with the fixed Apache-2.0 project notice
(see :repo:`LICENSE`). Covered types include C/C++ family files and Python,
CMake, and shell files. Copy the header verbatim; do not rewrap or abbreviate
it. Separate it from following code with exactly one blank line. Place it
before include guards, ``#pragma once``, includes, and module docstrings. Only
a shebang may precede it in scripts. Do not update the copyright year when
editing an existing file; the year is the year of first publication. When
touching an existing covered file that lacks the header, add it in the same
commit.

C/C++ family header (``//``):

.. code-block:: cpp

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

Python, CMake, and shell header (``#``): the same text with every line
prefixed by ``#``. Documentation prose (``.md``, ``.rst``), JSON/YAML/toml/txt
data and configuration, vendored third-party code, generated files with an
explicit marker, binary assets, and empty files are exempt. The checker script
is not automated yet, so this rule is enforced by review. Full text:
:repo:`.claude/rules/license-headers.md`.

C++20 and type-driven design
----------------------------

EdgeLLM is C++20; C99 is permitted only at the stable backend C ABI boundary
and in vendor SDK wrappers. Use modern, idiomatic C++20:

* RAII and smart pointers for ownership; no raw ``new``/``delete`` or manual
  ``malloc``/``free`` in application code.
* ``std::span`` and ``std::string_view`` for non-owning views,
  ``std::array`` for fixed buffers, and ``constexpr`` where possible.
* ``std::optional``, ``std::variant``, and explicit ``Result<T>`` types
  instead of sentinel values or C-style error codes in the core.
* Compose fallible value chains with ``Result::and_then`` / ``Result::map``
  from ``include/edgellm/types.hpp`` instead of hand-written error plumbing.
* Return values rather than out-parameters for fallible operations.
* Express invariants in types (private constructor plus ``static
  Result<T> from(...)`` factory or builder) rather than public-field structs
  re-validated by free functions.
* Express shapes and strides with view types instead of hand-computed
  offsets.
* Keep shared parsing/validation/size helpers in one internal header, such as
  ``src/model/manifest_parse.hpp`` or ``src/model/checked_arith.hpp``.

A flat sequence of field-validation guards is acceptable for sequential
parsers; the monadic style is for values composed from fallible sub-results.
MLX headers and link dependencies stay private to the MLX target. Code must
satisfy the checked-in ``.clang-format``; ``T-M0-01.format`` checks it when
``clang-format`` is installed. See :repo:`.claude/rules/language-style.md` and
:repo:`.claude/rules/type-driven-design.md`.

Fail-closed behavior and capability reporting
---------------------------------------------

* Never silently fall back across quantization mode, precision, context
  length, template, or attention semantics. Return a typed error or require
  an explicit documented feature flag.
* Optional or experimental capability is default-off and feature-gated.
* Advertise only capabilities a backend actually passes tests for; a logical
  page is not evidence of physical paged attention.
* Gate evidence states are ``PASS``, ``FAIL``, ``NOT_RUN``, and ``N/A``.
  Missing hardware is ``NOT_RUN``, never ``PASS``.
* Keep summary evidence in ``artifacts/Mx/Mx.yy/`` and prune raw logs,
  traces, and inventories once summarized, recording the raw snapshot commit
  and reproduction commands. See :doc:`testing`.

Architecture changes
--------------------

Changes to architecture contracts, public interfaces, capability matrix, or
benchmarks require an ADR under ``docs/adr/`` and updates to the dependent
plans and architecture documents. Start with
:repo:`docs/adr/0001-platform.md` and read forward.
