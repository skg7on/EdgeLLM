# Language and Style

**Category:** style
**Enforcement:** mandatory — C++20 is the default; C99 is permitted only at the stable ABI boundary

## Rule

EdgeLLM is a C++20 project. All new code MUST be modern, idiomatic C++20
written to current best practice. C99 MUST NOT be used as a general
implementation language.

Choose the C++20 facility whenever one exists:

- Use RAII and smart pointers for ownership; do not write raw `new`/`delete`
  or manual `malloc`/`free` in application code.
- Use `std::span` for non-owning contiguous views, `std::string_view` for
  non-owning strings, `std::array` for fixed-size buffers, and `constexpr`
  where computation can happen at compile time.
- Use `std::optional`, `std::variant`, and explicit result types instead of
  sentinel values or out-parameters for fallible operations.
- Use concepts and templates for generic code; prefer standard algorithms and
  ranges over hand-written loops.
- Keep error handling explicit; do not smuggle failure through C-style return
  codes inside the C++ core.
- Write type-safe code: avoid `void*`, `memcpy`-based reinterpretation, and
  varargs where a typed C++ construct expresses the same intent.

## C99 exception: stable ABI only

C99 is permitted only where a stable ABI requires it — currently the versioned
backend C ABI described in `CLAUDE.md`. In those locations:

- Confine C99 to the ABI surface: ABI headers, `extern "C"` entry points, the
  plugin loader, and backend boundaries that a C client must link against.
- Keep implementation code behind the ABI in C++20; the C boundary is a thin
  opaque-handle layer, not the implementation.
- A vendor SDK whose public API is C may be called through a small C++ wrapper;
  do not let its C idioms spread into core, scheduler, state, planner, or model
  code.
- When a C99 construct is genuinely required by an ABI constraint, document the
  reason next to it (and in the relevant ADR when it changes a public contract).

## Scope

This rule covers `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hh`, `.hpp`, `.hxx`,
`.ipp`, `.m`, `.mm`, `.cu`, `.cuh`, and `.metal` sources, plus any future
compiled source type.
