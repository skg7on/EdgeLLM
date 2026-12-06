# Type-Driven Design

**Category:** style
**Enforcement:** mandatory — new code MUST express invariants and composition in the type system, not just use C++ containers

## Rule

EdgeLLM is a C++20 project, and "C++20" means the abstraction facilities, not
only the standard containers. Using `std::vector`/`std::optional`/`std::span`
as *storage* is necessary but not sufficient: the same discipline applies to how
a type's invariants and a function's error handling are expressed. Code that
only swaps C arrays for `std::vector` while keeping C-style structure is the
"anemic structs + free functions" anti-pattern this rule forbids.

Five concrete requirements, in priority order:

1. **Valid-by-construction types.** When a value has an invariant (a config the
   backend can lower, a size that fits a limit, a range that must hold), enforce
   it in the type: a private constructor plus a `static Result<T> from(...)`
   factory, or a builder that only ever yields a valid object. Do not represent
   invalid states as public fields and re-validate with a separate free function
   at each boundary — an object that exists must already satisfy its invariant.

2. **Compose `Result` with combinators.** For a value-returning fallible chain,
   use `Result::and_then` / `Result::map` (in `include/edgellm/types.hpp`) so the
   error propagates automatically. Do not hand-write
   `if (!x) return fail(x.error())` where a composition reads as one pipeline.

3. **Return values, not out-parameters.** A fallible operation returns
   `Result<T>` or `std::optional<T>`. Do not smuggle success through a
   `Status f(..., T& out)` out-parameter when the value could be the return.

4. **Type-driven views over raw indexing.** Express a buffer's shape and stride
   in a view type (`std::span`, `std::mdspan`) instead of hand-computed
   `[(a*b+c)*d+e]` offsets, so the shape lives in the type and out-of-bounds is
   caught rather than re-derived by every reader.

5. **Single-source the shared helpers.** Identical parsing / validation / size
   helpers shared across modules live once in a shared internal header —
   `src/model/manifest_parse.hpp` is the established home — not copy-pasted per
   translation unit.

## When not to over-apply

C++20 has no `?` operator, so a long *sequential* field parser or validator is
correctly written as a flat sequence of
`if (!x) return fail<...>(x.error());` guards, each with explicit error context.
Do not force such code into nested `and_then` lambdas. The monadic style buys
clarity only where a function returns a value *composed* from fallible
sub-results, not where it assigns many fields to a mutable result object.

## Examples

Valid-by-construction — `backends/mlx/model/decoder.hpp`: the MLX lowerability
check is an `AffineConfig` with a private constructor and
`AffineConfig::from(spec)`; a `QuantizedLinear` holds a validated
`AffineConfig`, so it cannot carry `group_size == 0`.

Result composition — `backends/mlx/model/qwen2.cpp`:

```cpp
return AffineConfig::from(spec.quantization)
    .and_then([&](AffineConfig quant) {
      return build_model(spec, weights, std::move(quant));
    });
```

Shared helpers — `src/model/manifest_parse.hpp` is the single home for the
`invalid`/`unsupported`/`exhausted` error factories, the JSON field readers,
the dtype helpers, and `checked_mul`/`checked_add`.

## Scope

Covers `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hh`, `.hpp`, `.hxx`, `.ipp`, `.m`,
`.mm`, `.cu`, `.cuh`, and `.metal` sources. The C11 ABI boundary
(`include/edgellm/backend/abi.h`) is exempt for the reasons in
`language-style.md`.

## Enforcement

**Not automated.** Reviewers check for free validation functions paired with
public-field structs, out-parameters, and hand-composed error plumbing. The
`Result` combinators in `include/edgellm/types.hpp` are the enabled mechanism;
use them rather than re-implementing error propagation.
