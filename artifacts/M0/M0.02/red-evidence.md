# M0.02 red evidence

**Captured:** 2026-11-30
**Preset:** `macos-arm64-debug`
**Commands:**

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-02.golden'
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-02.completion'
```

The first implementation was deliberately incorrect in two places so the
tests had to fail for the reasons the work package cares about:

1. **Numerical adapter:** the GQA SDPA adapter applied an *aligned* causal mask
   (`j <= i`) instead of the causally offset mask (`j <= i + 1`) required by
   the cached-prefix case. The scalar reference still used the offset mask.
2. **Completion adapter:** the completion path treated `async_eval` enqueue
   acceptance as completion and asserted `is_available()` before
   `synchronize()`.

## First numerical difference (`T-M0-02.golden`)

```text
FAIL: gqa_sdpa_causal_offset / B=2,Q=2,explicit mask / float32:
  expected [3.000000, 4.666667, 3.000000, 4.666667, 6.000000, 9.333333, 6.000000, 9.333333]
  observed [2.000000, 3.000000, 2.000000, 3.000000, 4.000000, 6.000000, 4.000000, 6.000000]
  max_abs_error=3.333333
FAIL: gqa_sdpa_causal_offset / B=2,Q=1,explicit mask / float32:
  expected [4.666667, 4.666667, 9.333333, 9.333333]
  observed [2.000000, 2.000000, 4.000000, 4.000000]
  max_abs_error=5.333333
...
golden: 8/72 checks failed
```

The expected values are the independent scalar results: query 0 over keys 0..1
gives `(2+4)/2 = 3`, query 1 over keys 0..2 gives `(2+4+8)/3 = 14/3`, and the
second batch uses `V=[4,8,16]` for `6` and `28/3`. The aligned adapter drops
the first cached key and reports `2` and `3`, which is the exact defect the
offset test exists to catch.

## First completion difference (`T-M0-02.completion`)

```text
FAIL: completion observed immediately after async_eval enqueue
FAIL: completion observed immediately after async_eval enqueue
...
completion: 72 checks, 13 failures
```

`async_eval` returned with the roots in `evaluated` (not `available`) status,
so enqueue acceptance was not a completion observation.

## Resolution

The next commit replaces the aligned mask with the explicit offset mask,
removes the premature availability assertion, and keeps `synchronize()` as the
host completion observation before lease release. `T-M0-02` then passes; see
`README.md` and `environment.json` for the green evidence.
