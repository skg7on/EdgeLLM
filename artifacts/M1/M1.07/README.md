# M1.07 — Qualify Qwen3 and measure batch-1 native throughput

**Date:** 2026-12-12
**Work package:** M1.07 (issue #17)
**Branch:** `claude/qwen3-qualify-throughput-13e887`
**Contract:** `T-M1-07` (`tests/golden/qwen3_decoder.cpp`, `tests/perf/native_baseline.py`)
**Revision:** `42dce9a`

The Qwen3 recipe — split-half (non-interleaved) RoPE, nonidentity per-head Q/K
RMSNorm applied before RoPE, and an attention width that differs from the hidden
size — is qualified through the native MLX path against a deterministic oracle.
The batch-1 native/reference comparison helper and its runner are added and
contract-tested. The warm batch-1 prefill/decode throughput measurement and the
real-checkpoint parity rows are recorded `NOT_RUN` with their blockers below.
[Raw ctest transcript](ctest.log) · [Gate](gate.json)

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Qwen3 head dimensions (head_dim 16, Hq 8, Hkv 4) | **PASS** | `T-M1-07.qwen3` |
| Attention width 128 != hidden 64 (Qwen3 shape property) | **PASS** | `T-M1-07.qwen3` |
| Nonidentity per-head Q/K norm weights are bound | **PASS** | `T-M1-07.qwen3` |
| Logits and cache roots match the pre-RoPE oracle | **PASS** | `T-M1-07.qwen3` |
| Test catches a missing Q/K norm | **PASS** | disabled-norm run → 55 failures |
| Comparison helper: 0.89 fails, 0.91 meets the 0.90 threshold | **PASS** | `T-M1-07.baseline` |
| Comparison helper rejects mismatched KV dtype / cache / model | **PASS** | `T-M1-07.baseline` |
| Warm batch-1 prefill/decode vs MLX-LM | **NOT_RUN** | see blockers |
| Locked Qwen3-4B real-checkpoint parity | **NOT_RUN** | bfloat16 scales unsupported |
| Locked Qwen2.5 token-ID parity + load/KV bounds | **NOT_RUN** | MLX path not wired to CLI |

## What was produced

| Component | Files |
|---|---|
| Qwen3 synthetic fixture (source) | `fixtures/qwen3/{manifest.json,weights/,oracle/slices.json,tokenizer.json}` |
| Qwen3 single-shard safetensors fixture | `fixtures/qwen3-safetensors/{manifest.json,model.safetensors,model.safetensors.index.json}` |
| Fixture generator (Qwen3 recipe + split-half RoPE) | `tools/oracle/export_fixture.py` |
| Safetensors converter | `tools/convert/make_qwen3_safetensors.py` |
| Qwen3 golden decoder test | `tests/golden/qwen3_decoder.cpp` (`T-M1-07.qwen3`) |
| Native/reference comparison helper + runner | `tools/bench/run_native.py` |
| Comparison contract test | `tests/perf/native_baseline.py` (`T-M1-07.baseline`) |

## Commands

```sh
python3 -I tools/oracle/export_fixture.py verify --manifest fixtures/qwen3/manifest.json --out /tmp/qwen3-check
python3 -I tools/convert/make_qwen3_safetensors.py
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-07'
```

## The Q/K norm is the gate, not the fixture shape

The fixture's `q_norm`/`k_norm` weights are nonidentity (values such as
`1.078`, `0.75`, …), and the oracle applies them per head **before** RoPE. A
missing norm, a norm applied **after** RoPE, or a norm folded over the full
hidden dimension each produce different logits/cache and fail the golden
comparison. The `T-M1-07.qwen3` test asserts the norm weights are nonidentity
so the gate cannot silently pass against all-ones norms.

## Not run and why

- **Batch-1 throughput vs MLX-LM (`NOT_RUN`).** The comparison helper and
  runner are delivered and contract-tested, but the actual measurement needs
  (a) the pinned MLX-LM reference environment (`mlx-lm 0.30.6` per
  `tools/oracle/requirements.lock`), which is not installed, and (b) a batch-1
  benchmark binary that drives the MLX `forward_dense` + `dense_cache` path —
  the installed `generate` CLI currently runs the CPU reference on tiny-gqa.
- **Locked Qwen3-4B (`NOT_RUN`).** The real Qwen3-4B checkpoint uses
  bfloat16 scales/biases, but `AffineConfig` accepts only float16/float32, so
  the native path cannot bind it. bfloat16 scale support is a follow-up.
- **Locked Qwen2.5 token-ID parity (`NOT_RUN`).** The mandatory Qwen2.5
  real-checkpoint parity and load/KV bounds were not exercised; they need the
  MLX path wired into the generation CLI and the real checkpoint acquired.
- **Qwen3-8B (`NOT_RUN`).** No lock or budget; the issue scopes it out until a
  separate lock exists.

## Environment

| Environment | State | Note |
|---|---|---|
| macOS ARM64 (local, M5) | PASS | 53/53 tests pass; `T-M1-07.qwen3` + `T-M1-07.baseline` pass. |
| Linux ARM64 (`ubuntu-24.04-arm`) | NOT_RUN | MLX is Apple-only; the fixture generator and comparison contract are stdlib-only and portable. |
| Real Qwen3-4B / Qwen2.5 throughput | NOT_RUN | Blockers above. |
