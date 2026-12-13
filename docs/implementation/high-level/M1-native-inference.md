# M1 — Native C++ single-request inference

**Weeks 2–4 | Required | Depends M0.01–04 | A loader/API, B model execution, C oracle**

Demonstrate offline text and token-ID generation from unchanged Qwen2.5-1.5B-Instruct and Qwen3-4B snapshots. Verify each model against its own MLX-LM reference and capacity limits.

## M1.01 — Types, status and model schema (A)

**Targets:** `include/edgellm/types.hpp`, `src/model/{spec,registry}.cpp`, `src/weights/manifest.cpp`.

Define fixed-width IDs, checked shape arithmetic, status categories and project `Result<T>` (C++20, not `std::expected`). ModelSpec fields: hidden/layer/head/KV-head sizes, explicit head_dim, FFN, norm eps, RoPE type/base, tie flags, vocab, context, attention bias and dtype, quant descriptor per tensor. Enforce head divisibility and supported variants; do not infer unknown rope scaling or attention type. Parse config with limits; distinguish Qwen2.5 and Qwen3 Q/K head norms and biases. Model factory resolves explicit model type. Validate complete tensor inventory, optional/tied tensors, shape consistency, dtype, packed word layout and scale/bias shapes. Detect overflow before multiplication. Use canonical manifest digest for cache identity.

**T-M1-01:** golden config parse; unknown architecture, quant format, duplicate tensor, shape overflow, unsupported RoPE and context invalidity all reject with field context. CPU and MLX consume identical ModelSpec.

## M1.02 — Safe checkpoint and weight loader (A/B; M1.01)

**Targets:** `src/weights/{safetensors,loader,weight_manifest}.cpp`, `backends/mlx/model/weights.cpp`.

Read safetensors length/header safely; cap header bytes; validate offsets monotonic/nonoverlap (or explicit alias), exact data bounds, shape product vs dtype bytes, shard index, canonical root path. Check hashes once per install or policy; fail on missing files, no pickle/remote code. Load validated shard tensors through supported MLX API or explicit copy with accounted memory; avoid duplicate full checkpoint residency. Preserve original packed affine weights and scale/bias; do not silently convert quantization or transpose full model. Allow tied embedding/lm-head alias only with proven same semantics. Plan load budget using measured M0 overhead, include staging, report actual residency. On failure unwind partial model by RAII and drain any materialization.

**T-M1-02:** malformed headers, truncated file, overlapping offsets, oversized dimensions, traversal, bad hash, unsupported quant shape; compare tiny unpacked values and quantized matmul; instrument peak during load; repeat load/unload 20 times without live-model leak. Golden checkpoint has complete mapping.

## M1.03 — Reference decoder and numerical oracle (C; M1.01)

**Targets:** `backends/cpu_ref/{tensor,ops,decoder}.cpp`, `tests/golden/`, `tools/oracle/compare.py`.

Implement float32 small dense tensor operations and independent attention reference using stable softmax, explicit GQA mapping, RoPE convention and causal offset; reference affine dequant scalar path. Include embedding, RMSNorm, Q/K norm when required, attention, residual, SwiGLU and final logits. Cap dimensions; reference is correctness only. Implement tensor comparison with max absolute/relative, RMS error and top-k agreement; numeric tolerances frozen by fixture/dtype in M0, do not widen after regression without explanation. Use top-1 margin diagnostics for near ties. Test mask rows with zero valid keys and explicit behavior (padding rows unused, no NaN output). Reference code must not reuse MLX implementation as its oracle.

**T-M1-03:** tiny model prefill and decode logits against offline MLX-LM export; independent analytic tests for GQA, RoPE offsets and softmax; report numeric error for each layer.

## M1.04 — Native MLX forward implementation (B; M1.01–02)

**Targets:** `backends/mlx/model/{qwen2,linear,attention,decoder}.cpp`, `backends/mlx/runtime/context.cpp`.

Implement operations using pinned MLX C++ calls verified in M0. Tensor shapes initially `[B,Q,H]` hidden, `[B,Hq,Q,D]` queries, `[B,Hkv,Q,D]` key/value. Q/K normalization and biases follow model recipe exactly. RoPE applied to Q/K only, at absolute position; grouped heads use correct head mapping. Use native fast RMSNorm/RoPE/SDPA and quantized linear; do not materialize entire dequantized matrices. Full forward returns only requested last-token logits and updated K/V roots. Use one device owner, avoid per-layer eval/host synchronization. Force explicit evaluation of both logits and cache state before commit; inspect intermediate lazy graph retention. No shape-based silent precision fallback; log actual backend paths.

**T-M1-04:** compare per-layer slices and logits on short/long prompts; split prefill at 1/17/128 tokens vs full; attention Q=1,K>1; unsupported shapes reject. Trace confirms no unnecessary host sync within layer loop. Real Qwen2.5 model greedy fixture passes.

## M1.05 — Dense cache and token cursor (B/A; M1.04)

**Targets:** `backends/mlx/cache/dense_cache.cpp`, `src/state/sequence_cursor.cpp`, `tests/integration/dense_cache.cpp`.

Implement per-session contiguous K/V storage with explicit committed length and reserved capacity; grow geometrically or bounded chunks (measure actual copies), max context from manifest/config. Reserve old+new allocation peak before growth, account slice/copy staging; avoid unbounded concat graph. Keep padded capacity outside mask. On append, backend receives old C and q tokens, constructs candidate state; evaluate roots; publish only after successful completion. When functional updates create replacement array keep old root until candidate completion; error invalidates/rebuilds if old state cannot be proven intact. Cursor rule: after prompt of p tokens, C=p, first sampled token emitted but not computed; next step input is sampled token at position p. Final EOS/output-limit does not perform gratuitous forward. Retain known token history independently of KV; invalid cache may recompute without re-emitting old output.

**T-M1-05:** one/two/multi-chunk equivalence, position and cursor at boundaries 0/1/15/16/17/127/128/129; cache growth and mask tests; injected failure retains old state or invalidates explicitly; no duplicate output; profile bytes copied per growth and peak.

## M1.06 — Tokenizer, sampling and CLI (A/C; M1.01, M1.05)

**Targets:** `src/tokenizer/`, `src/sampling/reference.cpp`, `apps/cli/main.cpp`.

Provide token-ID JSON input first, then exact supported tokenizer adapter validated against offline fixtures; unsupported tokenizer/template explicit error. Bounded input bytes and token counts. Stream UTF-8 incremental decode with pending bytes and token-spanning stop strings; document whether stop tokens included. Implement greedy tie-break by token ID, temperature/top-k/top-p stable reference with per-request seeded RNG; validate parameters and NaN/all-masked handling. Initially transfer only selected logits row for CPU sampling, no full prompt logits. For reproducible fixture use greedy and deterministic count mode. CLI loads one model, prints tokens/text, stats to separate stderr/JSON; cancellation and error exit statuses.

**T-M1-06** Require atomic cache/cursor publication, explicit KV dtype and candidate validation before the first real-model caller. Verify invalid steps preserve committed state, then exercise seeded sampling, EOS/stop and UTF-8 streaming on the installed CLI.

## M1.07 — Real Qwen2.5 integration and benchmark (B/C; M1.04–06)

Qualify real Qwen2.5 logits, cursor progression and streamed token IDs against the pinned oracle. Profile warm prefill/decode, cold startup and peak memory on the installed runtime. Preserve the Qwen3 synthetic test and real BF16 failure for M1.10.

**T-M1-07** Require real Qwen2.5 parity and report each batch-1 prefill/decode ratio against the ≥90% matched MLX-LM target. Include raw runs, sample counts and peak memory.

## M1.08 — Native MLX GPU trace (B/C, M1.04)

**T-M1-08.trace** records kernel attribution on the tiny packed projection fixture. Preserve its historical evidence separately from real-model qualification.

## M1.09 — Native Qwen2.5 text generation (A/B/C, M0.03, M1.02, M1.06–07)

Resolve the unmodified local snapshot against the pinned locks. Verify native NFC, BPE, added tokens, chat template and incremental UTF-8 rendering. Run the installed CLI through native MLX with the original 4-bit weights and FP16 KV.

**T-M1-09** requires exact prompt and generated IDs, output bytes and finish reason for text and token input. Test relocation without Python, altered resources, cancellation and load/KV bounds.

## M1.10 — Native Qwen3-4B inference and text generation (A/B/C, M0.03, M1.07, M1.09)

Reuse the verified interfaces with the Qwen3 template and BF16 profile. Preserve the explicit head dimension and pre-RoPE Q/K normalization. Reproduce and fix the divergent greedy decode with the original inputs and frozen tolerances.

**T-M1-10** requires independent real-checkpoint logits, KV, exact greedy and rendered output parity, both template variants, default thinking off, installed CLI and capacity evidence. A synthetic fixture alone cannot qualify this model.

### Gate M1

Require verified logits and cache semantics, safe weight loading, native installed text and token-ID generation, measured memory and no Python runtime. Require M1.09 for Qwen2.5 and M1.10 for Qwen3-4B. Preserve independent model decisions and hand measured performance misses to M5. Deliver model mappings, goldens, benchmark data and the native binary.
