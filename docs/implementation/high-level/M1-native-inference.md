# M1 — Native C++ single-request inference

**Weeks 2–4 | Required | Depends M0.01–04 | A loader/API, B model execution, C oracle**

Goal: demonstrate end-to-end native inference with the same model and quantized weights as MLX-LM. No scheduler batching or physical paging needed. First produce tiny CPU numerical reference, then real MLX model. Week 2 loader/reference, week 3 full forward/cache, week 4 generation/Qwen3 and benchmark.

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

**T-M1-06:** exact tokenizer parity on fixtures; incremental UTF-8 and stop tests; EOS/max-new=0, seed reproducibility independent of request order, top-p distribution sanity, invalid sampling rejection. `--tokens` path needs no tokenizer dependency. Python absent in runtime linkage.

## M1.07 — Qwen3 integration and benchmark (B/C; M1.04–06)

Add Qwen3-4B architecture recipe with explicit Q/K norms, head dimensions and checkpoint differences; 8B only if budget allows; Llama second family after parity or defer explicitly. Profile prefill and decode separately, same checkpoint/precision and prompt/output lengths as M0. Warm and cold reports; inspect SDPA/quantized matvec dispatch, allocator growth and host readback. Fix correctness before performance; do not claim 90% if workload differs. If throughput falls below target, attribute to graph dispatch, copies, sampling or kernels and create M5 backlog.

**T-M1-07:** real Qwen2.5 and nominated Qwen3 fixture parity (if Qwen3 not available, narrow release matrix explicitly); batch-1 decode/prefill target ≥90% matched MLX-LM on nominated profiles, memory within configured cap/reserve, no OOM crash. Raw benchmark and variance included.

### Gate M1

Required: native Qwen2.5 inference, verified logits/cache semantics, safe weight loading, token-ID CLI, memory telemetry and no Python runtime. Text tokenizer and Qwen3 support only advertised where tested. Performance target reported separately from correctness; if missed, corrective M5 work and release exception decision required. Deliver model mapping docs, golden report, benchmark CSV and runnable native binary.
