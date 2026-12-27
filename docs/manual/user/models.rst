Models and checkpoints
======================

Supported profiles
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 26 27 12 15

   * - Profile
     - Checkpoint source
     - Layout and precision
     - Qualified context
     - Template
   * - ``tiny-gqa``
     - Checked into ``fixtures/tiny-gqa``
     - Synthetic affine weights, CPU reference decoder
     - 64
     - Byte-level template
   * - Qwen2.5-1.5B-Instruct
     - ``mlx-community/Qwen2.5-1.5B-Instruct-4bit``
     - 4-bit affine, group 64, FP16 scales/biases and KV; 28 layers, hidden
       1536, 12 Q / 2 KV heads, head dim 128, vocab 151936
     - 2,048
     - Pinned Qwen2.5 chat template
   * - Qwen3-4B
     - ``mlx-community/Qwen3-4B-4bit``
     - 4-bit affine, group 64, BF16 scales/biases and KV; 36 layers, hidden
       2560, 32 Q / 8 KV heads, head dim 128, per-head Q/K RMSNorm, vocab
       151936
     - 2,048
     - Pinned Qwen3 chat template, thinking off by default

The ``tiny-gqa`` fixture is a two-layer grouped-query decoder with explicit
head dims and per-head Q/K RMSNorm. It is deterministic and used by the
portable test suite and the installed CLI smoke path.

Qwen snapshots
--------------

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Model
     - Repository
     - Pinned commit
   * - Qwen2.5-1.5B
     - ``mlx-community/Qwen2.5-1.5B-Instruct-4bit``
     - ``8b403126fc14f14cfc99bb4cfa72ecbc129ea677``
   * - Qwen3-4B
     - ``mlx-community/Qwen3-4B-4bit``
     - ``4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25``

Both checkpoints are Apache-2.0. Download the exact pinned revision from the
Hugging Face Hub using your normal client tooling. The snapshot must stay
unchanged and may be read-only; the CLI does not copy, convert, or rewrite it,
and does not require a ``manifest.json`` inside the model directory.

Verify a local copy with the offline lock tool:

.. code-block:: sh

   .venv/bin/python -m tools.convert.lock_model verify \
     --lock fixtures/manifests/qwen2.5-1.5b-instruct.json \
     --model-root "$QWEN25_MODEL_ROOT"
   .venv/bin/python -m tools.convert.lock_model verify \
     --lock fixtures/manifests/qwen3-4b.json \
     --model-root "$QWEN3_MODEL_ROOT"

The manifest locks file lengths, shard and index identities, tensor inventory,
quantization layout, tokenizer files, and template digests. The CLI resolves
the snapshot by bounding and hashing its raw ``config.json`` and matching the
recorded lock; directory names and architecture strings alone never select a
recipe. A conflicting or altered root fails before any generation.

Template behavior
-----------------

* **Qwen2.5** renders the pinned system policy, the user message, and the
  assistant prefix for a single user turn.
* **Qwen3** renders the pinned Qwen3 template with ``enable_thinking=false``
  by default. The CLI uses the thinking-off form. Both template variants are
  qualified in the tokenizer/native evidence and pinned by hash.

Prompts are tokenized offline in C++ using the verified Unicode 16.0.0 NFC
tables, pinned pretokenizer split rules, byte-level BPE merges, and added-token
handling. Plain ``--tokens`` input without ``--text`` or ``--stop`` does not
open tokenizer files.

Memory behavior
---------------

The CLI tracks a single request ledger and keeps modeled bytes separate from
measured allocator and process metrics:

* **Qwen2.5-1.5B, FP16 KV** — 28,672 bytes per KV slot (all 28 layers). Packed
  weights are about 868 MB; the materialized embedding table is 466,747,392
  bytes and is charged through model lifetime. The 128-slot cache payload is
  3,670,016 bytes and grows to 7,340,032 bytes at 256 slots. The combined
  load + request peak at a 128-token prompt with two new tokens is
  1,347,853,056 modeled bytes.
* **Qwen3-4B, BF16 KV** — 147,456 bytes per KV slot (all 36 layers). Packed
  weights payload is 2,262,920,192 bytes; the materialized embedding is
  777,912,320 bytes. The 128-slot cache is 18,874,368 bytes and 256 slots is
  37,748,736 bytes. Measured combined growth peak was 3,099,122,432 ledger
  bytes, with MLX allocator peak 3,368,025,396 bytes and process maxrss
  2,395,406,336 bytes recorded separately.

Reservations are validated with checked arithmetic before allocation. Failed
growth or cancellation preserves the published cursor, cache contents, and
charges. See :repo:`artifacts/M1/M1.09/README.md`,
:repo:`artifacts/M1/M1.10/README.md`, and the memory summaries in the same
directories for the full evidence.

Unsupported combinations
------------------------

The following are explicit errors, never silent fallbacks:

* Qwen3-8B and any checkpoint without a checked-in lock or native profile.
* Other architectures, attention layouts, RoPE conventions, or quantization
  modes/bits/group sizes/pack orders.
* Wrong scale/bias or KV precision for a profile (for example FP32 KV where
  FP16 or BF16 is required).
* Modified, conflicting, or incomplete snapshots, including a manifest that
  disagrees with the embedded lock, escaping paths, or truncated shards.

The historical M1.07 Qwen3 near-tie was traced to a benchmark prefill
chunk-boundary mismatch, not a model divergence; the frozen replay and matched
15+1 schedule are recorded in :repo:`artifacts/M1/M1.10/divergence.json`.
