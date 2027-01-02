Testing and evidence
====================

Test organization
-----------------

The ``tests/`` tree groups tests by purpose:

* ``tests/unit`` — hardware-free C++ invariants.
* ``tests/golden`` — exact inputs and numerical references, including the
  synthetic fixture and Qwen tokenizer vectors.
* ``tests/conformance`` — the same contract run against backends.
* ``tests/integration`` — CLI/engine flows, native Qwen drivers, and installed
  package gates.
* ``tests/perf`` — opt-in hardware measurements.
* ``tests/fault`` — failure injection and lifecycle protocols.
* ``tests/property`` — lifecycle invariants, seeded replay and failure reduction.

CTest labels are ``unit``, ``property``, ``conformance``, ``golden``,
``integration``, ``mlx``, ``perf``, and ``soak``. Test names have the form
``T-Mx.yy.<case>``, where ``Mx.yy`` is the work package that owns them.

Running tests
-------------

Always pass ``--no-tests=error``: a filter that matches zero tests must fail
the run, not pass silently.

.. code-block:: sh

   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M0-01'
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M1-0[567][.]'

Run tests on the preset appropriate to what you changed:

* Portable core, CLI, tokenizer, and fixture changes: debug and release
  presets; CI also runs the four Linux ARM64 presets and Ubuntu x86_64
  presets with MLX disabled.
* MLX backend, dense cache, and Qwen driver changes: macOS debug and release
  with MLX enabled and Metal available.
* Sanitizer-sensitive concurrency or lifecycle changes: ``linux-arm64-asan``
  (ASan + UBSan) and ``linux-arm64-tsan`` on a native Linux ARM64 host.

For the M2.05 test suite, see :doc:`trace-replay`. It includes a runnable
failure fixture and explains how to recover a failing case from CTest.

Qwen-specific cases
-------------------

==========================  =====================================================
Test                        What it checks
==========================  =====================================================
``T-M1-09.resolve``         Content resolution, snapshot/tokenizer conflict rejection
``T-M1-09.tokenizer``       Qwen2.5 NFC/BPE/template and streaming vectors
``T-M1-09.native``          Real Qwen2.5 MLX forward, parity, budget, rollback
``T-M1-09.installed``       Relocated offline Qwen2.5 CLI acceptance
``T-M1-10.bf16``            Qwen3 BF16 replay and historical near-tie control
``T-M1-10.tokenizer``       Qwen3 NFC/BPE/templates/streaming vectors
``T-M1-10.native``          Real Qwen3-4B MLX forward, parity, budget, rollback
``T-M1-10.installed``       Relocated offline Qwen3-4B CLI acceptance
==========================  =====================================================

Portable cases (``T-M1-09.resolve``, ``T-M1-09.tokenizer``,
``T-M1-10.tokenizer``) run with MLX disabled. Native and installed cases need
the locked checkpoints and Metal, provided through
``QWEN25_MODEL_ROOT``/``QWEN25_CASES`` and
``QWEN3_MODEL_ROOT``/``QWEN3_CASES``. A host without the snapshot records
``NOT_RUN`` for those rows.

Fixtures and oracle tooling
---------------------------

Offline Python tooling under ``tools/`` generates and verifies fixtures and
reference outputs, using ``.venv/bin/python`` on macOS. Typical checks:

.. code-block:: sh

   .venv/bin/python -I tests/golden/fixture_contract.py --repo-root .
   .venv/bin/python -m tools.convert.lock_model verify \
     --lock fixtures/manifests/qwen3-4b.json --model-root "$QWEN3_MODEL_ROOT"
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M0-03'

Python never enters the runtime. Any new fixture must store the model
revision, locks, input IDs, tolerance, and top-1 margin needed to reproduce
the comparison. Do not widen frozen tolerances to make a GPU comparison pass.

Evidence rules
--------------

Every work package keeps summary evidence under
``artifacts/Mx/Mx.yy/``:

* ``README.md`` — scope, evidence table, locks/hashes, and reproduction
  commands.
* ``gate.json`` — package decision with rows carrying ``id``,
  ``status``, ``evidence``, and ``reason``.
* ``gate-inputs.json`` — revisions, inputs, and commands needed to reproduce.
* Structured result files (parity, memory, divergence, transcripts).

Evidence states are ``PASS``, ``FAIL``, ``NOT_RUN``, and ``N/A``. Missing
hardware or checkpoints are ``NOT_RUN``, never ``PASS``. Raw logs, traces,
inventories, and environment dumps are pruned once summarized; record the raw
snapshot commit and reproduction commands so pruned files remain retrievable
from git history. Milestone roll-ups live in ``artifacts/Mx/gate.json``.

The gate tooling validates package receipts and writes roll-ups:

.. code-block:: sh

   python3 -I tools/gates/validate.py catalog \
     --catalog configs/gates/v0.1.json
   python3 -I tools/gates/validate.py evaluate \
     --catalog configs/gates/v0.1.json \
     --candidate fixtures/gates/route-c-dense/candidate.json \
     --profile dense-stable --milestone M0
   python3 -I tools/gates/validate.py rollup \
     --catalog configs/gates/v0.1.json \
     --revision "$(git rev-parse HEAD)" \
     --out artifacts/M0/gate.json

Performance claims follow :repo:`docs/adr/0006-benchmark.md`: compare matched
checkpoints, token IDs, KV precision, sampling, warm/cold state, and record
repetitions and raw data. The current batch-1 measurement reports 0.800
prefill and 0.645 decode ratios for Qwen2.5 FP16 KV versus MLX-LM; the
shortfall is preserved for M5.

More detail is in :repo:`docs/implementation/detailed/README.md` and the
high-level execution guide :repo:`docs/design/draft/00-execution-guide.md`.
