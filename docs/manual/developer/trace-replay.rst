Deterministic trace replay
==========================

Use ``edgellm_trace_replay`` to reproduce a request lifecycle failure, reduce
the sequence of actions that triggers it, or check that two runs of a seeded
workload agree. The tool drives the real engine with a finite-capacity mock
backend and a virtual clock. It needs no model weights, MLX, or GPU.

Build the tool
--------------

Run the examples from the worktree root in the same shell. Choose
``macos-arm64-release`` on Apple silicon or ``linux-arm64-release`` on native
ARM64 Linux. The separate build directory keeps your usual preset settings
intact. The executable belongs to the test build and is omitted from
``cmake --install``.

.. code-block:: sh

   preset=macos-arm64-release
   build=build/trace-replay
   cmake --preset "$preset" -B "$build" -DEDGELLM_TESTS=ON -DEDGELLM_MLX=OFF
   cmake --build "$build" --target edgellm_trace_replay
   tool="$build/edgellm_trace_replay"
   profile=configs/test_profiles/lifecycle.json

Reproduce and reduce a failure
------------------------------

Start with :repo:`tools/trace_replay/examples/illegal-reclaim.json`, or set
``input`` to a saved ``failure.json`` from a campaign. The example injects an
illegal memory reclaim into the observed transitions while a lease is still
active. The fixture's signature identifies the expected violation as
``reclaim_while_leased`` for arrival 1.

.. code-block:: sh

   input=tools/trace_replay/examples/illegal-reclaim.json
   "$tool" replay --profile "$profile" --input "$input"

**Expect exit 1** with ``failure_reproduced=1`` for this example. Run the
next commands separately if your shell stops on nonzero status.

.. code-block:: sh

   reduced="$build/reduced.json"
   "$tool" minimize --profile "$profile" --input "$input" --out "$reduced"
   "$tool" replay --profile "$profile" --input "$reduced"

The minimizer should print ``actions=2 reproduces=1 complete=1`` and exit 0.
It removes actions while preserving the failure signature, then reads back
the output file and checks it again. The two remaining arrivals are targets
of the example's two injections. Removing either would leave a dangling
reference. Replaying the reduced file should reproduce the same failure
and exit 1. Keep the original input and write the reduced case separately.

.. list-table:: How to interpret exit codes
   :header-rows: 1

   * - Exit
     - Meaning
   * - 0
     - Clean replay, successful qualification, or verified reduction.
   * - 1
     - Replay observed a violation or divergence, qualification failed, or
       the reduction was incomplete or failed verification. Check
       ``failure_reproduced=1`` to confirm the specific failure matched.
   * - 2
     - Check arguments, the profile, fixture references and file paths.
       Execution or I/O errors can also return this code.

If replay reports ``invalid fixture``, check that you supplied the profile
used to generate the case. For the example, use
:repo:`configs/test_profiles/lifecycle.json`. A fixture carries a scenario,
a failure signature and
the SHA-256 digest of the canonical profile JSON. The reduced file wraps
the fixture with verification results. Both forms work as ``--input``.

The seven-action example uses the scenario and signature from the M2.05
archive at ``7ca530b`` with the matching profile digest added. The archived
``original-fixture.json`` predates the digest requirement and the current
CLI rejects it.

Run a qualification campaign
----------------------------

Use a fresh output directory for each run so an old failure cannot be
mistaken for a new one.

.. code-block:: sh

   "$tool" qualify --profile "$profile" --out "$build/fixed"

The CLI runs seeds ``1801``, ``2003``, ``2004`` and ``2005`` twice from
independent generator state. Each seed contributes at least 25,000
executed actions. Only the first pass counts toward the 100,000-action
floor. Rejected or skipped inputs, empty polls and internally generated
events do not count.

Read ``$build/fixed/qualification.json`` for the result. ``qualifies`` checks
the action count alone. Check ``ok`` for the overall result, then inspect
``failure_detail``, coverage and each seed's ``inputs_equal``, ``traces_equal``
and digests to locate a discrepancy.

To repeat a nightly run, supply its recorded unsigned 64-bit decimal seed.
This adds a fifth seed with a 100,000-action floor to the fixed campaign.

.. code-block:: sh

   "$tool" qualify --profile "$profile" --out "$build/nightly" \
     --nightly-seed 180120260101

When the campaign preserves a failure, use ``failure.json`` in the output
directory as the replay input. The accompanying ``pass1-ep*.input.json`` and
``pass2-ep*.input.json`` describe episode inputs. The ``.jsonl`` files record
ordered observations for comparison. :repo:`tools/trace_replay/schema.json`
describes one observation per line. These diagnostic files and the campaign
summary cannot be passed to ``replay`` or ``minimize``. Successful runs remove
temporary episode files.

Run the M2.05 tests
-------------------

The eight tests also cover the virtual clock, faults, invariants, concurrent
stress and evidence validation. CMake needs to find Python at configure time
to register ``T-M2-05.evidence`` (see :doc:`getting-started`).

.. code-block:: sh

   cmake --build "$build" --target edgellm_m2_properties \
     edgellm_m2_mock_lifecycle edgellm_m2_lifecycle_stress
   EDGELLM_M205_RESULTS="$PWD/$build/results" \
     ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^T-M2-05[.]'

For CTest, set ``EDGELLM_M205_NIGHTLY_SEED`` to add a nightly seed. Look under
``EDGELLM_M205_RESULTS`` for ``qualification-campaign/failure.json`` or
``qualification-nightly-<seed>/failure.json`` if a failure was preserved.
Copy the case before rerunning the same test, which clears its campaign
directory. See :repo:`artifacts/M2/M2.05/README.md` for the recorded results
and platform coverage.
