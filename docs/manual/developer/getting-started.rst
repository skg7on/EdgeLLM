Getting started
===============

Prerequisites
-------------

The verified development environment is an Apple M5 running macOS 27.2.1
(arm64) with CMake 4.2.3, Apple Clang 21, Ninja, Homebrew MLX 0.30.5, and
ARM64 CPython 3.14.8 for offline tools. You also need:

* CMake 3.25 or newer and Ninja.
* A C11 and C++20 compiler (Apple Clang 21 is verified).
* MLX 0.30.5 for MLX-enabled targets. Use ``EDGELLM_MLX_ROOT`` to point at a
  non-Homebrew prefix if needed.
* Git. Work happens in isolated git worktrees (see :doc:`workflow`).

No Python interpreter is linked into any target. Python is an offline tool
for fixture verification, oracle exports, and reference benchmarks only.

Clone and configure a worktree
------------------------------

The main checkout is read-only by project policy. Create a worktree under
``.claude/worktrees/`` with a branch named
``<category>/<short-description>`` (for example
``docs/manual-site``):

.. code-block:: sh

   git fetch origin
   git worktree add .claude/worktrees/my-change -b feat/my-change origin/main
   cd .claude/worktrees/my-change

macOS build and test
--------------------

Install and pin the locked MLX version, then run the default debug loop:

.. code-block:: sh

   brew install cmake ninja mlx
   brew pin mlx

   cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
   cmake --build --preset macos-arm64-debug
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure

Use ``macos-arm64-release`` for the release preset. Build trees live under
``build/<preset>``. ``./ci/test-preset.sh <preset>`` runs configure, build,
and test together. ``-DPython3_EXECUTABLE`` is only needed for tests that use
the offline Python environment; configure records it per build tree.

The CMake project performs no network fetches. Once the compiler, Ninja, and
MLX are cached locally, a configure from an empty build tree is fully offline.

Portable Linux builds
---------------------

Linux ARM64 presets (``linux-arm64-{debug,release,asan,tsan}``) and Ubuntu
x86_64 presets (``linux-x86_64-{debug,release,asan,tsan}``) build the portable
core with MLX disabled. They are intended for native hosts:

.. code-block:: sh

   # Ubuntu x86_64 development host
   sudo apt-get update
   sudo apt-get install -y build-essential cmake ninja-build python3
   cmake --preset linux-x86_64-debug
   cmake --build --preset linux-x86_64-debug
   ctest --preset linux-x86_64-debug

   # Native ARM64 Linux host
   cmake --preset linux-arm64-debug
   cmake --build --preset linux-arm64-debug
   ctest --preset linux-arm64-debug --no-tests=error --output-on-failure

``linux-arm64-asan`` enables AddressSanitizer and UndefinedBehaviorSanitizer;
``linux-arm64-tsan`` enables ThreadSanitizer separately. The
``.github/workflows/linux-arm64-ci.yml`` workflow runs these presets on
GitHub's ``ubuntu-24.04-arm`` runner.

To force an MLX-free build on any host:

.. code-block:: sh

   cmake --preset macos-arm64-debug -B build/portable -DEDGELLM_MLX=OFF
   cmake --build build/portable
   ctest --test-dir build/portable --no-tests=error --output-on-failure

Offline Python environment
--------------------------

MLX-LM oracles, fixture contracts, and reference benchmarks use the root
``.venv/``. The dependency lock is
:repo:`tools/oracle/requirements.lock` (MLX and MLX-Metal 0.30.5, MLX-LM
0.30.6). Create and populate it once:

.. code-block:: sh

   python3 -m venv --prompt mlx-lm .venv
   .venv/bin/python -m pip download --only-binary=:all: --require-hashes \
     --dest .cache/wheelhouse -r tools/oracle/requirements.lock
   .venv/bin/python -m pip install --no-index --find-links .cache/wheelhouse \
     --only-binary=:all: --require-hashes --force-reinstall \
     -r tools/oracle/requirements.lock
   .venv/bin/python -m pip check

Both ``.venv/`` and ``.cache/`` are ignored by Git. Use
``.venv/bin/python`` for all offline tooling, and pass it to CMake as shown
above.

Running tests
-------------

Run the full suite with:

.. code-block:: sh

   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure

A zero-match filter is an error because of ``--no-tests=error``. Useful
focused runs:

.. code-block:: sh

   # Core CLI, fixture, dense-commit, and synthetic Qwen3 checks
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M1-0[567][.]'

   # Portable Qwen resolver/tokenizer vectors
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M1-09[.](resolve|tokenizer)$|^T-M1-10[.]tokenizer$'

   # Qwen installed/native controls (requires local checkpoints and Metal)
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M1-09[.]'
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
     -R '^T-M1-10[.]'

Real-checkpoint cases read ``QWEN25_MODEL_ROOT``/``QWEN25_CASES`` and
``QWEN3_MODEL_ROOT``/``QWEN3_CASES`` from the environment. Missing hardware
or checkpoints are reported as ``NOT_RUN`` in evidence, never as ``PASS``.
See :doc:`testing` for the test inventory and evidence rules.

Install and smoke test
----------------------

Install into an empty prefix and run the relocated CLI:

.. code-block:: sh

   cmake --install build/macos-arm64-debug --prefix /tmp/edgellm-prefix
   /tmp/edgellm-prefix/bin/edgellm --self-test
   /tmp/edgellm-prefix/bin/edgellm generate \
     --model fixtures/tiny-gqa \
     --tokens '[1,2,3]' --max-new-tokens 2 --greedy

The installed tests (``T-M1-06.installed``, ``T-M1-09.installed``,
``T-M1-10.installed``) relocate the prefix, clear the environment, and prove
the installed package does not depend on the build tree, a checkout, or
Python.

Read next
---------

* :doc:`architecture`
* :doc:`testing`
* :doc:`workflow`
* :repo:`docs/building.md`
