Installation
============

Supported hosts
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 30 42

   * - Host
     - Status
     - Notes
   * - macOS 26 or newer, arm64
     - Verified
     - Apple M5, macOS 27.2.1, Apple Clang 21, MLX 0.30.5
   * - Linux ARM64
     - Verified via GitHub Actions
     - ``linux-arm64-*`` presets build the portable core with MLX off
   * - Ubuntu x86_64 (amd64)
     - Portable build
     - ``linux-x86_64-*`` presets use the CPU reference and mock backends
   * - Other architectures
     - Unsupported
     - CMake accepts ARM64 and Linux x86_64 targets

Qwen2.5 and Qwen3 generation requires an Apple silicon build with MLX
enabled. Portable and MLX-disabled builds still run the ``tiny-gqa`` fixture.

Prerequisites
-------------

* CMake 3.25 or newer and Ninja.
* A C11 and C++20 compiler. The verified compiler is Apple Clang 21 from the
  macOS Command Line Tools.
* MLX 0.30.5 for native Qwen inference. The verified installation is
  Homebrew's ``mlx`` 0.30.5; the Homebrew prefix is detected automatically, or
  set ``EDGELLM_MLX_ROOT`` to another prefix.
* No Python is required to configure, build, install, or run the runtime. The
  Python virtual environment is used only by offline tooling, fixtures, and
  reference benchmarks.

Configure rejects an MLX version, ``mlx.metallib`` checksum, or library
checksum that differs from ``cmake/dependencies.lock.json``. This is
intentional: the lock identifies the tested artifact rather than a version
range.

Build on Apple silicon
----------------------

Install and pin the locked MLX version, then configure, build, and test:

.. code-block:: sh

   brew install cmake ninja mlx
   brew pin mlx
   cmake --preset macos-arm64-debug
   cmake --build --preset macos-arm64-debug
   ctest --preset macos-arm64-debug --no-tests=error --output-on-failure

The CLI is ``build/macos-arm64-debug/edgellm``. Use
``macos-arm64-release`` in all commands for an optimized build.

If Homebrew already has a newer MLX, install 0.30.5 explicitly before
configuring or point ``EDGELLM_MLX_ROOT`` at a directory containing the 0.30.5
``include/`` and ``lib/`` trees.

Build with MLX disabled
-----------------------

The portable build needs no MLX headers or libraries:

.. code-block:: sh

   cmake --preset macos-arm64-debug -B build/macos-arm64-core -DEDGELLM_MLX=OFF
   cmake --build build/macos-arm64-core
   ctest --test-dir build/macos-arm64-core --no-tests=error --output-on-failure

This builds ``edgellm_core``, ``edgellm_mock``, and the installed ``edgellm``
CLI. The MLX targets and bundled resources are absent, and Qwen snapshots fail
with an unsupported-recipe error.

Build on Linux
--------------

On Ubuntu 24.04 x86_64, install the build tools and run the portable suite:

.. code-block:: sh

   sudo apt-get update
   sudo apt-get install -y build-essential cmake ninja-build python3
   cmake --preset linux-x86_64-debug
   cmake --build --preset linux-x86_64-debug
   ctest --preset linux-x86_64-debug

The CLI is ``build/linux-x86_64-debug/edgellm``. The runtime has no Python or
MLX dependency. Use ``./ci/test-preset.sh linux-x86_64-release`` for an
optimized build and test run. The ``linux-x86_64-asan`` and
``linux-x86_64-tsan`` presets run sanitizer builds.

The ``linux-arm64-debug``, ``linux-arm64-release``, ``linux-arm64-asan``, and
``linux-arm64-tsan`` presets build the portable core with MLX disabled and are
intended for a native ARM64 Linux host.

Install and relocate
--------------------

Install into a prefix:

.. code-block:: sh

   cmake --install build/macos-arm64-debug --prefix /tmp/edgellm-prefix
   /tmp/edgellm-prefix/bin/edgellm --self-test

When MLX is enabled and ``EDGELLM_BUNDLE_MLX`` is on (the default), the macOS
installation is self-contained:

* ``lib/libmlx.dylib`` and ``lib/mlx.metallib`` are copied into the prefix;
* ``bin/edgellm`` is linked to ``@rpath/libmlx.dylib`` with
  ``@loader_path/../lib``;
* ``LICENSE`` and the vendored Unicode notice
  ``LICENSE.UNICODE-3.0.txt`` are installed with the package.

The installed CLI can be moved to another prefix and run from an unrelated
working directory with a cleared environment. No helper executable, Python
interpreter, copied manifest, or source checkout is needed at runtime.

Verify the installation:

.. code-block:: sh

   edgellm --self-test
   edgellm --version

Optional offline Python environment
-----------------------------------

Python is only needed for fixture verification, oracle exports, and MLX-LM
reference benchmarks. On Apple silicon with ARM64 CPython 3.14.8, create the
repository-root ``.venv`` from the locked wheels:

.. code-block:: sh

   python3 -m venv --prompt mlx-lm .venv
   .venv/bin/python -m pip download --only-binary=:all: --require-hashes \
     --dest .cache/wheelhouse -r tools/oracle/requirements.lock
   .venv/bin/python -m pip install --no-index --find-links .cache/wheelhouse \
     --only-binary=:all: --require-hashes --force-reinstall \
     -r tools/oracle/requirements.lock
   .venv/bin/python -m pip check

Pass ``-DPython3_EXECUTABLE="$PWD/.venv/bin/python"`` when configuring CMake so
tests use the same interpreter. See :repo:`docs/building.md` for the complete
setup and offline build details.
