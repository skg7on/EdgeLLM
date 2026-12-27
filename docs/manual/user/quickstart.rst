Quickstart
==========

Build first
-----------

Follow :doc:`installation` to produce ``build/macos-arm64-debug/edgellm`` (or
the preset matching your host). Run the examples below from the repository
root.

Run the checked-in fixture
--------------------------

The ``tiny-gqa`` fixture needs no model download:

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model fixtures/tiny-gqa \
     --tokens '[1,2,3]' --max-new-tokens 2 --greedy

This prints ``153`` and ``237`` on separate lines. Statistics go to stderr.

Text input and output use the fixture's verified byte-level tokenizer and chat
template:

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model fixtures/tiny-gqa \
     --prompt 'hello' --temperature 1000 --seed 4 \
     --max-new-tokens 1 --text

On the ``tiny-gqa`` CPU reference path, some sampled byte sequences can produce
invalid UTF-8. Use token IDs when you need to preserve exact output.

Run Qwen2.5 or Qwen3-4B
-----------------------

Qwen generation requires an Apple silicon build with MLX enabled and a local,
unchanged copy of the locked checkpoint snapshot. No manifest is copied into
the model directory, and no conversion is performed.

Place the snapshot at any path and verify it with the offline lock tool:

.. code-block:: sh

   export QWEN25_MODEL_ROOT=.cache/m0.03-models/Qwen2.5-1.5B-Instruct-4bit/8b403126fc14f14cfc99bb4cfa72ecbc129ea677
   export QWEN3_MODEL_ROOT=.cache/m0.03-models/Qwen3-4B-4bit/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25

   .venv/bin/python -m tools.convert.lock_model verify \
     --lock fixtures/manifests/qwen2.5-1.5b-instruct.json \
     --model-root "$QWEN25_MODEL_ROOT"
   .venv/bin/python -m tools.convert.lock_model verify \
     --lock fixtures/manifests/qwen3-4b.json \
     --model-root "$QWEN3_MODEL_ROOT"

Python is used only to acquire and verify snapshots; the runtime does not use
it. See :doc:`models` for the pinned repositories, revisions, and digests.

Generate text with the Qwen2.5 profile:

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model "$QWEN25_MODEL_ROOT/" \
     --prompt "explain how kv cache works" \
     --max-new-tokens 256 --text

Generate text with the Qwen3-4B profile (thinking is off by default):

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model "$QWEN3_MODEL_ROOT/" \
     --prompt "explain how kv cache works" \
     --max-new-tokens 256 --text

The installed CLI streams UTF-8 as soon as bytes are stable and prints a
terminal statistics line to stderr:

.. code-block:: text

   stats: prompt_tokens=17 emitted=256 forward_calls=256 status=max_tokens

The Qwen paths use the locked detokenizer behavior and replace incomplete
trailing UTF-8 sequences with U+FFFD (``efbfbd``). Output is written to stdout;
errors and statistics go to stderr.

Other useful invocations
------------------------

Greedy generation is the default; ``--greedy`` states it explicitly:

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model fixtures/tiny-gqa \
     --tokens '[1,2,3]' --max-new-tokens 2 --greedy

Emit token IDs instead of text by omitting ``--text``:

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model "$QWEN25_MODEL_ROOT/" \
     --prompt "explain how kv cache works" \
     --max-new-tokens 16

Stop text generation on a string (repeatable):

.. code-block:: sh

   ./build/macos-arm64-debug/edgellm generate \
     --model "$QWEN25_MODEL_ROOT/" \
     --prompt "explain how kv cache works" \
     --max-new-tokens 256 --text --stop "The"

See :doc:`cli-reference` for every option, output format, and exit code.
