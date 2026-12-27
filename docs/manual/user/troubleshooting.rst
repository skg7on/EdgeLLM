Troubleshooting
===============

Start by checking the exit code and the ``error:`` line on stderr. Exit codes
are listed in :doc:`cli-reference`.

Common problems
---------------

``error: model: native generation unavailable for this verified recipe``
   The binary was built without MLX (for example on Linux or with
   ``EDGELLM_MLX=OFF``). Only the ``tiny-gqa`` fixture runs in that build.
   Qwen2.5 and Qwen3-4B require an Apple silicon build with MLX enabled.

``error: model: unsupported architecture`` or an unsupported profile error
   The model root does not match a verified recipe. Check that ``--model``
   points at the locked snapshot or ``fixtures/tiny-gqa``, and that the
   snapshot revision matches :doc:`models`. Do not copy a standalone
   ``manifest.json`` into the snapshot.

``error: ... context limit``
   Prompt length plus output length exceeds the model limit. ``tiny-gqa``
   allows 64 positions; Qwen profiles are qualified to 2,048 total context
   tokens. Reduce the prompt or ``--max-new-tokens``.

``error: ... resource_exhausted`` or exit 8
   The request did not fit the single-request memory budget (8 GiB in the
   CLI). The failed reservation leaves committed state unchanged. Retry with a
   smaller context or output length. Check that no other process is consuming
   the unified memory needed by the model.

Invalid or garbled UTF-8 output on ``tiny-gqa``
   The tiny CPU decoder emits raw token bytes and can emit invalid UTF-8 for
   some sampled token sequences. Use token-ID output (omit ``--text``) when you
   need exact output. Native Qwen output streams the locked detokenizer bytes
   and replaces incomplete trailing sequences with U+FFFD.

Stop strings do not appear in output
   A ``--stop`` match suppresses the matched text from rendered output and ends
   generation on the completing token. The token is still counted in stats and
   token-ID output. Check ``stats: ... status=stop`` on stderr.

``--stop`` or ``--text`` fails to open tokenizer files
   These modes require the verified tokenizer and template. Plain ``--tokens``
   without ``--text`` or string stops intentionally skips tokenizer I/O. Do
   not remove or modify tokenizer files from a Qwen snapshot or
   ``fixtures/tiny-gqa``.

MLX library or metallib errors after installation
   The macOS install bundles ``libmlx.dylib`` and ``mlx.metallib`` and links
   ``edgellm`` through ``@rpath/libmlx.dylib``. Re-run
   ``cmake --install build/macos-arm64-debug --prefix <prefix>`` instead of
   copying only the binary, and verify with ``edgellm --self-test``.

Process exits 6 after Ctrl-C
   Generation handles ``SIGINT`` and ``SIGTERM`` gracefully: it stops admitting
   forward steps, emits a cancellation terminal status on stderr, and exits 6.
   State cleanup still waits for the in-flight completion fence.

Diagnostic checklist
--------------------

* Confirm the build: ``edgellm --version`` and ``edgellm --self-test``.
* For Qwen, verify the snapshot with ``tools.convert.lock_model verify`` and
  make sure the path has no altered or extra conflicting files.
* Check whether MLX is enabled in the build tree by looking for the MLX
  runtime outputs or running the installed MLX smoke test.
* Record the command, exit code, stderr, host, macOS version, and MLX version
  when reporting an issue.

Reference material
------------------

* :doc:`installation`
* :doc:`cli-reference`
* :doc:`models`
* :repo:`docs/model-support.md`
* :repo:`docs/implementation/detailed/M1-native-inference.md`
* `Issue tracker <https://github.com/skg7on/EdgeLLM/issues>`_
