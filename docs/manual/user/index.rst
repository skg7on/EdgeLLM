User Manual
===========

EdgeLLM provides one command, ``edgellm generate``, for local single-request
text generation. It needs no Python or model download at runtime.

What is supported
-----------------

* **``tiny-gqa`` fixture** — a small synthetic dense GQA decoder checked into
  the repository. It runs on the portable CPU reference decoder on every
  supported build, including Linux with MLX disabled.
* **Qwen2.5-1.5B-Instruct 4-bit** — runs on Apple silicon with MLX enabled,
  using the unchanged locked snapshot, FP16 KV cache, and the pinned Qwen2.5
  chat template. Qualified up to a 2,048-token total context.
* **Qwen3-4B 4-bit** — runs on Apple silicon with MLX enabled, using the
  unchanged locked snapshot, BF16 KV cache, and the pinned Qwen3 chat template
  with thinking disabled by default. Qualified up to a 2,048-token total
  context.

Other models, including Qwen3-8B, are not supported. Unsupported architectures,
quantization layouts, templates, and precision combinations fail with a typed
error instead of silently falling back.

Contents
--------

.. toctree::
   :maxdepth: 2

   installation
   quickstart
   cli-reference
   models
   troubleshooting
