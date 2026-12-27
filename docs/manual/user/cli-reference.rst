CLI reference
=============

Command overview
----------------

The installed executable accepts these top-level forms:

.. code-block:: text

   edgellm [--self-test | --version]
   edgellm generate --model <dir> (--tokens '<json>' | --prompt '<text>')
                    --max-new-tokens <n>
                    [--greedy | --temperature <t> --top-k <k> --top-p <p> --seed <s>]
                    [--text] [--stop <s>]...

``edgellm`` with no arguments and ``edgellm --self-test`` run a small built-in
mock-backend message and exit 0. ``edgellm --version`` prints the version.
Unknown top-level arguments print usage and exit 64.

``edgellm generate`` options
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option
     - Meaning
   * - ``--model <dir>``
     - Required. Path to a model root. For ``tiny-gqa`` this is
       ``fixtures/tiny-gqa``. For Qwen, point at the unchanged locked snapshot
       directory; it is resolved by verified file content, not by directory
       name.
   * - ``--tokens '<json>'``
     - Required unless ``--prompt`` is used. A JSON array of integer token IDs,
       for example ``'[1,2,3]'``. IDs must be in the model vocabulary and the
       prompt must fit the model context. Plain token IDs without ``--text``
       or string stops bypass tokenizer I/O.
   * - ``--prompt '<text>'``
     - Required unless ``--tokens`` is used. Raw user text. Requires the
       verified tokenizer and template for the model root; the CLI renders a
       single-user-message chat prompt.
   * - ``--max-new-tokens <n>``
     - Maximum number of tokens to generate. ``0`` emits nothing and performs
       no forward pass. Defaults to ``0`` if omitted.
   * - ``--greedy``
     - Select greedy sampling (lowest ID wins ties). This is the default.
   * - ``--temperature <t>``
     - Select stochastic sampling. Must be finite and positive. Supplying this
       option switches from greedy to stochastic mode.
   * - ``--top-k <k>``
     - In stochastic mode, keep the ``k`` highest-scoring logits before
       normalization. ``0`` means unlimited; otherwise ``1 <= k <= vocab``.
   * - ``--top-p <p>``
     - In stochastic mode, nucleus threshold in ``(0, 1]``. Applied after
       top-k.
   * - ``--seed <s>``
     - Unsigned 64-bit seed for stochastic sampling. Seeds are per request and
       deterministic for a fixed prompt and parameters.
   * - ``--text``
     - Render generated tokens as UTF-8 text on stdout instead of one decimal
       token ID per line. Requires the verified tokenizer. EOS is hidden from
       text output.
   * - ``--stop <s>``
     - Repeatable stop string matched against rendered text. Generation ends on
       the token that completes the match; the completing token is retained in
       the token history and statistics, and the stop text is withheld from
       output. Implies tokenizer loading.

Sampling semantics
------------------

Sampling is greedy unless ``--temperature`` is supplied. Greedy selection
breaks ties in favor of the lowest token ID. Stochastic sampling applies
temperature, top-k filtering, softmax, top-p filtering, renormalization, and
then seeded sampling in that order. ``--greedy`` after ``--temperature``
returns to greedy mode. ``--temperature``, ``--top-k``, ``--top-p``, and
``--seed`` are parsed as numeric options; semantic validation applies when
stochastic mode is selected.

Output and statistics
---------------------

* **stdout** — newline-delimited decimal token IDs, or rendered UTF-8 when
  ``--text`` is set. Output is flushed as events are emitted, so text streams
  before the process exits.
* **stderr** — errors and, on completion, a single statistics line:

  .. code-block:: text

     stats: prompt_tokens=<n> emitted=<n> forward_calls=<n> status=<reason>

Terminal status values are:

===============  ==========================================================
Status           Meaning
===============  ==========================================================
``max_tokens``   Reached ``--max-new-tokens``.
``eos``          Generated the model's end-of-sequence token.
``stop``         A ``--stop`` string matched rendered output.
``cancelled``    Received ``SIGINT`` or ``SIGTERM`` before completion.
===============  ==========================================================

For ``tiny-gqa`` the stats line has the same format. The terminal EOS token is
reported in ID output mode and hidden in text output mode; token history still
contains it.

Context and memory limits
-------------------------

* ``tiny-gqa`` supports up to 64 total positions. Prompt plus requested output
  (the last requested token does not need a committed position) is validated
  before any weights are loaded; overflowing requests exit 3.
* Qwen2.5-1.5B-Instruct and Qwen3-4B are qualified up to a **2,048-token total
  context** on the CLI profile. Requests beyond that boundary fail closed with
  a typed argument error before generation.
* The native Qwen driver uses a single-request memory budget capped at 8 GiB
  for the CLI. Load, KV growth, scratch, and retained allocations are charged
  together. A request that does not fit fails with exit 8
  (``resource_exhausted``) and leaves published state unchanged.
* Prefill is admitted as one full-prompt chunk, as at most four chunks of at
  least 32 tokens each, or within the short-prompt diagnostic envelope
  (prompt of at most 8 tokens and at most 4 chunks). Other chunk schedules are
  rejected as unsupported rather than silently switched to full prefill.

Exit codes
----------

.. list-table::
   :header-rows: 1
   :widths: 12 88

   * - Code
     - Meaning
   * - ``0``
     - Success.
   * - ``2``
     - Usage error in ``generate`` arguments or malformed numeric option.
   * - ``3``
     - Invalid argument: malformed ``--tokens``, unknown or out-of-range token
       ID, context overflow, tokenizer/template or manifest conflict, or
       another input validation error.
   * - ``4``
     - Unsupported recipe, architecture, quantization profile, template, or
       capability. Also returned for a verified Qwen snapshot on a build
       without native MLX support.
   * - ``5``
     - I/O error: missing or unreadable model, tokenizer, or weight files, or a
       failed write to stdout.
   * - ``6``
     - Cancelled by ``SIGINT``/``SIGTERM``.
   * - ``7``
     - Deadline exceeded.
   * - ``8``
     - Resource exhausted: the request does not fit the memory budget.
   * - ``9``
     - Internal invariant failure.
   * - ``64``
     - Unknown top-level command or arguments.

Errors are written to stderr with the ``error:`` prefix; no statistics line is
printed when generation fails before completion. If a failure or cancellation
happens after streaming has started, stdout may contain the tokens or bytes
already emitted. The statistics line is written for normal completion
including cancellation.
