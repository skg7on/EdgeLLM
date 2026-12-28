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

.. code-block:: text

   $ edgellm --self-test
   edgellm 0.1.0-dev
   backend=mock device=cpu
   materialized: 2 + 3 == 5
   result=5
   $ edgellm --version
   0.1.0-dev

The version string reflects the build; the example above is from the
``0.1.0-dev`` development build.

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
       directory, for example ``"$QWEN25_MODEL_ROOT"`` or
       ``"$QWEN3_MODEL_ROOT"``; it is resolved by verified file content, not by
       directory name, and a trailing slash is accepted.
   * - ``--tokens '<json>'``
     - Required unless ``--prompt`` is used. A JSON array of integer token IDs,
       for example ``'[1,2,3]'`` or ``'[100,100,100,100,100]'``. IDs must be in
       the model vocabulary and the prompt must fit the model context. Plain
       token IDs without ``--text`` or string stops bypass tokenizer I/O.
   * - ``--prompt '<text>'``
     - Required unless ``--tokens`` is used. Raw user text. Requires the
       verified tokenizer and template for the model root; the CLI renders a
       single-user-message chat prompt. Qwen2.5 and Qwen3 use their own pinned
       chat templates and tokenizer files.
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

Concrete examples
-----------------

The examples below use the installed ``edgellm`` executable. For each command,
lines before ``# stderr`` are written to stdout; lines after ``# stderr`` are
written to stderr. Outputs are deterministic for the greedy and seeded
settings shown. Prompt token counts include the model's rendered chat template.

Model roots
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 32 24 22

   * - Model
     - ``--model`` value
     - Backend
     - Qualified context
   * - ``tiny-gqa``
     - ``fixtures/tiny-gqa``
     - CPU reference (all builds)
     - 64
   * - Qwen2.5-1.5B-Instruct
     - ``"$QWEN25_MODEL_ROOT"``
     - Native MLX (Apple silicon)
     - 2,048
   * - Qwen3-4B
     - ``"$QWEN3_MODEL_ROOT"``
     - Native MLX (Apple silicon)
     - 2,048

For the Qwen examples, point the environment variables at the unchanged locked
snapshot directories (directory names are arbitrary because resolution uses
verified file content; trailing slashes are accepted):

.. code-block:: sh

   export QWEN25_MODEL_ROOT=/path/to/Qwen2.5-1.5B-Instruct-4bit/8b403126fc14f14cfc99bb4cfa72ecbc129ea677
   export QWEN3_MODEL_ROOT=/path/to/Qwen3-4B-4bit/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25

See :doc:`models` for the pinned repositories, revisions, and verification
commands.

tiny-gqa
~~~~~~~~

Greedy token-ID generation (the last requested token does not need a committed
position, so prompt 3 tokens plus 2 new tokens fits the 64-position limit):

.. code-block:: text

   $ edgellm generate --model fixtures/tiny-gqa \
       --tokens '[1,2,3]' --max-new-tokens 2 --greedy
   153
   237
   # stderr
   stats: prompt_tokens=3 emitted=2 forward_calls=2 status=max_tokens

Text input and output through the verified byte-level template and tokenizer:

.. code-block:: text

   $ edgellm generate --model fixtures/tiny-gqa \
       --prompt 'hello' --temperature 1000 --seed 4 \
       --max-new-tokens 1 --text
   D
   # stderr
   stats: prompt_tokens=8 emitted=1 forward_calls=1 status=max_tokens

The ``tiny-gqa`` CPU decoder emits raw token bytes and can produce invalid
UTF-8 for some sampled sequences. Omit ``--text`` when you need exact output.

Zero new tokens validates the request, emits nothing, and performs no forward
pass:

.. code-block:: text

   $ edgellm generate --model fixtures/tiny-gqa \
       --tokens '[1,2,3]' --max-new-tokens 0
   # stderr
   stats: prompt_tokens=3 emitted=0 forward_calls=0 status=max_tokens

Qwen2.5-1.5B-Instruct
~~~~~~~~~~~~~~~~~~~~~

Greedy text generation with the pinned Qwen2.5 chat template:

.. code-block:: text

   $ edgellm generate --model "$QWEN25_MODEL_ROOT/" \
       --prompt "explain how kv cache works" \
       --max-new-tokens 16 --text
   KV Cache, or Key-Value Cache, is a type of data storage system
   # stderr
   stats: prompt_tokens=34 emitted=16 forward_calls=16 status=max_tokens

The 16-token cap ends the output before the sentence finishes; increase
``--max-new-tokens 256`` for a full response. ``prompt_tokens=34`` is the
rendered chat prompt, not just the user message.

Token-ID output from a text prompt:

.. code-block:: text

   $ edgellm generate --model "$QWEN25_MODEL_ROOT" \
       --prompt "hello" --max-new-tokens 4
   9707
   0
   2585
   646
   # stderr
   stats: prompt_tokens=30 emitted=4 forward_calls=4 status=max_tokens

Plain token IDs bypass tokenizer I/O:

.. code-block:: text

   $ edgellm generate --model "$QWEN25_MODEL_ROOT" \
       --tokens '[100,100,100,100,100]' --max-new-tokens 3
   235
   198
   32
   # stderr
   stats: prompt_tokens=5 emitted=3 forward_calls=3 status=max_tokens

Stop-string matching with text output (the matched text is withheld, and the
completing token is still counted):

.. code-block:: text

   $ edgellm generate --model "$QWEN25_MODEL_ROOT/" \
       --prompt "explain how kv cache works" \
       --max-new-tokens 16 --text --stop " Cache"
   KV
   # stderr
   stats: prompt_tokens=34 emitted=2 forward_calls=2 status=stop

Seeded stochastic sampling:

.. code-block:: text

   $ edgellm generate --model "$QWEN25_MODEL_ROOT" \
       --prompt "hello" --temperature 0.7 --top-k 50 --top-p 0.9 \
       --seed 42 --max-new-tokens 8 --text
   Hello! How can I assist you today
   # stderr
   stats: prompt_tokens=30 emitted=8 forward_calls=8 status=max_tokens

The same prompt, sampling parameters, and seed reproduce the same output.

Qwen3-4B
~~~~~~~~

Qwen3-4B uses the same CLI surface with its pinned chat template (thinking is
disabled by default by the CLI), its own tokenizer files, and a BF16 KV cache.
Prompt token counts and token IDs therefore differ from Qwen2.5 even for the
same input.

Greedy text generation:

.. code-block:: text

   $ edgellm generate --model "$QWEN3_MODEL_ROOT/" \
       --prompt "explain how kv cache works" \
       --max-new-tokens 16 --text
   KV Cache (Key-Value Cache) is a crucial component in modern large language
   # stderr
   stats: prompt_tokens=17 emitted=16 forward_calls=16 status=max_tokens

Token-ID output from a text prompt:

.. code-block:: text

   $ edgellm generate --model "$QWEN3_MODEL_ROOT" \
       --prompt "hello" --max-new-tokens 4
   9707
   0
   2585
   646
   # stderr
   stats: prompt_tokens=13 emitted=4 forward_calls=4 status=max_tokens

Plain token IDs bypass tokenizer I/O:

.. code-block:: text

   $ edgellm generate --model "$QWEN3_MODEL_ROOT" \
       --tokens '[100,100,100,100,100]' --max-new-tokens 3
   804
   11
   323
   # stderr
   stats: prompt_tokens=5 emitted=3 forward_calls=3 status=max_tokens

Stop-string matching with text output:

.. code-block:: text

   $ edgellm generate --model "$QWEN3_MODEL_ROOT/" \
       --prompt "explain how kv cache works" \
       --max-new-tokens 16 --text --stop " Cache"
   KV
   # stderr
   stats: prompt_tokens=17 emitted=2 forward_calls=2 status=stop

Seeded stochastic sampling:

.. code-block:: text

   $ edgellm generate --model "$QWEN3_MODEL_ROOT" \
       --prompt "hello" --temperature 0.7 --top-k 50 --top-p 0.9 \
       --seed 42 --max-new-tokens 8 --text
   Hello! How can I assist you today
   # stderr
   stats: prompt_tokens=13 emitted=8 forward_calls=8 status=max_tokens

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

Failure examples
----------------

The exit status appears as a trailing ``# exit code`` comment; it is not
printed by the CLI.

Context overflow on ``tiny-gqa`` (3 prompt tokens plus 63 requested tokens
exceeds 64 positions even with the final token uncommitted):

.. code-block:: text

   $ edgellm generate --model fixtures/tiny-gqa \
       --tokens '[1,2,3]' --max-new-tokens 63
   # stderr
   error: prompt plus output exceeds the model context limit
   # exit code 3

Out-of-vocabulary token ID:

.. code-block:: text

   $ edgellm generate --model fixtures/tiny-gqa \
       --tokens '[1, 999999]' --max-new-tokens 2
   # stderr
   error: tokens: token id out of vocabulary
   # exit code 3

Missing model directory:

.. code-block:: text

   $ edgellm generate --model /no/such/model \
       --tokens '[1]' --max-new-tokens 1
   # stderr
   error: model root is not a directory: /no/such/model
   # exit code 5

No statistics line is printed for any of these failures, and stdout is empty.
