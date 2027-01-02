Developer guide
===============

Welcome to EdgeLLM. This guide is for developers joining the project. It
covers the local build and test loop, the architecture and contracts that
govern changes, and the workflow rules that every change must follow.

Start here
----------

#. :doc:`getting-started` — set up a workstation, build with and without MLX,
   and run the test suites.
#. :doc:`architecture` — understand the four planes, the normative contracts,
   and the repository layout.
#. :doc:`testing` — find the right test package and learn how evidence is
   recorded.
#. :doc:`trace-replay` — reproduce and reduce a lifecycle failure or run
   a seeded qualification campaign.
#. :doc:`workflow` — follow work packages, isolation, coding, license-header,
   and pull-request rules.
#. :doc:`roadmap` — see milestone status and where the project is headed.
#. :doc:`documentation` — build this manual locally and update the docs.

.. toctree::
   :maxdepth: 2

   getting-started
   architecture
   testing
   trace-replay
   workflow
   roadmap
   documentation

Project in one paragraph
------------------------

EdgeLLM is an ARM64-first, memory-budgeted C++20 autoregressive text
inference runtime for edge devices. It starts on Apple M5/M5 Pro with native
MLX C++ and later targets Linux ARM64 with vendor NPUs without changing
scheduler semantics. The portable core has no Python or MLX dependencies and
talks to backends through a versioned C ABI. The current installed CLI runs a
deterministic ``tiny-gqa`` fixture everywhere and, on Apple silicon with MLX
enabled, the locked Qwen2.5-1.5B-Instruct (FP16 KV) and Qwen3-4B (BF16 KV)
text profiles.

Authoritative references
------------------------

* :repo:`CLAUDE.md` — project status, contracts, working discipline, commands.
* :repo:`.claude/rules/` — mandatory style, license-header, worktree, and PR
  naming rules.
* :repo:`docs/design/draft/02-detailed-architecture.md` — architecture RFC;
  §14 is normative.
* :repo:`docs/implementation/detailed/README.md` — milestone work packages,
  acceptance tests, and evidence rules.
* :repo:`docs/adr/` — architecture decision records.
* :repo:`docs/model-support.md` — checkpoint locks, oracle coverage, and
  native recipe evidence.
* :repo:`docs/building.md` — detailed build, install, and offline setup.
