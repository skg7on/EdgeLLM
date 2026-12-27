EdgeLLM Documentation
=====================

EdgeLLM is an ARM64-first C++20 runtime in development for local text
generation on edge devices. It targets interactive inference with a configurable
memory budget, concurrent sessions, and reuse of shared prompt prefixes.

The installed ``edgellm generate`` command runs the checked-in ``tiny-gqa``
fixture on the portable CPU reference decoder. On Apple silicon with MLX
enabled, the same command accepts the locked Qwen2.5-1.5B-Instruct and
Qwen3-4B snapshots directly.

This site has two parts:

* the :doc:`user/index` explains how to build, install, and use the CLI; and
* the :doc:`developer/index` explains how to join the project, build and test
  it, and contribute changes following the repository workflow.

.. toctree::
   :maxdepth: 2
   :caption: User manual

   user/index

.. toctree::
   :maxdepth: 2
   :caption: Developer guide

   developer/index

Project links
-------------

* `Source repository <https://github.com/skg7on/EdgeLLM>`_
* :repo:`README.md`
* :repo:`docs/model-support.md`
* :repo:`docs/building.md`
* :repo:`artifacts/M1/gate.json`

Indices and tables
------------------

* :ref:`genindex`
* :ref:`search`
