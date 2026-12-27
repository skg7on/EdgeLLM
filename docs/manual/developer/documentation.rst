Documentation and the manual site
=================================

Documentation map
-----------------

The repository keeps design and evidence docs in Markdown under ``docs/``.
The published manual is the Sphinx site sourced from ``docs/manual/`` in
reStructuredText (rST) and rendered with the Furo theme, including its light
and dark color modes.

==============================================  ==============================================================
Location                                        Contents
==============================================  ==============================================================
``docs/manual/``                                This published manual: user manual and developer guide
``docs/design/draft/``                          Architecture concept, detailed RFC, roadmap, execution guide
``docs/implementation/detailed/``               Per-milestone plans, acceptance tests, evidence requirements
``docs/implementation/high-level/``             Short milestone outlines
``docs/adr/``                                   Architecture decision records (start at 0001)
``docs/building.md``                            Detailed build, install, offline setup, CLI examples
``docs/model-support.md``                       Checkpoint locks, tokenizer policy, oracle coverage
``artifacts/Mx/Mx.yy/``                         Summary evidence per work package
``.claude/rules/``                              Mandatory process, style, header, and PR rules
``CLAUDE.md``                                   Project status, contracts, commands, document precedence
==============================================  ==============================================================

Build this manual locally
-------------------------

The manual is compiled with Sphinx using the pinned dependencies in
``docs/manual/requirements.txt`` (Sphinx 9.2.0 and Furo 2025.12.19; Sphinx
9.2.0 requires Python 3.13 or newer and the verified local environment is
CPython 3.14.8). Create a throwaway virtual environment under the ignored
``.cache/`` directory:

.. code-block:: sh

   python3 -m venv .cache/docs-venv
   .cache/docs-venv/bin/python -m pip install \
     --disable-pip-version-check -r docs/manual/requirements.txt
   .cache/docs-venv/bin/sphinx-build -W --keep-going -b html \
     docs/manual docs/manual/html

Open ``docs/manual/html/index.html`` in a browser, or serve it locally:

.. code-block:: sh

   .cache/docs-venv/bin/python -m http.server 8000 --directory docs/manual/html

Treat warnings as errors (``-W --keep-going``). The built output directory
``docs/manual/html/`` is ignored by Git and marked generated in
``.gitattributes``; only sources are tracked. Do not commit the HTML.

GitHub Pages deployment
-----------------------

``.github/workflows/docs.yml`` builds the manual on pull requests and pushes,
and deploys it to GitHub Pages on pushes to ``main`` (and manual workflow
dispatches). The workflow:

#. installs ``docs/manual/requirements.txt`` with ``actions/setup-python``;
#. runs ``sphinx-build -W --keep-going -b html docs/manual docs/manual/html``;
#. uploads the HTML with ``actions/upload-pages-artifact``; and
#. deploys with ``actions/deploy-pages`` to the ``github-pages`` environment.

The published site is ``https://skg7on.github.io/EdgeLLM/``. In repository
settings, the Pages source must be set to **GitHub Actions**. Pull requests
build and validate the manual but do not deploy.

Updating the manual
-------------------

* Edit files in ``docs/manual/user/`` for user-facing CLI behavior and
  ``docs/manual/developer/`` for contributor guidance.
* Keep factual claims aligned with the evidence and locks in ``artifacts/``
  and ``fixtures/``. Verify command syntax against ``apps/cli/main.cpp`` and
  the recorded gates before documenting it.
* Add new rST pages to the relevant ``.. toctree::`` in ``index.rst`` or the
  section index; unreferenced pages trigger a Sphinx warning and fail
  ``-W``.
* Reference other manual pages with the ``:doc:`` role, repository files with
  the ``:repo:`` role, and issues with the ``:issue:`` role:

  .. code-block:: rst

     :doc:`/user/cli-reference`
     :repo:`README.md`
     :issue:`92`
* Use ``.. code-block:: sh`` for shell commands, ``.. list-table::`` for
  multi-line tables, and ``.. note::`` / ``.. warning::`` for callouts.
* C++ and Python examples in code blocks are not compiled, so copy them from
  tested tests or docs. ``conf.py`` is a covered Python file and carries the
  Apache license header; ``.rst`` prose and ``requirements.txt`` do not.

Adding a new manual page
------------------------

Create an rST file with a title underlined by ``=`` characters of at least the
same length, link it from a toctree, and run the strict Sphinx build above.
Fix all warnings before opening a PR. If you add a Sphinx extension or Furo
theme option, update ``docs/manual/conf.py`` and pin any new package in
``docs/manual/requirements.txt``. Site styling overrides live in
``docs/manual/_static/custom.css`` and should target Furo's classes.
