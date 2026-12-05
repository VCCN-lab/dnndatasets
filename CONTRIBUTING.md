# Contributing to dnndatasets

Thank you for considering contributing to dnndatasets! This page lists
what you need before you open a pull request. The full guide in the
documentation,
[Contributing](https://VCCN-lab.github.io/dnndatasets/contributing.html),
walks you through adding a dataset downloader from start to finish.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/). `uv sync`
installs what `uv.lock` resolves, the same versions CI and the container
recipes install. Clone the repository, install the `dev` and `docs`
extras and check the installed version:

```bash
git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets && uv sync --extra dev --extra docs
uv run python -c "from importlib.metadata import version; print(version('dnndatasets'))"
```

Run every command through `uv run`. It runs the command in the project
environment.

## Pre-merge checks

Before you open a pull request, run the checks CI runs, plus black and
codespell:

```bash
uv run pytest tests/ -m "not integration"
uv run flake8
uv run black --check dnndatasets/ tests/
uvx codespell
uv run make -C docs html
```

The first command skips the integration tests, which download from the
sources. If your change touches retrieval, run them as well:
`uv run pytest tests/ -m integration`.

## Code requirements

- **Tests first.** Write the failing test and commit it, then write the
  code that passes it. Change a test only when its requirement changes.
- **pytest only.** Write tests as functions, not classes, and use
  fixtures for anything that has to persist between steps.
- **PEP 8**, checked with flake8, in tests as well as in the package.
- **Raise, do not swallow.** If an error cannot be handled where it
  happens, let it reach the caller. Warn where the caller can carry on.
- **Nothing in `__init__.py`.** The public surface is
  `dnndatasets.api`, and the documentation imports from it.
- **Short functions.** If you need a paragraph to describe a function,
  it is doing more than one thing.

## Downloader requirements

Your downloader implements `info` and `download`; the base class
provides `verify`, which you can override. The base
class does the rest for every dataset: it counts the stimuli, writes the
README and the citation material, records the manifest and, when you ask
for it, places the set under version control. Register your downloader
in `BUILTIN_DATASETS` in `dnndatasets/builtin.py`, export it from its
modality's `api.py` and from `dnndatasets/api.py`, and document it under `docs/source/datasets/`.

Also declare which requests your dataset can honor. Set
`honours_sample_fraction` to `True` if it can take a share of a
category, and `honours_item_exclusion` to `True` if it can leave out a
list of excluded items. Both default to `False`, and the base class
then refuses the request.

## Problem reports

Please use
[GitHub Issues](https://github.com/VCCN-lab/dnndatasets/issues) for
bugs and questions. If a dataset has moved, changed or been withdrawn, tell us
which dataset and what you observed. The package records where every
item came from.
