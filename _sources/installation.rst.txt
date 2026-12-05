.. _installation:

============
Installation
============

This page shows you how to install ``dnndatasets``, either from a
clone of its repository or in a software container built from the
recipes the repository ships. Once it is installed, the :doc:`usage`
guide walks you through your first download.

Requirements
============

``dnndatasets`` needs Python 3.11 or later: ``requires-python`` in
``pyproject.toml`` is ``>=3.11``, and the test workflow runs on Python
3.11. ``uv sync`` installs the dependency versions ``uv.lock``
resolves, NumPy among them.

The commands below use `uv <https://docs.astral.sh/uv/>`_, the tool
the package is developed with.

If you do not have ``uv`` yet, install it with:

.. code-block:: bash

    curl -LsSf https://astral.sh/uv/install.sh | sh

Source installation
===================

Clone the GitHub repository and install the package with ``uv sync``:

.. code-block:: bash

    git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets && uv sync --extra <extras>

``uv sync`` creates a virtual environment in ``.venv`` and installs the
package into it, with the versions from ``uv.lock`` that the package is
tested against. Replace ``<extras>`` with the optional dependency
groups you need; they are listed under `Optional dependencies`_.
Without ``--extra``, you get the package and its required
dependencies. Run commands in the environment with ``uv run``, for
example ``uv run dnndatasets --help``.

Development installation
========================

If you want to contribute to ``dnndatasets``, install the testing and
documentation tools as well:

.. code-block:: bash

    git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets && uv sync --extra dev --extra docs

Run the tools through ``uv run``, for example
``uv run pytest tests/ -m "not integration"``. CI sets up
its environment the same way.

Optional dependencies
=====================

Each extra installs with ``uv sync --extra <name>``. To install
several, give one ``--extra`` for each. The table lists the extras
defined under ``[project.optional-dependencies]`` in
``pyproject.toml``:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Extra
     - Packages
     - Enables
   * - ``torch``
     - ``torch``, ``torchvision``
     - ``DNNDatasetLoader.get_pytorch_dataset`` and
       ``create_pytorch_dataloader``, which return a PyTorch
       ``Dataset`` or ``DataLoader`` over a set you built. Both
       packages resolve from the PyTorch CPU index.
   * - ``tensorflow``
     - ``tensorflow``
     - ``DNNDatasetLoader.get_tensorflow_dataset`` and
       ``create_tensorflow_dataset``, and reading the VGGish embeddings
       AudioSet publishes.
   * - ``video``
     - ``av``
     - Reading video container metadata, which
       ``compare_stimulus_sets`` needs for video sets.
   * - ``duplicates``
     - ``imagehash``
     - The perceptual hash ``find_near_duplicates`` uses to find the
       same picture in two stimulus sets.
   * - ``version-control``
     - ``datalad``, ``psutil``
     - Putting a set you built under DataLad version control with
       ``DownloadConfig(version_control=True)``. You also need the
       ``git-annex`` binary, which pip cannot install.
   * - ``dev``
     - ``pytest``, ``pytest-cov``, ``coverage``, ``imagehash``,
       ``black``, ``flake8``, ``mypy``, ``pre-commit``
     - The test suite and the code-quality tools.
   * - ``docs``
     - ``sphinx``, ``sphinx-rtd-theme``, ``myst-parser``,
       ``sphinx-copybutton``, ``sphinx-design``, ``sphinx-tabs``,
       ``sphinx-gallery``, ``numpydoc``, ``sphinx-argparse``,
       ``sphinx-jsonschema``, ``av``, ``datalad``, ``psutil``,
       ``imagehash``
     - Building this documentation, including the gallery examples
       that compare video sets, put a set under version control and
       search two sets for near-duplicate images.

Installation check
==================

To check the installation, print the installed version:

.. code-block:: bash

    uv run python -c "from importlib.metadata import version; print(version('dnndatasets'))"

Then open the help of the command-line interface:

.. code-block:: bash

    uv run dnndatasets --help

The help message lists the available commands.


Software containers
===================

No prebuilt container image is published. The repository ships two
recipes, ``Dockerfile`` for Docker and ``Singularity.def`` for
Apptainer and Singularity, and you build an image from a checkout of
the repository. Both images carry the environment ``uv.lock`` resolves
and run the ``dnndatasets`` command line directly.

Docker
------

To run ``dnndatasets`` in a Docker container, you need Docker
`installed <https://docs.docker.com/engine/installation/>`_ on your
system.

Build the image from a checkout. It carries the version of the commit
or tag you checked out:

.. code-block:: bash

    $ git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets
    $ docker build -t dnndatasets:local .

The image's entrypoint runs ``dnndatasets``, so everything after the
image name goes to the command:

.. code-block:: bash

    $ docker run -ti --rm dnndatasets:local --help

To keep a download after the container exits, mount a data directory
and name it with ``-o``. To let a later run reuse the files an earlier
one fetched from the Hugging Face Hub, mount a Hugging Face cache and point
``HF_HOME`` at it:

.. code-block:: bash

    $ docker run -ti --rm \
        -v "$(pwd)/data":/data \
        -v "$HOME/.cache/huggingface":/hf-cache \
        -e HF_HOME=/hf-cache \
        dnndatasets:local \
        download food101 --categories pizza,sushi -o /data

When you give ``--cache-dir``, archives fetched from a publisher are
kept there. Mount a path at that location to keep them between runs
as well.


Apptainer and Singularity
-------------------------

Many HPC systems do not allow Docker but support `Apptainer
<https://apptainer.org/>`_, formerly Singularity. The repository ships
``Singularity.def``, and on systems that ship ``singularity`` you can
use it in place of ``apptainer``.

.. note::

   ``--fakeroot`` runs the build as root inside a user namespace,
   while you stay your own unprivileged user outside it. It needs a
   subuid and subgid range allocated to you in ``/etc/subuid`` and
   ``/etc/subgid``, and unprivileged user namespaces enabled; both are
   common on clusters. If neither is available, build on a machine
   where you have root and copy the ``.sif`` across.

.. warning::

   Use ``--fakeroot`` on any machine you share. Apptainer bind-mounts
   the host's ``/tmp`` into the build, and a step in ``%post`` that
   deletes paths there reaches every user's files. A real-root build
   carries out such a deletion; a ``--fakeroot`` build runs as your own
   user and is refused it.

   Set ``APPTAINER_TMPDIR`` to a path on local disk that you own. On a
   network filesystem such as NFS, ``dpkg`` cannot set file ownership,
   and the build fails part way through.

Build the image from a checkout:

.. code-block:: bash

    $ git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets
    $ apptainer build --fakeroot /my_images/dnndatasets.sif Singularity.def

``generate_images.sh`` generates both recipes with neurodocker. To
change the contents of an image, edit that script and regenerate the
recipes. Each recipe copies ``pyproject.toml``, ``uv.lock``,
``README.md``, ``LICENSE``, the ``dnndatasets`` package, the entrypoint
script and ``.git`` into the image. ``.git`` provides the version that
setuptools-scm records for the package.


If you built the image elsewhere, copy it to the HPC with ``scp``:

.. code-block:: bash

    $ scp /my_images/dnndatasets.sif <user>@<hcpserver.edu>:/my_images

Container runs
^^^^^^^^^^^^^^

.. note::

   Apptainer and Singularity pass the host's environment variables
   into the container by default, and host libraries on
   ``PYTHONPATH`` then shadow the ones in the image. ``--cleanenv``
   keeps the host's environment out. For example: ::

    $ apptainer run --cleanenv /my_images/dnndatasets.sif --help


   Alternatively, unset the ``PYTHONPATH`` variable before running: ::

    $ unset PYTHONPATH; apptainer run /my_images/dnndatasets.sif --help

.. note::

   Host folders are visible inside the container only where the
   cluster's Apptainer configuration makes them so. Elsewhere, bind
   them with ``-B <host_folder>:<container_folder>``. For example: ::

    $ apptainer run --cleanenv -B path/to/data/on_host:/data \
        /my_images/dnndatasets.sif --help

Run the image with the arguments of the ``dnndatasets`` command:

.. code-block:: bash

    $ apptainer run --cleanenv /my_images/dnndatasets.sif --help

The runscript prepends ``dnndatasets``, as the Docker entrypoint does.
To keep a download after the container exits, bind a directory and
write into it:

.. code-block:: bash

    $ apptainer run --cleanenv \
        --bind "$(pwd)":/workspace \
        /my_images/dnndatasets.sif \
        download food101 --categories pizza,sushi \
        --output-dir /workspace/data

.. _container-licences:

Container licenses
------------------

``Dockerfile`` and ``Singularity.def`` build an image that contains
third-party software, each part under its own license. These include
components under the GPL, AGPL and LGPL:

* the Debian packages ``git`` (GPL-2), ``git-annex`` (AGPL-3+) and
  ``nano`` (GPL-3+);
* FFmpeg with the x264 and x265 encoders (GPL-2+), bundled in the PyAV
  (``av``) wheel that the ``video`` extra installs, together with LGPL
  libraries such as GnuTLS and GMP;
* the Python packages ``annexremote`` (GPL-3.0) and ``patool``
  (GPL-3), which DataLad installs for the ``version-control`` extra.

The ``dnndatasets`` code itself is under the BSD 3-Clause license. If
you redistribute a built image, you must meet the source code
obligations of these licenses.

Troubleshooting
===============

**ImportError: No module named 'dnndatasets'**

The package is not installed in the Python environment you are using.
Run commands through ``uv run`` from the repository; it uses the
project environment in ``.venv``.

**Permission denied errors during installation**

``uv sync`` installs into the project's own virtual environment in
``.venv``, which needs no elevated permissions. Run it as your own
user:

.. code-block:: bash

    uv sync
    uv run dnndatasets --help

**Network or download issues**

Some datasets are large and take a while to download. If you run into
network problems:

- Check that your internet connection is stable.
- If downloads fail consistently, check your firewall settings.

:doc:`usage/troubleshooting` shows how to raise the number of retries
and the timeout of each request.
