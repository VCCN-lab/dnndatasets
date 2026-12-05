===================================================================================================
dnndatasets: dataset downloading for research at the intersection of deep learning and neuroscience
===================================================================================================

.. image:: https://img.shields.io/badge/python-3.11+-blue.svg
        :target: https://www.python.org/downloads/release/python-3110/

.. image:: https://img.shields.io/badge/License-BSD_3--Clause-blue.svg
        :target: https://opensource.org/licenses/BSD-3-Clause

.. image:: https://img.shields.io/badge/code%20style-black-000000.svg
        :target: https://github.com/psf/black

.. image:: https://img.shields.io/github/repo-size/VCCN-lab/dnndatasets.svg
        :target: https://github.com/VCCN-lab/dnndatasets

.. image:: https://img.shields.io/github/issues/VCCN-lab/dnndatasets.svg
        :target: https://github.com/VCCN-lab/dnndatasets/issues

.. image:: https://img.shields.io/github/issues-pr/VCCN-lab/dnndatasets.svg
        :target: https://github.com/VCCN-lab/dnndatasets/pulls

.. image:: https://img.shields.io/github/license/VCCN-lab/dnndatasets.svg
        :target: https://github.com/VCCN-lab/dnndatasets

Welcome to dnndatasets. The package downloads the images, sounds or
videos you select from a published dataset and writes them as a
stimulus set, ready to train a network on or to present in an
experiment. It is made for researchers working between deep learning
and neuroscience who need stimulus sets they can rebuild, compare and
cite.

.. grid:: 1 1 2 2
    :gutter: 3

    .. grid-item-card:: 🚀 Getting started
        :link: installation
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        Install dnndatasets with uv, or build a container image.

        **Quick install:** ``git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets && uv sync``

    .. grid-item-card:: 📖 Usage guide
        :link: usage
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        Step-by-step pages on choosing a dataset, selecting items,
        downloading, loading a set and citing it.

    .. grid-item-card:: 📊 Dataset registry
        :link: datasets/overview
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        A table of every dataset you can download, with its size,
        license, access requirements and download options.

    .. grid-item-card:: 💡 Examples
        :link: auto_examples/index
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        Gallery examples that download a small slice of a dataset and
        read it back.

Overview
========

Every set you build comes with one events file per split listing each
stimulus, a record of how the set was built, a checksum for every file,
and a methods paragraph with a BibTeX entry for your paper.

Key features
------------

.. grid:: 1 1 3 3
    :gutter: 2

    .. grid-item-card:: 🔧 Registry
        :link: api_ref
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Look up a shipped dataset by name and create its downloader.

        +++
        ``register_builtin_datasets()`` registers the shipped datasets

    .. grid-item-card:: 📊 Progress output
        :link: usage/downloading
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        A progress bar for each file fetched, and status messages along
        the way.

        +++
        ``show_progress`` and ``verbose`` turn them off


    .. grid-item-card:: 🗂️ Archives
        :link: usage/downloading
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Zip archives are fetched whole or read by byte range.

        +++
        Only the entries you selected are extracted into the set

    .. grid-item-card:: 🎯 Configuration
        :link: usage/configuration
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Data and cache directories, retries, timeouts and output, all
        set in one ``DownloadConfig``.

        +++
        A ``SubsetConfig`` names the classes, splits and counts

    .. grid-item-card:: 🤗 Hugging Face Hub
        :link: usage/downloading
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Five datasets are read from the Hugging Face Hub, at a revision
        the set records.

        +++
        ImageNet-1K and Food-101 can be streamed item by item

    .. grid-item-card:: 🎲 Selective downloads
        :link: usage/selection
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Pick classes by name or by semantic group, and ImageNet-1K
        classes by WordNet node.

        +++
        Leave out the items or classes of an earlier set

|

Quick example
=============

The two tabs below each build a small set with a configuration helper.

.. tab-set::

    .. tab-item:: DigiFace-1M72 identities

        This example downloads 1000 face identities from the first
        DigiFace-1M72 archive. You pass the archive and the number of
        identities to ``get_digiface1m72_config`` and hand the
        configuration to the downloader. ``download()`` returns a
        dictionary describing the set, with its directory under
        ``dataset_dir`` and the number of stimuli under ``num_stimuli``.

        .. code-block:: python

            from dnndatasets.api import get_digiface1m72_config, DigiFace1M72Downloader

            # 1000 identities drawn from archive 1 (about 2.9 GB); without
            # subsets, a count of 2000 or fewer is drawn from one archive
            config = get_digiface1m72_config(subsets=[1], n_ids=1000, random_seed=42)
            downloader = DigiFace1M72Downloader(config=config)
            result = downloader.download()

            print(f"Downloaded to: {result['dataset_dir']}")

    .. tab-item:: ImageNet-1K categories

        This example takes five ImageNet-1K categories with 500 images
        each, from the training split only. You name each category by
        its published ImageNet-1K class name, written exactly as
        published.

        .. code-block:: python

            from dnndatasets.api import get_imagenet1k_config, ImageNet1KDownloader

            # Published class names and the number of images per category
            category_names = [
                "goldfish, Carassius auratus",
                "tabby, tabby cat",
                "German shepherd, German shepherd dog, German police dog, alsatian",
                "sports car, sport car",
                "cheeseburger",
            ]

            config = get_imagenet1k_config(
                category_names=category_names,
                files_per_category=500,
                splits=["train"],
                random_seed=42,
            )

            downloader = ImageNet1KDownloader(config=config)
            result = downloader.download()

            print(f"Downloaded to: {result['dataset_dir']}")


Installation
============

dnndatasets needs Python 3.11 or later. You can install it from a
clone of the repository, or run it in a container you build from the
repository's recipes.

.. tab-set::

   .. tab-item:: From source

      Clone the repository and run ``uv sync``. It creates ``.venv``
      and installs the versions ``uv.lock`` resolves, the ones the
      package is tested against. Replace ``<extras>`` with the
      optional dependency groups you need, for example ``torch``:

      .. code-block:: bash

         git clone https://github.com/VCCN-lab/dnndatasets.git && cd dnndatasets && uv sync --extra <extras>
         uv run dnndatasets --help

      If you plan to contribute, add the testing and documentation
      tools:

      .. code-block:: bash

         uv sync --extra dev --extra docs

   .. tab-item:: Software containers

      No prebuilt image is published. You build one from the two
      recipes in the repository: ``Dockerfile`` for Docker and
      ``Singularity.def`` for Apptainer and Singularity. The image
      carries the version of the checkout you build it from, and the
      environment ``uv.lock`` resolves.

      .. tab-set::

         .. tab-item:: Docker

            Build the image and print the command-line help:

            .. code-block:: bash

               # From the repository root
               docker build -t dnndatasets:local .
               docker run -ti --rm dnndatasets:local --help

         .. tab-item:: Apptainer / Singularity

            Use Apptainer on HPC systems that do not allow Docker.
            Where a cluster ships ``singularity``, the same commands
            work with it.

            .. code-block:: bash

               # From the repository root
               apptainer build --fakeroot dnndatasets.sif Singularity.def
               apptainer run --cleanenv dnndatasets.sif --help

      The image runs the ``dnndatasets`` command line directly. It
      contains third-party software under the GPL, AGPL and LGPL
      licenses; read :ref:`container-licences` before you pass a built
      image on to others.

The :doc:`installation guide <installation>` covers each route in
detail, along with common problems.

Support and contributing
========================

.. grid:: 1 1 2 2
    :gutter: 3

    .. grid-item-card:: 🐛 Report issues
        :class-card: sd-border-0
        :shadow: sm

        Tell us about a bug, or a feature you need.

        +++
        `Open an issue on GitHub <https://github.com/VCCN-lab/dnndatasets/issues>`_

    .. grid-item-card:: 📬 Request datasets
        :class-card: sd-border-0
        :shadow: sm

        Ask for a dataset you want to download with dnndatasets.

        +++
        `Submit a dataset request <https://github.com/VCCN-lab/dnndatasets/issues/new>`_

    .. grid-item-card:: 📚 API reference
        :link: api_ref
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Every public module, class and function, with its parameters.

        +++
        Public names are imported from ``dnndatasets.api``

    .. grid-item-card:: 🔄 Changelog
        :link: release-history
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        The changes in each release.

        +++
        Release history

|

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Getting Started

   installation
   usage
   architecture

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Datasets

   datasets/overview
   datasets/vision
   datasets/audition
   datasets/video

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Dataset Examples

   auto_examples/index

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Reference

   api_ref
   contributing
   release-history
