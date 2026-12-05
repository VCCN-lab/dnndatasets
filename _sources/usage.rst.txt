.. _usage:

Usage guide
===========

This guide walks you through building a stimulus set with dnndatasets,
from choosing a dataset to citing the set in a paper. dnndatasets
downloads the part of a published dataset you select and writes it as
a stimulus set: the stimuli, one events file per split listing every
item, and a record of how the set was built. Each page below covers one
step and links to gallery examples that run it on real data.

Quick start
-----------

To build a set, you create a downloader for the dataset and,
optionally, pass it a configuration naming the items you want. The
example below takes three Food-101 categories with five training
images each:

.. code-block:: python

   from dnndatasets.api import (
       DownloadConfig,
       Food101Downloader,
       Food101SubsetConfig,
   )

   config = DownloadConfig(
       data_dir="./data",
       subset_config=Food101SubsetConfig(
           categories=["pizza", "sushi", "ice_cream"],
           files_per_category=5,
           split="train",
           random_seed=42,
       ),
   )
   result = Food101Downloader(config=config).download()

   print(f"Downloaded to: {result['dataset_dir']}")

The set is written to ``./data/ds-food101_split-train_cat-3_fpc-5``.
The directory name records your selection, and :doc:`usage/layout`
describes the files inside it. The gallery example
:ref:`sphx_glr_auto_examples_vision_plot_food101_basic.py` runs this
download and reads the set back.

Core concepts
-------------

**Registry**
   A central registry lists the available datasets. It starts empty:
   call ``register_builtin_datasets()`` from ``dnndatasets.builtin`` to
   register the shipped datasets, and each one is then reachable by
   name. Looking up a name that is not registered raises
   ``UnknownDatasetError``. See :doc:`usage/datasets`.

**Configuration objects**
   ``DownloadConfig`` sets where a set is written and how the download
   runs. A dataset's ``SubsetConfig`` subclass names the part of the
   dataset the set holds. See :doc:`usage/configuration`.

**BIDS-like naming**
   A set's directory name encodes your selection, for example
   ``ds-digiface1m72_subset-1_ids-3_fpc-5``. Selections that differ in
   categories, splits or counts land in different directories. See
   :doc:`usage/layout`.

**Caching**
   Archives fetched from a publisher are kept in a cache directory.
   Several subsets built from one archive then fetch it only once. See
   :doc:`usage/downloading`.

**Gated sources**
   Some sources are released under an agreement. ImageNet-1K needs a
   Hugging Face token once you have accepted its terms, passed as
   ``DownloadConfig(auth_token=...)`` or set in ``HF_TOKEN``; the
   ImageNet-1K examples in this guide assume you have one of the two.
   ecoset and the full THINGS edition need a password, passed as
   ``DownloadConfig(password=...)``. The gallery example
   :ref:`sphx_glr_auto_examples_vision_plot_ecoset_gated.py` shows
   how a download without the credential is refused.

Guide pages
-----------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Datasets and downloaders
      :link: usage/datasets
      :link-type: doc

      Find a dataset, read its metadata, and create a downloader for
      it.

   .. grid-item-card:: Configuration
      :link: usage/configuration
      :link-type: doc

      Set categories, splits and the number of files per category
      with ``DownloadConfig`` and ``SubsetConfig``.

   .. grid-item-card:: Download behavior
      :link: usage/downloading
      :link-type: doc

      Choose data and cache directories, handle an existing set, check
      integrity, quiet the output, and stream or fetch in bulk.

   .. grid-item-card:: Item selection
      :link: usage/selection
      :link-type: doc

      Trace each item to its source, keep an earlier set's items out,
      and pick ImageNet-1K classes by WordNet node.

   .. grid-item-card:: Directory layout
      :link: usage/layout
      :link-type: doc

      Read a set's directory name, the files it holds, and the columns
      of its events files.

   .. grid-item-card:: Provenance and version control
      :link: usage/provenance
      :link-type: doc

      Read the construction record in ``dataset_description.json``,
      rebuild from a source revision, and track a set with DataLad.

   .. grid-item-card:: Loading downloaded sets
      :link: usage/loading
      :link-type: doc

      Read a set back with ``load_events`` and ``DNNDatasetLoader``,
      and hand it to PyTorch or TensorFlow.

   .. grid-item-card:: Stimulus set comparison
      :link: usage/comparison
      :link-type: doc

      Compare two sets on stimulus features, and find pictures the two
      share.

   .. grid-item-card:: Citation files
      :link: usage/citation
      :link-type: doc

      Paste the methods-section text and BibTeX entry written with
      every set into your paper.

   .. grid-item-card:: Troubleshooting
      :link: usage/troubleshooting
      :link-type: doc

      Common errors and how to fix them.

.. toctree::
   :maxdepth: 2
   :hidden:

   usage/datasets
   usage/configuration
   usage/downloading
   usage/selection
   usage/layout
   usage/provenance
   usage/loading
   usage/comparison
   usage/citation
   usage/troubleshooting

Dataset-specific examples
-------------------------

Every dataset has a reference page with its download options, and
most have gallery examples that download a small slice and read it
back. The examples run when the documentation is built, and the output
on each page comes from running the code.

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Dataset
     - Gallery examples
     - Reference
   * - DigiFace-1M72
     - :ref:`sphx_glr_auto_examples_vision_plot_digiface_basic.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_digiface_fewshot.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_digiface_imbalanced.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_digiface_verification.py`
     - :doc:`datasets/vision/digiface1m72`
   * - DigiFace-1M5
     - none
     - :doc:`datasets/vision/digiface1m5`
   * - Food-101
     - :ref:`sphx_glr_auto_examples_vision_plot_food101_basic.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_food101_multisplit.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_food101_imbalanced.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_food101_heldout.py`,
       :ref:`sphx_glr_auto_examples_records_plot_diagnostics_comparison.py`,
       :ref:`sphx_glr_auto_examples_records_plot_provenance_version_control.py`
     - :doc:`datasets/vision/food101`
   * - ImageNet-1K
     - :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_basic.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_multisplit.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_heldout.py`,
       :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_semantic.py`
     - :doc:`datasets/vision/imagenet1k`
   * - ecoset
     - :ref:`sphx_glr_auto_examples_vision_plot_ecoset_gated.py`
     - :doc:`datasets/vision/ecoset`
   * - THINGS
     - none
     - :doc:`datasets/vision/things`
   * - ESC-50
     - :ref:`sphx_glr_auto_examples_audition_plot_esc50_folds.py`
     - :doc:`datasets/audition/esc50`
   * - FSD50K
     - :ref:`sphx_glr_auto_examples_audition_plot_fsd50k_multilabel.py`
     - :doc:`datasets/audition/fsd50k`
   * - Natural-Sounds-165
     - :ref:`sphx_glr_auto_examples_audition_plot_natural_sounds_165.py`
     - :doc:`datasets/audition/natural_sounds_165`
   * - VGGSound
     - :ref:`sphx_glr_auto_examples_audition_plot_vggsound_subset.py`
     - :doc:`datasets/audition/vggsound`
   * - AudioSet
     - none
     - :doc:`datasets/audition/audioset`
   * - UCF101
     - :ref:`sphx_glr_auto_examples_video_plot_ucf101_classes.py`
     - :doc:`datasets/video/ucf101`
   * - HMDB51
     - :ref:`sphx_glr_auto_examples_video_plot_video_comparison.py`
     - :doc:`datasets/video/hmdb51`

You can browse the full gallery at :doc:`auto_examples/index`, and
filter every dataset in the table at :doc:`datasets/overview`.

Next steps
----------

- :doc:`api_ref` documents every public function and class.
- :doc:`architecture` explains how the package is built and how to add
  a dataset.
- :doc:`datasets/overview` lists every dataset with its license and
  access requirements.
