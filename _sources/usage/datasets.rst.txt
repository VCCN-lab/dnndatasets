Datasets and downloaders
========================

This page helps you find a dataset for your experiment, read its
metadata, and create the downloader that builds a set from it. Every
supported dataset has a registered downloader: a class that knows
where the source is published, how to read it, and how to write your
selection as a stimulus set.

Datasets
--------

The :doc:`../datasets/overview` page holds a queryable table of every
registered dataset, with its modality, tasks, number of classes, size,
published splits, license, access requirement and retrieval modes.
Filter that table to find a dataset quickly: for example every audio
dataset that is open to download, or every dataset with at least 100
classes. Each row links to the dataset's section on its modality page,
which in turn links to the dataset's reference page.

Available datasets
^^^^^^^^^^^^^^^^^^

You can get the same information from Python. The registry starts
empty, so call ``register_builtin_datasets()`` first; every lookup by
name below assumes you have. ``list_available_datasets()`` returns the
registered names, the ones you create a downloader with, and
``print_available_datasets()`` prints each with its description, size,
sample count and number of classes:

.. code-block:: python

   from dnndatasets.api import list_available_datasets, print_available_datasets
   from dnndatasets.builtin import register_builtin_datasets

   register_builtin_datasets()

   # The registered names
   datasets = list_available_datasets()
   print(datasets)  # ['digiface1m72', 'digiface1m5', 'imagenet1k', ...]

   # Each name with its description, size and counts
   print_available_datasets()

Dataset information
^^^^^^^^^^^^^^^^^^^

``get_dataset_info`` returns a dataset's ``DatasetInfo``, the metadata
the package records about the published source. Use it to check a
dataset's size, number of classes, published splits and license before
you download anything:

.. code-block:: python

   from dnndatasets.api import get_dataset_info
   from dnndatasets.builtin import register_builtin_datasets

   register_builtin_datasets()

   info = get_dataset_info('digiface1m72')
   print(f"Name: {info.name}")
   print(f"Description: {info.description}")
   print(f"Size: {info.size_gb} GB")
   print(f"Samples: {info.num_samples:,}")
   print(f"Classes: {info.num_classes}")
   print(f"License: {info.license}")

``get_all_dataset_info()`` returns the same record for every
registered dataset, keyed by name. The overview table is generated
from it.

Downloader creation
-------------------

You create one downloader per set. It reads its ``DownloadConfig``
when you create it, and ``download()`` builds the set and returns a
dictionary describing it, with the set's directory under
``dataset_dir``. There are four ways to create a downloader, and all
four build the same set from the same selection.

.. tab-set::

   .. tab-item:: Registry

      ``create_dataset_downloader`` looks a dataset up by its
      registered name. Use it when your code takes the dataset name as
      a parameter, such as a script that builds the same selection
      from several datasets:

      .. code-block:: python

         from dnndatasets.api import DownloadConfig, create_dataset_downloader
         from dnndatasets.builtin import register_builtin_datasets

         register_builtin_datasets()

         # Default configuration
         downloader = create_dataset_downloader('food101')

         # With a configuration
         config = DownloadConfig(data_dir='./my_datasets')
         downloader = create_dataset_downloader('food101', config=config)

   .. tab-item:: Direct instantiation

      You can create a dataset's downloader class directly, with a
      ``DownloadConfig`` carrying the dataset's own subset
      configuration. The gallery examples use this form, and it shows
      every field of your selection in one place:

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig,
             Food101Downloader,
             Food101SubsetConfig,
         )

         config = DownloadConfig(
             data_dir='./datasets',
             subset_config=Food101SubsetConfig(
                 categories=['pizza', 'sushi'],
                 files_per_category=5,
                 split='train',
             ),
         )
         downloader = Food101Downloader(config=config)

   .. tab-item:: Configuration helpers

      DigiFace-1M72, Food-101 and ImageNet-1K have helpers that return
      a complete ``DownloadConfig`` from keyword arguments:
      ``get_digiface1m72_config``, ``get_food101_config``,
      ``get_imagenet1k_config`` and, for a selection by WordNet node,
      ``get_imagenet1k_wordnet_config``. Arguments you leave out take
      the helper's defaults. For example, ``get_imagenet1k_config``
      streams the train and validation splits unless you say
      otherwise:

      .. code-block:: python

         from dnndatasets.api import get_imagenet1k_config, ImageNet1KDownloader

         config = get_imagenet1k_config(
             categories=['n01440764', 'n01443537'],  # WordNet synsets
             splits=['train'],
             files_per_category=500,
         )
         downloader = ImageNet1KDownloader(config=config)

   .. tab-item:: Command line

      The ``dnndatasets`` command builds a set without any Python.
      ``dnndatasets download --help`` lists the flags. A flag the
      named dataset does not read is refused:

      .. code-block:: bash

         dnndatasets list
         dnndatasets info food101
         dnndatasets download food101 --categories pizza,sushi \
             --n-per-category 5 --splits train --random-seed 42 -o ./data

In the gallery,
:ref:`sphx_glr_auto_examples_vision_plot_food101_basic.py` creates a
Food-101 downloader directly,
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_basic.py` an
ImageNet-1K one, and
:ref:`sphx_glr_auto_examples_vision_plot_digiface_basic.py` a
DigiFace-1M72 one. The DigiFace example also lists the archives your
selection needs before anything is downloaded.
