:tocdepth: 2

Vision datasets
===============

This page gathers the image datasets in DNNDatasets, for face
recognition, object classification and fine-grained categorization.
Compare them in the table, then follow a dataset's section for the
shortest path to a download.

.. toctree::
   :titlesonly:
   :hidden:

   vision/imagenet1k
   vision/food101
   vision/ecoset
   vision/digiface1m72
   vision/digiface1m5
   vision/things

Quick comparison
----------------

.. list-table::
   :header-rows: 1
   :widths: 15 10 20 15 15 15 15

   * - Dataset
     - Modality
     - Task
     - Size
     - Samples
     - Classes
     - Documentation
   * - **DigiFace1M5**
     - Vision 
     - Face Recognition
     - about 10 GB
     - 499,995
     - 99,999
     - :doc:`vision/digiface1m5`
   * - **DigiFace1M72**
     - Vision 
     - Face Recognition
     - about 15 GB
     - 720k
     - 10k
     - :doc:`vision/digiface1m72`
   * - **ImageNet-1K**
     - Vision 
     - Object Classification
     - ~150 GB
     - ~1.43M
     - 1k
     - :doc:`vision/imagenet1k`
   * - **Food-101**
     - Vision 
     - Fine-grained Category Classification
     - ~5 GB
     - ~101k
     - 101
     - :doc:`vision/food101`
   * - **ecoset**
     - Vision
     - Ecological Object Classification
     - ~154 GiB
     - ~1.5M
     - 565
     - :doc:`vision/ecoset`
   * - **THINGS**
     - Vision
     - Object Concepts
     - ~1.2 GB (``cc0``), ~5.0 GB (``full``)
     - 1,854 (``cc0``), 26,107 (``full``)
     - 1,854
     - :doc:`vision/things`

Datasets
--------

Each section below gives you what you need to download one dataset.
The reference page linked at its end covers the rest: selection
strategies, events structure and worked recipes.

.. _dataset-imagenet1k:

ImageNet-1K
^^^^^^^^^^^

The ILSVRC-2012 benchmark of 1,000 object categories, organized by the
WordNet hierarchy. The hierarchy lets you select categories by
semantic group or exclude them by parent synset.

:Source: `image-net.org <https://image-net.org/>`_
:License: ImageNet Terms of Access, non-commercial research only
   (`terms <https://www.image-net.org/download.php>`_)
:Size: ~150 GB
:Samples: 1,431,167
:Classes: 1,000
:Splits: ``train``, ``validation``, ``test``
:Access: a Hugging Face token, once the terms at
   `ILSVRC/imagenet-1k <https://huggingface.co/datasets/ILSVRC/imagenet-1k>`_
   are accepted; passed as ``DownloadConfig(auth_token=...)`` or set in
   ``HF_TOKEN``

To stream the first ten categories, 50 training images each, pass your
token and set the counts:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, ImageNet1KDownloader
   from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

   config = DownloadConfig(data_dir="./data", auth_token="<your token>")
   config.subset_config = ImageNet1KSubsetConfig(
       num_categories=10, files_per_category=50, split="train",
       random_seed=42,
   )
   ImageNet1KDownloader(config=config).download()

.. code-block:: bash

   HF_TOKEN=<your token> dnndatasets download imagenet1k --n-per-category 50 --splits train

Full reference: :doc:`vision/imagenet1k`

.. _dataset-food101:

Food-101
^^^^^^^^

101 food categories at 1,000 images each, photographed in the wild.
The categories are fine-grained and visually similar, and the
publisher left label noise in the training images.

:Source: `ETH Zurich <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>`_
:License: Foodspotting terms of use
   (`terms <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>`_)
:Size: ~5 GB
:Samples: 101,000
:Classes: 101
:Splits: ``train``, ``test``

To download three categories by name, 30 training images each:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, Food101Downloader
   from dnndatasets.vision.food101 import Food101SubsetConfig

   config = DownloadConfig(data_dir="./data")
   config.subset_config = Food101SubsetConfig(
       categories=["pizza", "sushi", "ice_cream"], files_per_category=30,
       split="train",
   )
   Food101Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download food101 --categories pizza,sushi --n-per-category 30

Full reference: :doc:`vision/food101`

.. _dataset-ecoset:

ecoset
^^^^^^

565 basic-level categories chosen to reflect the objects people name
and encounter. Networks trained on it predict human neural and
behavioral data better than ImageNet-trained ones.

:Source: ``https://files.ikw.uni-osnabrueck.de/ml/ecoset/ecoset.zip``,
   the archive the downloader reads; project page
   `kietzmannlab.org/ecoset <https://www.kietzmannlab.org/ecoset/>`_
:License: `CC BY-NC-SA 2.0 <https://creativecommons.org/licenses/by-nc-sa/2.0/>`_
:Size: ~154 GiB
:Samples: 1,500,000
:Classes: 565
:Splits: ``train``, ``val``, ``test``

.. warning::

   The archive is password-protected. Downloading takes two steps:
   read and accept the license on the Code Ocean capsule, which gives
   the password, then pass it as ``DownloadConfig(password=...)``.

To take twenty validation images from each of the first ten
categories:

.. code-block:: python

   from dnndatasets.api import (
       DownloadConfig, EcosetDownloader, EcosetSubsetConfig,
   )

   config = DownloadConfig(data_dir="./data", password="<from the capsule>")
   config.subset_config = EcosetSubsetConfig(
       splits=["val"], num_categories=10, files_per_category=20,
   )
   EcosetDownloader(config=config).download()

Full reference: :doc:`vision/ecoset`

.. _dataset-digiface1m72:

DigiFace-1M (72 images per identity)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

720,000 rendered face images of 10,000 synthetic identities. No image
shows a real person, so the consent questions of web-collected face
corpora do not arise.

:Source: `microsoft.github.io/DigiFace1M <https://microsoft.github.io/DigiFace1M/>`_
:License: Research Use Only
   (`terms <https://github.com/microsoft/DigiFace1M>`_)
:Size: about 15 GB, five archives of about 2.9 GB
:Samples: 720,000
:Identities: 10,000

To draw 1,000 identities from archive 1, pass ``subsets`` to
``get_digiface1m72_config``:

.. code-block:: python

   from dnndatasets.api import DigiFace1M72Downloader, get_digiface1m72_config

   # 1,000 identities drawn from archive 1 (one archive, about 2.9 GB)
   config = get_digiface1m72_config(subsets=[1], n_ids=1000, random_seed=42)
   config.data_dir = "./data"
   DigiFace1M72Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download digiface1m72 --subsets 1 --n-ids 1000

Without ``subsets``, a count of 2,000 or fewer is drawn from one
archive, about 2.9 GB, and a larger count from the fewest archives
that hold it.

Full reference: :doc:`vision/digiface1m72`

.. _dataset-digiface1m5:

DigiFace-1M (5 images per identity)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

499,995 synthetic face images across 99,999 identities. Compared with
the 72-image release, it holds more identities with fewer images
each, and suits identity recognition more than verification.

:Source: `microsoft.github.io/DigiFace1M <https://microsoft.github.io/DigiFace1M/>`_
:License: Research Use Only
   (`terms <https://github.com/microsoft/DigiFace1M>`_)
:Size: about 10 GB, three archives of about 3.4 GB
:Samples: 499,995
:Identities: 99,999

To take the first 1,000 identities of the release, set
``num_identities``:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, DigiFace1M5Downloader
   from dnndatasets.vision.digiface1m5 import DigiFace1M5SubsetConfig

   config = DownloadConfig(data_dir="./data")
   config.subset_config = DigiFace1M5SubsetConfig(num_identities=1000)
   DigiFace1M5Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download digiface1m5 --n-ids 1000

Full reference: :doc:`vision/digiface1m5`

.. _dataset-things:

THINGS
^^^^^^

1,854 object concepts chosen for concreteness and nameability, with
naturalistic images of each. You can use it to compare human and
model representations: it is the set the THINGS-fMRI, THINGS-MEG and
THINGS-EEG recordings were made with.

Two image sets are published under different terms, and ``edition``
chooses between them. ``"cc0"``, the default, is THINGSplus: one CC0
image per concept, 1,854 in all, which you may share. ``"full"`` is
THINGS: 26,107 images whose copyright belongs to their owners,
released for research and educational use. Reproduction,
distribution and modification are not permitted without the owners'
consent.

:Source: `osf.io/jum2f <https://osf.io/jum2f/>`_
:License: CC0 1.0 (``cc0``); owners' copyright, research use only (``full``)
:Size: ~1.2 GB (``cc0``), ~5.0 GB (``full``)
:Samples: 1,854 (``cc0``), 26,107 (``full``)
:Classes: 1,854
:Splits: none published

.. warning::

   The ``full`` edition needs the archive password. Using that
   password is how you accept its license, so you supply it yourself
   through ``DownloadConfig(password=...)``.

To draw fifty concepts of the default ``cc0`` edition, one image
each:

.. code-block:: python

   from dnndatasets.api import (
       DownloadConfig, ThingsDownloader, ThingsSubsetConfig,
   )

   downloader = ThingsDownloader(
       config=DownloadConfig(
           data_dir="data",
           subset_config=ThingsSubsetConfig(
               num_categories=50, files_per_category=1, random_seed=17
           ),
       )
   )
   result = downloader.download()

Only the images you ask for are fetched. The archive is read over HTTP
byte ranges, so fifty concepts at one image each transfer those 50
images. The ``cc0`` edition holds one image per concept, and a
``files_per_category`` above what a concept holds raises
``ValueError``.

Full reference: :doc:`vision/things`

See also
--------

- :doc:`overview`: all datasets
- :doc:`audition`: audition datasets
- :doc:`video`: video datasets
- :doc:`../usage`: the usage guide
- :doc:`../auto_examples/index`: the gallery examples
   