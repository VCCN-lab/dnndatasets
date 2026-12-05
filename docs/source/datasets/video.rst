:tocdepth: 2

Video datasets
==============

This page gathers the video datasets in DNNDatasets, clips of human
actions read from their published archives. Compare them in the
table, then follow a dataset's section for the shortest path to a
download.

.. toctree::
   :titlesonly:
   :hidden:

   video/hmdb51
   video/ucf101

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
   * - **HMDB51**
     - Video
     - Action Recognition
     - ~2.1 GB
     - 6,766
     - 51
     - :doc:`video/hmdb51`
   * - **UCF101**
     - Video
     - Action Recognition
     - ~7.0 GB
     - 13,320
     - 101
     - :doc:`video/ucf101`

.. note::

   The original hosts publish both datasets as RAR archives, which
   Python cannot read without an external tool. Each is retrieved from
   a mirror on the Hugging Face Hub that repackages it as a single zip
   archive of AVI clips, one directory per class. The zip is read by
   byte range: selecting a few classes transfers only their clips.
   The official train/test splits of either dataset are published
   separately and are not retrieved. A set is written as one split,
   and its events sidecar says so.

Datasets
--------

Each section below gives you what you need to download one dataset.
The reference page linked at its end covers the rest: class and clip
selection, events structure and the gallery examples.

.. _dataset-hmdb51:

HMDB51
^^^^^^

6,766 clips of 51 human actions, collected from films and public video
archives. Each clip carries one action label.

:Source: `HMDB51 <https://serre.lab.brown.edu/hmdb51.html>`_
:Retrieved from: ``innat/HMDB51`` on the Hugging Face Hub, at a
   recorded revision
:License: Research use; see the HMDB51 terms (`terms <https://serre.lab.brown.edu/hmdb51.html>`_)
:Size: ~2.1 GB
:Samples: 6,766
:Classes: 51
:Splits: none retrieved; a set is written as the single split ``all``

To take two clips each of two named classes:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, Hmdb51Downloader
   from dnndatasets.api import Hmdb51SubsetConfig

   config = DownloadConfig(data_dir="./data")
   config.subset_config = Hmdb51SubsetConfig(
       classes=["throw", "wave"], clips_per_class=2
   )
   Hmdb51Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download hmdb51 --categories throw,wave --n-per-category 2

Full reference: :doc:`video/hmdb51`

.. _dataset-ucf101:

UCF101
^^^^^^

13,320 clips of 101 human actions, collected from YouTube. Each clip
carries one action label.

:Source: `UCF101 <https://www.crcv.ucf.edu/data/UCF101.php>`_
:Retrieved from: ``quchenyuan/UCF101-ZIP`` on the Hugging Face Hub, at
   a recorded revision
:License: Research use; see the UCF101 terms (`terms <https://www.crcv.ucf.edu/data/UCF101.php>`_)
:Size: ~7.0 GB
:Samples: 13,320
:Classes: 101
:Splits: none retrieved; a set is written as the single split ``all``

To draw five classes under a seed, three clips each:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, Ucf101Downloader
   from dnndatasets.api import Ucf101SubsetConfig

   config = DownloadConfig(data_dir="./data")
   config.subset_config = Ucf101SubsetConfig(
       num_classes=5, clips_per_class=3, random_seed=42
   )
   Ucf101Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download ucf101 --n-categories 5 --n-per-category 3 --random-seed 42

Full reference: :doc:`video/ucf101`

Output structure
----------------

Video datasets are written in the same BIDS-like layout as the vision
and audition datasets, with clips under ``stimuli/all/<class>/`` and one
``events_all.tsv`` describing each clip: ``identity_folder``, ``label``,
``class_name``, ``split``, ``database``, ``stim_file``, ``clip`` and
``source_ref``, the clip's path inside the archive. The directory name
counts the classes and the clips per class, as in
``ds-ucf101_cat-4_cpc-2``.

Video dataset contributions
---------------------------

To contribute a video dataset downloader:

1. See :doc:`../architecture` for implementation guidelines.
2. A dataset published as one zip of class directories can build on
   ``ZipVideoDownloader`` in ``dnndatasets/video/zip_video.py``, which
   HMDB51 and UCF101 share.
3. Record the source's revision where it is a Hugging Face
   repository.

Dataset requests
----------------

If you need a specific video dataset:

1. Open an issue on `GitHub <https://github.com/VCCN-lab/dnndatasets/issues>`_
2. Provide dataset details (name, URL, license)
3. Describe your use case
4. If possible, provide download URLs and example code

See also
--------

- :doc:`overview`: all datasets
- :doc:`vision`: vision datasets
- :doc:`audition`: audition datasets
- :doc:`../usage`: the usage guide
- :doc:`../auto_examples/index`: the gallery examples
