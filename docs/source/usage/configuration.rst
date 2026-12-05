Configuration
=============

This page shows you how to describe a download with two objects.
``DownloadConfig`` sets where the set is written and how the download
behaves: directories, naming, network settings, output and
credentials. A ``SubsetConfig`` names the part of the dataset the set
holds: categories, splits and the number of items per category. You
pass the subset configuration inside the download configuration, as
``DownloadConfig(subset_config=...)``.

Download configuration
----------------------

``DownloadConfig`` holds the settings that apply to every dataset. You
need one whenever a default does not suit you: a data directory on
another disk, a shared archive cache, a source that needs a
credential, or a script that should print nothing. Every field has a
default, so you only name the fields you change. The example below
spells out the common ones:

.. code-block:: python

   from dnndatasets.api import DownloadConfig
   from pathlib import Path

   config = DownloadConfig(
       # Directory settings
       data_dir='./datasets',           # Where sets are written
       cache_dir=Path.home() / '.cache' / 'dnndatasets',  # Where fetched archives are kept

       # BIDS naming: the directory name encodes the selection
       use_bids_naming=True,             # Names like "ds-imagenet1k_split-train_cat-10_fpc-50"
       dataset_prefix='ds',              # Prefix for dataset directories (BIDS convention)

       # Download behavior
       force_download=False,             # If True, overwrite an existing set; if False, raise FileExistsError
       verify_integrity=True,            # Compare downloads with checksums a source publishes

       # Network settings
       max_retries=3,                    # Number of retry attempts for failed downloads
       timeout=300,                      # Timeout in seconds for each download request
       chunk_size=8192,                  # Download chunk size in bytes

       # Progress and logging
       show_progress=True,               # Display progress bars during download
       verbose=True,                     # Print status messages
   )

The fields fall into groups, each described in :doc:`downloading`:

- ``data_dir`` and ``cache_dir`` keep the finished sets apart from the
  archives they were cut from. Several subsets of one archive then
  fetch it once.
- ``force_download`` sets the behavior when the set's directory
  already holds a set.
- ``verify_integrity`` compares a download with the checksums its
  source publishes.
- Raise ``max_retries`` and ``timeout`` on an unreliable network.
- Turn off ``show_progress`` and ``verbose`` for scripts and batch
  jobs whose output goes to a log file.
- ``mode`` chooses between streaming and bulk retrieval, ``revision``
  names the commit of a Hugging Face source to read, and
  ``version_control`` places the finished set under DataLad.
- ``auth_token``, ``username`` and ``password`` carry the credentials
  a gated source needs.

Subset configuration
--------------------

A subset configuration names the part of a dataset a set holds. Each
dataset has its own subclass (``ImageNet1KSubsetConfig``,
``DigiFace1M72SubsetConfig``, ``Esc50SubsetConfig`` and so on) with the
fields that dataset reads. A face dataset selects identities, an
object dataset categories, ESC-50 folds and Natural-Sounds-165
supercategories. A field the dataset does not read is refused with a
``TypeError``. ``NaturalSounds165SubsetConfig`` given ``categories``
or ``files_per_category`` raises ``ValueError`` naming
``supercategories`` or ``files_per_supercategory``. You can find the
fields of each dataset on its reference page.

A few ways to fill in a subset configuration:

.. code-block:: python

   from dnndatasets.api import DigiFace1M72SubsetConfig, ImageNet1KSubsetConfig

   # Number of identities, for a face recognition dataset
   subset = DigiFace1M72SubsetConfig(num_identities=1000)

   # Category selection, for an object classification dataset
   subset = ImageNet1KSubsetConfig(
       categories=['n01440764', 'n01443537', 'n01484850'],  # WordNet synsets
   )

   # Split and number of items per category
   subset = ImageNet1KSubsetConfig(
       splits=['train'],                 # Training split only
       files_per_category=10,            # Ten items from each category
   )

   # Semantic groups combined with a split and a per-category count
   subset = ImageNet1KSubsetConfig(
       semantic_categories=['vehicles', 'animals'],  # Predefined groups
       splits=['train'],                             # Training split only
       files_per_category=50,                        # Fifty images from each category
   )

Your selection is recorded in the set's ``dataset_description.json``
and encoded in its directory name (see :doc:`layout` and
:doc:`provenance`). Sets that differ only in ``random_seed``, or in
``sample_fraction`` outside AudioSet, share a directory name and need
a ``data_dir`` each.

Sample fraction
^^^^^^^^^^^^^^^

``sample_fraction`` takes a share of each category and keeps the class
proportions of the source. It works where a category's size is known
before anything is retrieved: ecoset, HMDB51 and UCF101, which read an
archive listing first, and AudioSet and VGGSound, whose published
indexes are read whole before anything is selected. The other datasets
select items while reading them and do not know a category's size in
time. They refuse ``sample_fraction``; use ``files_per_category`` to
set the count there. AudioSet writes the share into the directory name
in whole percent, as ``frac-29pct`` for 0.29. A fraction finer than a
whole percent, such as 0.005, therefore raises ``ValueError`` there.

The share is taken of the items left once the other filters have been
applied. Asking for a tenth of a class in VGGSound's ``test`` split
takes a tenth of that class's ``test`` rows, not of its rows across
both splits. For the multi-label AudioSet the population is the
segments carrying a label. A segment kept for one of its labels counts
towards the share of each of its other requested classes, as it does
for ``files_per_category``.

The example below takes a fifth of one ecoset category:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, EcosetSubsetConfig

   # A fifth of the images of one ecoset category
   config = DownloadConfig(
       password='<from the license step>',  # see the ecoset page
       subset_config=EcosetSubsetConfig(
           categories=['0001_man'],  # ecoset's directory names
           sample_fraction=0.2,
           splits=['train'],
       ),
   )

Files per category with multiple splits
---------------------------------------

``files_per_category`` sets the size of a set together with the splits
it reads. By default the count applies to **each split independently**:
you get that many files from each split. ``split_ratios`` divides the
count between the splits. Keep the default when every split
should hold the same number of items per category. Use ratios when you
want a fixed total per category divided between training and
evaluation.

**Default behavior (one count per split):**

.. code-block:: python

   from dnndatasets.api import DownloadConfig, ImageNet1KDownloader
   from dnndatasets.vision.imagenet1k import ImageNet1KSubsetConfig

   # 10 images per category from EACH split
   config = DownloadConfig(
       data_dir='./data',
       subset_config=ImageNet1KSubsetConfig(
           num_categories=30,
           files_per_category=10,          # Applied to each split
           splits=['train', 'validation'],
       ),
   )
   result = ImageNet1KDownloader(config=config).download()

   # Result:
   #   - Train: 10 images x 30 categories = 300 images
   #   - Validation: 10 images x 30 categories = 300 images
   #   - Total: 20 images per category (10 + 10)

**split_ratios distributes the count:**

.. code-block:: python

   # 10 images per category in total, distributed across the splits
   config = DownloadConfig(
       data_dir='./data',
       subset_config=ImageNet1KSubsetConfig(
           num_categories=30,
           files_per_category=10,          # Total across all splits
           splits=['train', 'validation'],
           split_ratios={
               'train': 0.7,               # 70% = 7 images
               'validation': 0.3,          # 30% = 3 images
           },
       ),
   )
   result = ImageNet1KDownloader(config=config).download()

   # Result:
   #   - Train: 7 images x 30 categories = 210 images
   #   - Validation: 3 images x 30 categories = 90 images
   #   - Total: 10 images per category (7 + 3)

Each per-split count is rounded down. Ratios that do not divide the
per-category count evenly therefore yield slightly fewer items in
total. The splits of a set are written side by side: one directory per
split under ``stimuli/`` and one events file per split.

In the gallery,
:ref:`sphx_glr_auto_examples_vision_plot_food101_multisplit.py` and
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_multisplit.py`
download two splits with one count each, and
:ref:`sphx_glr_auto_examples_records_plot_provenance_version_control.py`
divides four images per category three to one with ``split_ratios``.

Splits named by ratios
^^^^^^^^^^^^^^^^^^^^^^

``split_ratios`` names the splits as well as sizing them. If you give
ratios for ``train`` and ``validation`` without setting ``splits``,
both are downloaded in those proportions. If you set ``splits`` as
well, a ratio for a split that is not in it is refused.

For a source that publishes no splits, such as the DigiFace sets,
ratios cut the source's single pool into splits. See
:ref:`ratio-partitioning` for how the pool is cut.
