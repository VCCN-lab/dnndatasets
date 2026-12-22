Food-101
========

Food-101 holds 101 food categories at 1,000 photographs each, taken in
the wild. You can use it for fine-grained classification, where the
categories are visually similar and a network has to tell similar
dishes apart.

The publisher rescaled the images to at most 512 pixels on a side.
Each category holds 750 training images, left uncleaned by the
publisher so that they keep some label noise, and 250 test images,
checked by hand.

:Source: `ETH Zurich <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>`_
:Retrieved from: ``ethz/food101`` on the Hugging Face Hub, at a
   recorded revision
:License: Foodspotting terms of use
   (`terms <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>`_)
:Size: ~5 GB
:Samples: 101,000 (75,750 train, 25,250 test)
:Classes: 101
:Splits: ``train``, ``test``

Access
------

The images are read from the Hugging Face mirror, and you need no
account or token. The mirror calls the held-out half ``validation``.
You ask for it as ``test``, the name the publication uses.

You can read a split in one of two retrieval modes:

- Bulk retrieval is the default, and Food-101's first declared mode.
  The first download fetches the split's parquet files into the
  Hugging Face datasets cache and reads the selected images from
  there. Later downloads of the same split read the cache.
- Streaming (``streaming=True`` or ``DownloadConfig(mode="stream")``)
  reads the split row by row, writes nothing to the cache, and stops
  once every selected category has its images.

:doc:`../../usage/downloading` describes both modes.

Every split of a download is read at one revision of the mirror. The
revision is resolved when the download starts and recorded as
``SourceVersion`` in ``dataset_description.json``. To read an earlier
revision, pass ``DownloadConfig(revision=...)`` (see
:doc:`../../usage/provenance`).

Download
--------

To download three categories by name, five training images each, list
them in ``categories``. The seed decides which five images you get, so
the same configuration rebuilds the same set.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, Food101Downloader, Food101SubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = Food101SubsetConfig(
             categories=["pizza", "sushi", "ice_cream"],
             files_per_category=5,
             splits=["train"],
             random_seed=42,
         )
         result = Food101Downloader(config=config).download()
         print(result["num_images"], result["categories"])

      The result holds ``status`` (``"success"``), ``dataset_dir``,
      ``num_images``, ``skipped_entries`` (rows the mirror could not
      yield as a JPEG), ``num_categories``, ``categories`` (the names
      taken), ``splits`` and ``num_stimuli``. Where the directory
      already holds the set, ``status`` is ``"exists"`` and nothing is
      downloaded.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download food101 \
             --categories pizza,sushi,ice_cream \
             --n-per-category 5 --splits train

      ``--categories`` names the categories, and ``--n-per-category``
      sets the images per category and split. ``--splits`` defaults
      to ``train`` and ``--random-seed`` to 42. Without
      ``--categories``, the first ten categories are taken.

With no selection, the downloader takes the first ten categories
(labels 0 to 9) of both splits, with every image they hold, and writes
them to ``ds-food101_split-train+test_cat-10``.

Selection parameters
--------------------

You choose categories and images with the fields of
``Food101SubsetConfig``. When you give more than one way of naming
categories, the first of these wins: ``category_ids``,
``category_names``, ``categories``, ``semantic_categories``, and
otherwise a count.

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - Parameter
     - Default
     - Meaning
   * - ``splits``
     - ``None``
     - Splits to read, ``train`` and ``test``; both when unset. Any
       other name, ``validation`` among them, raises ``ValueError``. A
       single ``split`` is read as ``splits``.
   * - ``categories``
     - ``None``
     - Category names as Food-101 publishes them (``ice_cream``) or
       indices, mixed.
   * - ``category_ids``
     - ``None``
     - Category indices, 0 to 100.
   * - ``category_names``
     - ``None``
     - Category names as Food-101 publishes them.
   * - ``semantic_categories``
     - ``None``
     - Semantic groups whose categories are taken (see
       `Semantic groups`_).
   * - ``num_categories``
     - ``None``
     - Number of categories, 1 to 101, when none are listed; 10 when
       unset. Given beside a list, it must equal the number listed.
   * - ``category_selection_mode``
     - ``"sequential"``
     - How a count is filled: ``"sequential"`` takes the lowest
       labels, ``"random"`` a draw under ``random_seed``.
   * - ``random_seed``
     - ``42``
     - Seeds the ``"random"`` category draw and, in bulk mode, the
       draw of images within each category. The categories are drawn
       with a generator of their own, so Python's global ``random``
       state is left as it was.
   * - ``files_per_category``
     - ``None``
     - Images taken from each category in each split; every image when
       unset.
   * - ``split_ratios``
     - ``None``
     - Each split's share of ``files_per_category``
       (see `Multiple splits`_).
   * - ``streaming``
     - ``None``
     - ``True`` streams, ``False`` reads in bulk; unset, the split is
       read in bulk.
   * - ``exclude_existing_dataset``
     - ``None``
     - An earlier Food-101 set whose categories are left out of a
       counted selection. A listed category the set holds raises
       ``ValueError`` (see `Held-out categories`_).
   * - ``exclude_items``
     - ``None``
     - Images to leave out, as ``<split>:<position>`` (``train:7505``).
   * - ``exclude_items_from``
     - ``None``
     - One or more earlier sets whose images are left out, read from
       their events files.
   * - ``total_files``
     - ``None``
     - Not applied by Food-101; any value other than ``None`` raises
       ``ValueError``.

A category name that Food-101 does not publish, or an index outside 0
to 100, raises ``ValueError``.
``Food101Downloader().get_category_names()`` returns the 101 published
names in label order, read from the mirror. A streamed download
resolves names against the list built into the package and reads no
metadata from the mirror.

``sample_fraction`` is refused: a stream chooses its images while
reading and never holds a category's size. Excluded images are dropped
before a category's images are counted, in either mode. See
:doc:`../../usage/selection` for item references and exclusion across
all datasets, and :doc:`../../usage/configuration` for the
``DownloadConfig`` fields.

Configuration helper
^^^^^^^^^^^^^^^^^^^^

``get_food101_config`` builds a ``DownloadConfig`` for you. It takes
the fields above, ``data_dir`` (``"./dnndatasets"``), a ready
``subset_config`` that replaces them, and further ``DownloadConfig``
fields as keywords. ``splits`` defaults to both splits and
``streaming`` to ``False``. A ``random_seed`` or
``category_selection_mode`` you leave unset keeps the subset
configuration's default.

To draw ten categories at random, 100 training images each, set
``category_selection_mode="random"``:

.. code-block:: python

   from dnndatasets.api import Food101Downloader, get_food101_config

   config = get_food101_config(
       num_categories=10,
       category_selection_mode="random",
       files_per_category=100,
       splits="train",
       random_seed=42,
   )
   Food101Downloader(config=config).download()

Semantic groups
^^^^^^^^^^^^^^^

``semantic_categories`` takes every category in one or more named
groups. A category may belong to several groups, and some belong to
none. A name that is not a group raises ``ValueError``. You find the
full membership of every group in
``dnndatasets.vision.food101.FOOD101_SEMANTIC_CATEGORIES``.

.. list-table::
   :header-rows: 1
   :widths: 18 62 20

   * - Group
     - Members
     - Categories
   * - ``vegetables``
     - Dishes built on a vegetable or legume (``beet_salad``,
       ``edamame``, ``falafel``, ``hummus``)
     - 10
   * - ``meat``
     - Red meat and pork dishes (``baby_back_ribs``, ``filet_mignon``,
       ``pork_chop``, ``steak``)
     - 7
   * - ``poultry``
     - Chicken and duck dishes (``chicken_curry``, ``chicken_wings``,
       ``peking_duck``)
     - 5
   * - ``seafood``
     - Fish and shellfish dishes (``fish_and_chips``,
       ``grilled_salmon``, ``mussels``, ``sushi``)
     - 16
   * - ``fried``
     - Deep-fried and pan-fried preparations (``churros``, ``donuts``,
       ``fried_calamari``, ``onion_rings``)
     - 9
   * - ``grilled``
     - Grilled and barbecued dishes (``grilled_salmon``,
       ``hamburger``, ``steak``)
     - 8
   * - ``breakfast``
     - Breakfast and brunch dishes (``eggs_benedict``,
       ``french_toast``, ``pancakes``, ``waffles``)
     - 8
   * - ``desserts``
     - Sweet dishes, pastries and frozen desserts (``cheesecake``,
       ``chocolate_cake``, ``ice_cream``, ``tiramisu``)
     - 20
   * - ``italian``
     - Italian dishes (``bruschetta``, ``gnocchi``, ``lasagna``,
       ``pizza``, ``risotto``)
     - 13
   * - ``asian``
     - East and Southeast Asian dishes (``bibimbap``, ``pad_thai``,
       ``pho``, ``ramen``, ``sushi``)
     - 16
   * - ``mexican``
     - Mexican dishes (``breakfast_burrito``, ``guacamole``,
       ``nachos``, ``tacos``)
     - 6
   * - ``indian``
     - Indian dishes (``chicken_curry``, ``samosa``)
     - 2
   * - ``soups``
     - Soups and broths (``clam_chowder``, ``french_onion_soup``,
       ``miso_soup``, ``pho``)
     - 7
   * - ``salads``
     - Salads (``beet_salad``, ``caesar_salad``, ``caprese_salad``,
       ``greek_salad``, ``seaweed_salad``)
     - 5
   * - ``sandwiches``
     - Sandwiches and filled breads (``club_sandwich``,
       ``croque_madame``, ``hamburger``)
     - 7

To take every category of two groups, name them in
``semantic_categories``:

.. code-block:: python

   # Every Asian and Mexican dish, ten training images each
   config.subset_config = Food101SubsetConfig(
       semantic_categories=["asian", "mexican"],
       files_per_category=10,
       splits=["train"],
   )

Held-out categories
^^^^^^^^^^^^^^^^^^^

``exclude_existing_dataset`` leaves out the categories an earlier
Food-101 set holds. They are read from its category directories under
``stimuli/train/`` and ``stimuli/test/``, matched as plain names
(``pizza``) and in the ``NNN_name`` form the downloader writes
(``076_pizza``).

- A counted selection that falls short of ``num_categories`` once they
  are removed is filled from the lowest-numbered categories neither
  set holds. Where too few remain, the download raises ``ValueError``.
- A listed selection (``categories``, ``category_ids``,
  ``category_names`` or ``semantic_categories``) is taken as listed
  and never padded. A listed category the earlier set holds raises
  ``ValueError`` naming it.

The parameter takes one directory. To avoid two earlier sets, build
the new set from a category list, such as ``category_ids`` naming the
categories neither holds.

To draw held-out categories for a second set, pass the first set's
``dataset_dir`` as ``exclude_existing_dataset``:

.. code-block:: python

   from dnndatasets.api import Food101Downloader, get_food101_config

   train = get_food101_config(
       num_categories=30, files_per_category=50, splits="train",
   )
   train_result = Food101Downloader(config=train).download()

   # Fifteen other categories from the test split
   heldout = get_food101_config(
       num_categories=15,
       exclude_existing_dataset=train_result["dataset_dir"],
       files_per_category=20,
       splits="test",
   )
   Food101Downloader(config=heldout).download()

Multiple splits
^^^^^^^^^^^^^^^

Both splits are written side by side in one set, each with its own
stimulus directory and events file, and with the same labels in both.
``files_per_category`` applies to each split. With ``split_ratios``,
it becomes one budget per category, divided between the splits. Each
named split takes its share, truncated, and splits the ratios do not
name divide what remains. A ratio naming a split that is not read, or
a share below one image, raises ``ValueError``.

To divide a budget of 100 images per category between the two splits,
give ``split_ratios``:

.. code-block:: python

   # 80 training and 20 test images per category
   config.subset_config = Food101SubsetConfig(
       categories=["pizza", "sushi", "tacos"],
       splits=["train", "test"],
       split_ratios={"train": 0.8, "test": 0.2},
       files_per_category=100,
   )

Streaming and bulk
^^^^^^^^^^^^^^^^^^

The two retrieval modes take images differently:

- Bulk retrieval reads the split's labels first and draws the images
  of each category under ``random_seed``, so two seeds give two draws.
  A category holding fewer images than you asked for raises
  ``ValueError``.
- A stream is read in the mirror's order. Each category takes the
  first images the stream reaches, and the seed changes only a
  ``"random"`` category draw. A category holding fewer images ends
  with what it holds.

``SubsetInfo`` records which of the two applied (see
:doc:`../../usage/provenance`). To skip the parquet cache, stream with
``streaming=True``:

.. code-block:: python

   # Streamed: no parquet cache, reading stops once each category has 50
   config.subset_config = Food101SubsetConfig(
       num_categories=20,
       files_per_category=50,
       splits=["train"],
       streaming=True,
   )

Directory name
--------------

A set is written to ``ds-food101`` followed by the entities below, in
this order. The splits and the category count are always written. A
field you leave unset is named with the value the download uses for
it.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``split-``
     - Always; the splits read, joined with ``+`` in the order
       requested.
     - ``split-train+test``
   * - ``group-``
     - ``semantic_categories`` is given; sorted and joined with ``+``.
     - ``group-asian+mexican``
   * - ``cat-``
     - Always; the number of categories taken.
     - ``cat-3``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-5``
   * - ``stream``
     - The set was streamed.
     - ``stream``

.. note::

   ``random_seed``, ``category_selection_mode`` and ``split_ratios``
   are not written into the name. Give sets that differ only in them a
   ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Images are written under ``stimuli/<split>/<label>_<category>/``
(``stimuli/train/076_pizza/``) and numbered from ``000000.jpg`` within
each category. Every split gets one events file,
``events_<split>.tsv``, with its sidecar ``events_<split>.json``. Rows
are sorted by category and position.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The category directory, the three-digit label and the name
       (``076_pizza``).
   * - ``label``
     - The category's index among the 101, 0 to 100.
   * - ``category``
     - The category with underscores replaced by spaces
       (``ice cream``); the sidecar's ``OriginalName`` is ``label``,
       what Food-101 on Hugging Face calls it.
   * - ``split``
     - ``train`` or ``test``.
   * - ``identifier``
     - The image's position in the published split, counted from zero.
   * - ``image``
     - The image's filename within ``identity_folder``.
   * - ``database``
     - ``Food-101``.
   * - ``stim_file``
     - Path to the image, relative to the set's root
       (``stimuli/train/076_pizza/000000.jpg``).
   * - ``source_ref``
     - The split and position the image was read from
       (``train:7505``).

``label`` and ``identity_folder`` keep Food-101's own numbering, so a
category carries the same label in every set. :doc:`../../usage/layout`
shows the first rows of a written events file. To read a set back with
pandas, PyTorch or TensorFlow, see :doc:`../../usage/loading`.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_vision_plot_food101_basic.py` downloads
  three categories at five training images each and reads back the
  layout and the events file.
- :ref:`sphx_glr_auto_examples_vision_plot_food101_multisplit.py`
  downloads five categories from both splits and shows that the two
  splits agree on every category's label.
- :ref:`sphx_glr_auto_examples_vision_plot_food101_imbalanced.py`
  assembles a skewed pool from several downloads with different
  counts and measures its imbalance against a balanced control.
- :ref:`sphx_glr_auto_examples_vision_plot_food101_heldout.py`
  downloads Western dishes from ``train`` and Asian dishes from
  ``test`` and checks from the events files that the categories do
  not overlap.
- :ref:`sphx_glr_auto_examples_records_plot_diagnostics_comparison.py`
  runs the pixel-level and per-class diagnostics on two Food-101
  subsets and feeds the summary into a filter.
- :ref:`sphx_glr_auto_examples_records_plot_provenance_version_control.py`
  reads the record a Food-101 set writes about itself and places the
  set under DataLad version control.

Citation and license
--------------------

Bossard, L., Guillaumin, M., & Van Gool, L. (2014). Food-101: Mining
discriminative components with random forests. *ECCV 2014*, 446-461.

The images come from foodspotting.com and are used under its terms of
use, which the Food-101 page links. Each download writes the citation
in plain text, LaTeX and BibTeX under ``sourcedata/citation/``,
together with the selection the set was built from (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`imagenet1k`: object categories from the same Hugging Face
  retrieval
- :doc:`../vision`: all vision datasets
- :doc:`../overview`: every dataset, with licenses
- :doc:`../../usage/troubleshooting`: common download problems
