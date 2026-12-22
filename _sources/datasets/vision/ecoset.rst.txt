ecoset
======

ecoset holds 1.5 million images over 565 basic-level categories, chosen
to reflect the objects people name and encounter. You will meet it in
work comparing brains and deep networks: networks trained on it
produce representations that predict human neural and behavioral data
better than ImageNet-trained ones.

:Source: ``https://files.ikw.uni-osnabrueck.de/ml/ecoset/ecoset.zip``,
   the archive the downloader reads; project page
   `kietzmannlab.org/ecoset <https://www.kietzmannlab.org/ecoset/>`_
:License: `CC BY-NC-SA 2.0 <https://creativecommons.org/licenses/by-nc-sa/2.0/>`_,
   accepted at the `Code Ocean capsule <https://codeocean.com/capsule/9570390>`_
:Size: ~154 GiB
:Samples: 1,500,000
:Classes: 565
:Splits: ``train``, ``val``, ``test``

Access
------

.. warning::

   The ecoset archive is password-protected. You receive the password
   once you have read and accepted the license, and no password ships
   with the package.

Downloading ecoset takes two steps:

1. Read the README and license agreement on the Code Ocean capsule at
   https://codeocean.com/capsule/9570390, which gives the password.
2. Pass that password to the downloader as
   ``DownloadConfig(password=...)``, or on the command line as a file
   holding it with ``--password-file``.

A download without a password raises ``DatasetAccessError`` before
the archive is contacted, and the message names the page where you
accept the terms.

The archive is a single 154 GiB zip of 1,503,109 stored, encrypted
entries, and no per-category download is published. The downloader
reads the archive's directory once. It then fetches only the byte
ranges of the entries you asked for, and decrypts each as it is
written. Ten categories at twenty images each transfer two hundred
images of the 154 GiB.

Download
--------

To take twenty validation images from each of ten categories drawn
under a seed, set ``splits``, ``num_categories`` and
``files_per_category``, and pass the password from the capsule.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, EcosetDownloader, EcosetSubsetConfig,
         )

         config = DownloadConfig(
             data_dir="./data", password="<from the capsule>",
         )
         config.subset_config = EcosetSubsetConfig(
             splits=["val"], num_categories=10, files_per_category=20,
             random_seed=42,
         )
         result = EcosetDownloader(config=config).download()
         print(result["samples_per_split"])

      The result holds ``dataset_dir``, ``num_samples``,
      ``samples_per_split`` (images written to each split),
      ``categories`` (the category directories taken),
      ``label_mapping`` (each category's label) and ``num_stimuli``.

   .. tab-item:: Command line
      :sync: cli

      The command line reads ``--categories``, ``--n-categories``,
      ``--n-per-category``, ``--splits``, ``--random-seed`` and
      ``--password-file`` for ecoset. ``--password-file`` names a file
      holding the archive password; a final line break is not part of
      the password. Keep the file readable by you alone.

      .. code-block:: bash

         install -m 0600 /dev/stdin ~/.config/dnndatasets/ecoset_password
         dnndatasets download ecoset --splits val --n-categories 10 \
             --n-per-category 20 \
             --password-file ~/.config/dnndatasets/ecoset_password

Selection parameters
--------------------

You choose categories and images with the fields of
``EcosetSubsetConfig``.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Meaning
   * - ``splits``
     - ``["train", "val", "test"]``
     - Published splits to take. The validation split is named
       ``val``; any other name raises ``ValueError``. ``split`` names
       one split.
   * - ``categories``
     - ``None``
     - Category directories to take, such as ``0001_man``. An empty
       list or a name ecoset does not hold raises ``ValueError``.
       Takes precedence over ``num_categories``.
   * - ``num_categories``
     - ``None``
     - Number of categories to take when ``categories`` is not given.
       Drawn under ``random_seed``; without a seed, the first in
       sorted order. Every category is taken when neither is given.
   * - ``files_per_category``
     - ``None``
     - Images taken from each category in each split. A category
       holding fewer raises ``ValueError``.
   * - ``sample_fraction``
     - ``None``
     - Share of each category's images in each split, rounded to at
       least one. Setting it together with ``files_per_category``
       raises ``ValueError``.
   * - ``random_seed``
     - ``None``
     - Seeds the draw of categories and of images. Without a seed,
       categories and images are the first in sorted order.
   * - ``exclude_items``
     - ``None``
     - Images to leave out, by their path in the archive
       (``train/0001_man/<image>.jpg``).
   * - ``exclude_items_from``
     - ``None``
     - One or more earlier sets whose images are left out, read from
       their events files.

Excluded images are dropped before a category's images are counted. A
category short by an excluded image fills from the images that remain
(see :doc:`../../usage/selection`).

.. note::

   Labels run from 0 to N-1 over the N selected categories, in the
   sorted order of their directory names. A label's value therefore
   depends on the categories you picked: the same category can carry
   different labels in subsets of different sizes. ``identity_folder``
   and ``category`` name a category the same way in every subset.

Directory name
--------------

A set is written to ``ds-ecoset`` followed by the entities below, in
this order. A request for all three splits, as
``["train", "val", "test"]``, and every category is written
``ds-ecoset`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``split-``
     - ``splits`` differs from ``["train", "val", "test"]``; the
       names joined with ``+`` in the order requested.
     - ``split-val``, ``split-train+val``
   * - ``cat-``
     - ``num_categories`` is given. A list in ``categories`` is not
       written.
     - ``cat-10``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-20``

.. note::

   ``categories``, ``sample_fraction`` and ``random_seed`` are not
   written into the name. Give sets that differ only in them a
   ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Images are written under ``stimuli/<split>/<category>/``. Every split
gets one events file, ``events_<split>.tsv``, with its JSON sidecar.
Rows are sorted by category and image.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The category directory (``0001_man``).
   * - ``label``
     - Label from 0 to N-1 over the selected categories.
   * - ``category``
     - The category without its numeric prefix (``man``); the
       sidecar's ``OriginalName`` is ``category``.
   * - ``split``
     - ``train``, ``val`` or ``test``.
   * - ``image``
     - The image's filename.
   * - ``database``
     - ``ecoset``.
   * - ``stim_file``
     - Path to the image, relative to the set's root.
   * - ``source_ref``
     - The image's path inside the archive
       (``val/0001_man/<image>.jpg``).

To read a set back, see :doc:`../../usage/loading`.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_vision_plot_ecoset_gated.py` shows the
  access requirement ecoset declares, how a download without a
  password is refused, and the directory name a selection writes. It
  downloads nothing.

Citation and license
--------------------

Mehrer, J., Spoerer, C. J., Jones, E. C., Kriegeskorte, N., &
Kietzmann, T. C. (2021). An ecologically motivated image dataset for
deep learning yields better models of human vision. *PNAS*, 118(8),
e2011417118.

The images are released under CC BY-NC-SA 2.0. It permits
non-commercial use with attribution, and adaptations must be shared
under the same license. Each download writes the citation in plain
text, LaTeX and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`imagenet1k`: object categories organized by WordNet
- :doc:`things`: object concepts, the other password-gated image set
- :doc:`../vision`: all vision datasets
- :doc:`../overview`: every dataset, with licenses
