THINGS
======

THINGS holds 1,854 object concepts, chosen for concreteness and
nameability from a list of English nouns, with naturalistic images of
each. You can use it to compare human and model representations of
objects. It is the stimulus set behind the THINGS-fMRI, THINGS-MEG and
THINGS-EEG recordings, and its concept list and metadata are widely
used in that work.

:Source: `osf.io/jum2f <https://osf.io/jum2f/>`_
:License: CC0 1.0 (``cc0`` edition); owners' copyright, research and
   educational use only (``full`` edition)
:Size: ~1.2 GB (``cc0``), ~5.0 GB (``full``)
:Samples: 1,854 (``cc0``), 26,107 (``full``)
:Classes: 1,854
:Splits: none published

Access
------

The OSF repository publishes two image sets under different terms, and
``edition`` chooses between them. They are not interchangeable: you
may share one and not the other.

.. list-table::
   :header-rows: 1
   :widths: 14 30 28 28

   * - Edition
     - Images
     - Terms
     - Credential
   * - ``"cc0"``
     - THINGSplus: one image per concept, 1,854 in all, drawn from
       Flickr, Pexels, Pikrepo, Pixabay and Wikimedia Commons.
     - CC0 1.0; a set built from it may be redistributed.
     - None.
   * - ``"full"``
     - THINGS: 26,107 images across the same concepts, roughly
       fourteen each.
     - Owners' copyright, released for research and educational use;
       commercial use, reproduction, distribution and modification
       are not permitted without the owners' consent.
     - The archive password, as ``DownloadConfig(password=...)``.

``"cc0"`` is the default. If you name no edition, you get the set you
may share.

.. warning::

   The ``full`` edition's archive is password-protected. The password
   is published on OSF beside a note reading "By using this password
   for unzipping the images, I confirm that I have read and agree to
   the license agreement". Using the password is how you accept the
   terms, and the package does not carry it. Read the license, take
   the password, and pass it in.

A download of the ``full`` edition without a password raises
``DatasetAccessError`` before the archive is contacted, naming the
page where you read the terms. Building a set from it warns that the
set may not be redistributed. Each image is written byte for byte,
since re-encoding is a modification.

Only the images you selected are fetched. Both archives are read over
HTTP byte ranges: first the archive's directory, which lists every
concept, then the selected entries. Fifty concepts at five images each
from the ``full`` edition transfer 250 images.

Download
--------

To draw fifty concepts of the CC0 edition under a seed, one image
each, set ``num_categories`` and ``files_per_category``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, ThingsDownloader, ThingsSubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = ThingsSubsetConfig(
             num_categories=50, files_per_category=1, random_seed=17,
         )
         result = ThingsDownloader(config=config).download()
         print(result["concepts"], result["images"])

      For the ``full`` edition, set ``edition="full"`` and pass the
      password beside the selection:

      .. code-block:: python

         config = DownloadConfig(
             data_dir="./data",
             password="...",          # from password_images.txt on OSF
         )
         config.subset_config = ThingsSubsetConfig(
             edition="full", num_categories=50, files_per_category=5,
             random_seed=17,
         )
         result = ThingsDownloader(config=config).download()

      The result holds ``dataset_dir``, ``edition``, ``concepts``
      (the number of concepts taken), ``images`` and ``num_stimuli``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download things --n-categories 50 --n-per-category 1

      The command line reads ``--categories``, ``--n-categories``,
      ``--n-per-category`` and ``--random-seed`` (default 42) for
      THINGS. It has no option for the edition or the password, so it
      downloads the ``cc0`` edition.

Selection parameters
--------------------

You choose concepts and images with the fields of
``ThingsSubsetConfig``. Every concept is taken when you give neither
``categories`` nor ``num_categories``, and every image of a concept
when you give no ``files_per_category``.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Meaning
   * - ``edition``
     - ``"cc0"``
     - ``"cc0"`` or ``"full"``; any other value raises ``ValueError``.
   * - ``categories``
     - ``None``
     - Concepts to take, by their object word (``aardvark``,
       ``zucchini``). A concept the archive does not hold raises
       ``ValueError``. Takes precedence over ``num_categories``.
   * - ``num_categories``
     - ``None``
     - Number of concepts to take when ``categories`` is not given.
       Drawn under ``random_seed``; without a seed, the first in
       sorted order.
   * - ``files_per_category``
     - ``None``
     - Images taken of each concept. A concept holding fewer raises
       ``ValueError``. The ``cc0`` edition holds one image of each
       concept, so it takes ``1`` or nothing; the ``full`` edition
       holds roughly fourteen.
   * - ``random_seed``
     - ``None``
     - Seeds the draw of concepts and of each concept's images.
       Without a seed, the first images the archive lists are taken.

Concepts are read off the archive itself, from the edition's image
directory. THINGS refuses ``sample_fraction``, ``exclude_items`` and
``exclude_items_from`` with ``ValueError``. See
:doc:`../../usage/selection` for the datasets that read them.

Directory name
--------------

A set is written to ``ds-things`` followed by the entities below, in
this order. ``edition-`` is always written.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``edition-``
     - Always; the edition read.
     - ``edition-cc0``
   * - ``cat-``
     - ``categories`` names concepts: the first three joined with
       ``+``, then ``+<n>more`` for the rest, each stripped of every
       character that is not a letter or a digit.
     - ``cat-aardvark+zucchini``
   * - ``cat-``
     - ``num_categories`` is given and ``categories`` is not; the
       value counts the concepts.
     - ``cat-50``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-1``

.. note::

   ``random_seed`` is not written into the name. Give sets that differ
   only in their seed a ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Images are written under ``stimuli/<concept>/``. THINGS publishes no
splits, so a set holds one events file, ``events.tsv``, with its
sidecar ``events.json``, read as the split ``all``. Rows are sorted by
concept and image.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The concept (``aardvark``).
   * - ``label``
     - Numbers the selected concepts from 0 in sorted order, so a
       concept's label depends on the selection.
   * - ``class_name``
     - The concept.
   * - ``split``
     - ``n/a``.
   * - ``image``
     - The image's filename.
   * - ``database``
     - ``THINGS``.
   * - ``stim_file``
     - Path to the image, relative to the set's root.
   * - ``source_ref``
     - The image's path inside the archive
       (``object_images_CC0/<concept>.jpg`` in the ``cc0`` edition,
       ``object_images/<concept>/<image>.jpg`` in the ``full``
       edition).

``dataset_description.json`` records the license of the edition you
downloaded, since the two editions carry different terms. To read a
set back, see :doc:`../../usage/loading`.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_vision_plot_things_concepts.py`
  compares the two editions' records, draws four concepts of the CC0
  edition, and shows the license the set records, its events rows and
  the four images.

Citation and license
--------------------

The citation follows the edition, and a download writes the matching
one into ``dataset_description.json`` and ``sourcedata/citation/``
(see :doc:`../../usage/citation`).

``cc0``: Stoinski, L. M., Perkuhn, J., & Hebart, M. N. (2024).
THINGSplus: New norms and metadata for the THINGS database of 1854
object concepts and 26,107 natural object images. *Behavior Research
Methods*, 56, 1583-1603.

``full``: Hebart, M. N., Dickter, A. H., Kidder, A., Kwok, W. Y.,
Corriveau, A., Van Wicklin, C., & Baker, C. I. (2019). THINGS: A
database of 1,854 object concepts and more than 26,000 naturalistic
object images. *PLoS ONE*, 14(10), e0223792.

The ``cc0`` images are dedicated to the public domain under CC0 1.0.

.. warning::

   The ``full`` images remain under their owners' copyright. A set
   built from them stays with the people who accepted the license. Do
   not put it into a container, a published dataset or a shared
   archive.

See also
--------

- :doc:`ecoset`: the other password-gated image set
- :doc:`imagenet1k`: object categories organized by WordNet
- :doc:`../vision`: all vision datasets
- :doc:`../overview`: every dataset, with licenses
