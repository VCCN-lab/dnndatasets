DigiFace-1M (72 images per identity)
====================================

DigiFace1M72 holds 720,000 synthetic face images of 10,000 identities,
72 images each. With many images per identity, it suits face
verification and the learning of identity features.

The faces are rendered from 3D models, so no image shows a real
person. The 72 images of an identity vary in pose, expression,
lighting and accessories. DigiFace1M72 is one of the two releases of
`DigiFace-1M <https://microsoft.github.io/DigiFace1M/>`_; the other,
:doc:`digiface1m5`, holds ten times as many identities at five images
each.

:Source: `microsoft.github.io/DigiFace1M <https://microsoft.github.io/DigiFace1M/>`_
:License: Research Use Only
   (`terms <https://github.com/microsoft/DigiFace1M>`_)
:Size: about 15 GB, five archives of about 2.9 GB
:Samples: 720,000
:Identities: 10,000, numbered 0 to 9,999
:Splits: none published; a set can be cut into splits by ratio

Access
------

Microsoft publishes DigiFace1M72 as five zip archives of 2,000
identities each, and you need no account or token. A download fetches
each archive your selection needs in full, keeps it in the cache
directory, and extracts the selected identities and images from it.
The archive for subset 1 is about 2.9 GB, and the five together about
15 GB.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Subset
     - Identities
     - Archive
   * - 1
     - 0 to 1,999
     - ``subjects_0-1999_72_imgs.zip``
   * - 2
     - 2,000 to 3,999
     - ``subjects_2000-3999_72_imgs.zip``
   * - 3
     - 4,000 to 5,999
     - ``subjects_4000-5999_72_imgs.zip``
   * - 4
     - 6,000 to 7,999
     - ``subjects_6000-7999_72_imgs.zip``
   * - 5
     - 8,000 to 9,999
     - ``subjects_8000-9999_72_imgs.zip``

Only the archives holding the identities you selected are fetched, so
a draw across two subsets fetches both archives.
``DownloadConfig(cache_dir=...)`` names the directory the archives are
kept in, ``_cache`` under ``data_dir`` when it is not given. An
archive already there is reused, and several sets built from one
archive fetch it once (see :doc:`../../usage/downloading`). To see
the archives a configuration needs before anything is fetched, call
``get_download_urls()``.

Download
--------

To take three identities of archive 1, five images each, set
``digiface72_subsets``, ``num_identities`` and ``files_per_category``.
The archive is fetched once into the cache, and the seed decides
which identities are drawn.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DigiFace1M72Downloader, DigiFace1M72SubsetConfig, DownloadConfig,
         )

         config = DownloadConfig(data_dir="./data", cache_dir="./cache")
         config.subset_config = DigiFace1M72SubsetConfig(
             digiface72_subsets=[1],
             num_identities=3,
             files_per_category=5,
             random_seed=42,
         )
         result = DigiFace1M72Downloader(config=config).download()
         print(result["num_identities"], result["files_per_identity"])

      The result holds ``dataset_dir``, ``num_identities``,
      ``files_per_identity``, ``split`` (``n/a``) and
      ``num_stimuli``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download digiface1m72 --subsets 1 --n-ids 3 \
             --files-per-identity 5 --random-seed 42 --cache-dir ./cache

      The command builds its configuration with
      ``get_digiface1m72_config``. A flag you leave out takes that
      helper's default: no subsets named, 2,000 identities from one
      archive chosen at random, and all 72 images. ``--subsets`` keeps
      the draw to the named archives, and ``--random-seed`` defaults
      to 42. The command has no flag for ``split_ratios``, so
      ``--splits`` names one split at most. Several raise
      ``ValueError`` before any archive is chosen or fetched.

Selection parameters
--------------------

You choose identities and images with the fields of
``DigiFace1M72SubsetConfig``. Other fields of the generic
``SubsetConfig``, such as ``categories``, are not read. ``start_id``
and ``end_id`` raise ``ValueError``, and so do ``exclude_items`` and
``exclude_items_from``.

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - Parameter
     - Default
     - Meaning
   * - ``digiface72_subsets``
     - ``None``
     - The archives to draw from, as a list or, for one archive, an
       integer: ``3`` and ``[3]`` name the same subset. Without a
       count every identity of each named archive is taken. A subset
       outside 1 to 5 raises ``ValueError``.
   * - ``num_identities``
     - ``None``
     - The number of identities. A count above what the named
       subsets, or the release, hold raises ``ValueError``.
   * - ``files_per_category``
     - ``72``
     - Images taken from each identity, in the order the archive
       lists them. A value above 72 raises ``ValueError`` before any
       archive is fetched.
   * - ``selection_mode``
     - ``"random"``
     - ``"random"`` or ``"sequential"``; ``None`` reads as
       ``"random"``. See `Sequential and random selection`_.
   * - ``random_seed``
     - ``42``
     - Seeds the draw of archive, identities and splits.
       ``random_seed=None`` draws differently on every run.
   * - ``splits``
     - ``None``
     - Splits to cut each identity's images into. More than one
       needs ``split_ratios``; without it the request raises
       ``ValueError`` before any archive is chosen or fetched.
   * - ``split_ratios``
     - ``None``
     - Each split's share of an identity's images, such as
       ``{"train": 0.8, "test": 0.2}``.

A request naming neither subsets nor a count takes all of subset 1:
identities 0 to 1,999 with 72 images each.

You can also pass a selection to the downloader as keyword arguments,
which build the subset configuration. Given with a ``DownloadConfig``
that already carries a subset configuration, ``subset_spec`` and
``digiface72_subsets`` raise ``ValueError``.

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Argument
     - Default
     - Meaning
   * - ``DigiFace1M72Downloader(subset_spec=...)``
     - ``None``
     - An integer is a number of identities, and a list names
       subsets.
   * - ``DigiFace1M72Downloader(digiface72_subsets=...)``
     - ``None``
     - Names subsets; combines with an integer ``subset_spec``.
   * - ``DigiFace1M72Downloader(selection_mode=...)``
     - ``None``
     - The mode of a selection given by the two arguments above,
       ``"sequential"`` when not given. Beside a subset configuration
       it must name that configuration's mode, or it raises
       ``ValueError``.

``get_digiface1m72_config`` builds a ``DownloadConfig`` carrying a
subset configuration. It adds one option, leaving out the identities
of an earlier set:

.. list-table::
   :header-rows: 1
   :widths: 30 22 48

   * - Parameter
     - Default
     - Meaning
   * - ``subsets``
     - ``None``
     - Sets ``digiface72_subsets``. When not given, a count of 2,000
       or fewer is taken from one archive, chosen by
       ``selection_mode`` and ``random_seed``, and a larger count from
       the fewest archives that hold it.
   * - ``n_ids``
     - ``2000``
     - Sets ``num_identities``.
   * - ``files_per_identity``
     - ``72``
     - Sets ``files_per_category``.
   * - ``splits``, ``split_ratios``
     - ``None``
     - As in the subset configuration.
   * - ``selection_mode``
     - ``"random"``
     - As in the subset configuration.
   * - ``exclude_existing_dataset``
     - ``None``
     - An earlier DigiFace1M72 set whose identities are left out. See
       `Held-out identities`_.
   * - ``random_seed``
     - ``42``
     - As in the subset configuration.

With its defaults, the helper takes 2,000 identities from one archive,
drawn under the seed, and fetches only that archive, about 2.9 GB.
``subsets=[k]`` draws from archive ``k`` and fetches only that one.

Sequential and random selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``selection_mode`` decides how a count is drawn, under
``random_seed``:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Request
     - ``"sequential"``
     - ``"random"``
   * - Count of up to 2,000, no subset named
     - The first identities of subset 1
     - The first identities of one archive drawn under the seed
   * - Count above 2,000, no subset named
     - The first identities of the release
     - The first identities of the release
   * - Count with named subsets
     - The first identities of the named subsets, in turn
     - Identities drawn across the named subsets under the seed

The same seed repeats a draw. Draws under different seeds can share
identities. For identity-disjoint pools, draw from different archives
or use ``exclude_existing_dataset``.

The first configuration below draws across two archives, and the
second takes identities in order:

.. code-block:: python

   # 1,000 identities drawn across subsets 1 and 2 under the seed;
   # both archives are fetched
   config.subset_config = DigiFace1M72SubsetConfig(
       digiface72_subsets=[1, 2], num_identities=1000, random_seed=42,
   )

   # Identities 0 to 999, from archive 1
   config.subset_config = DigiFace1M72SubsetConfig(
       num_identities=1000, selection_mode="sequential",
   )

Splits and split ratios
^^^^^^^^^^^^^^^^^^^^^^^

DigiFace1M72 publishes no splits. ``splits`` with ``split_ratios``
cut each identity's images between the named splits under
``random_seed``, so every identity appears in every split. A split
the ratios do not name takes an equal part of what the named ones
leave. A split that would receive no image of an identity raises
``ValueError``. See :ref:`ratio-partitioning` for how the cut works
across datasets.

To cut each identity's images into training and test images, name
both splits and give their ratios:

.. code-block:: python

   from dnndatasets.api import get_digiface1m72_config

   config = get_digiface1m72_config(
       subsets=[1], n_ids=1000,
       splits=["train", "test"],
       split_ratios={"train": 0.8, "test": 0.2},
   )

Held-out identities
^^^^^^^^^^^^^^^^^^^

``exclude_existing_dataset`` reads the identities an earlier
DigiFace1M72 set holds, from its ``stimuli/`` directory, and leaves
them out of the new selection. Where you asked for a count, the
identities removed are replaced from the same pool, so the new set
still holds the number requested. Too few remaining raises
``ValueError``.

To build a test set that shares no identity with a training set, pass
the training set's ``dataset_dir`` as ``exclude_existing_dataset``:

.. code-block:: python

   from dnndatasets.api import DigiFace1M72Downloader, get_digiface1m72_config

   train_config = get_digiface1m72_config(subsets=[1], n_ids=1000)
   train_config.data_dir = "./train"
   train = DigiFace1M72Downloader(config=train_config).download()

   test_config = get_digiface1m72_config(
       subsets=[1], n_ids=500,
       exclude_existing_dataset=train["dataset_dir"],
   )
   test_config.data_dir = "./test"
   DigiFace1M72Downloader(config=test_config).download()

Both sets draw from archive 1, so the archive is fetched once when
both name the same ``cache_dir``.

Directory name
--------------

A set is written to ``ds-digiface1m72`` followed by the entities
below, in this order.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``subset-``
     - The set's identities come from fewer than all five archives;
       the value runs the numbers of the archives fetched together.
     - ``subset-1``, ``subset-135``
   * - ``split-``
     - ``splits`` is given, one split included; the names joined with
       ``+`` in the order requested.
     - ``split-train``, ``split-train+test``
   * - ``ids-``
     - ``num_identities`` is given.
     - ``ids-3``
   * - ``fpc-``
     - ``files_per_category`` is below 72.
     - ``fpc-5``

.. note::

   The split ratios, the seed and ``selection_mode`` are not written
   into the name. Give sets that differ only in them a ``data_dir``
   each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Images are written under ``stimuli/id_<number>/``, one folder per
identity, whatever split they fall in. A set built without ``splits``
holds one events file, ``events.tsv``, read as the split ``all``. A
set built with ``splits`` holds one ``events_<split>.tsv`` per split.
Each has a ``.json`` sidecar describing its columns, and rows are
sorted by identity.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The identity's folder under ``stimuli/`` (``id_000051``).
   * - ``label``
     - The identity number (``51``).
   * - ``split``
     - The split the image was cut into; ``n/a`` in a set without
       splits.
   * - ``identifier``
     - The identity number, as in ``label``.
   * - ``image``
     - The image's filename within the identity folder.
   * - ``database``
     - ``DigiFace1M72``.
   * - ``stim_file``
     - Path to the image, relative to the set's root.
   * - ``source_ref``
     - The image's path inside the archive.

To read a set back with the PyTorch and TensorFlow loaders, see
:doc:`../../usage/loading`. :doc:`../../usage/troubleshooting` covers
interrupted downloads and disk space.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_vision_plot_digiface_basic.py`
  downloads three identities of archive 1 at five images each and
  reads back the layout and the events file.
- :ref:`sphx_glr_auto_examples_vision_plot_digiface_fewshot.py` builds
  1-, 3- and 5-shot support sets from one identity pool and shows that
  each smaller set is contained in the larger ones.
- :ref:`sphx_glr_auto_examples_vision_plot_digiface_imbalanced.py`
  assembles a balanced and a skewed identity pool and measures the
  skew from the events files.
- :ref:`sphx_glr_auto_examples_vision_plot_digiface_verification.py`
  builds training and test sets with disjoint identities through
  ``exclude_existing_dataset``.

All four share one archive cache, so archive 1 is fetched once.

Citation and license
--------------------

Bae, G., de La Gorce, M., Baltrušaitis, T., Hewitt, C., Chen, D.,
Valentin, J., Cipolla, R., & Shen, J. (2023). DigiFace-1M: 1 million
digital face images for face recognition. *WACV 2023*, 3526-3535.

.. code-block:: bibtex

   @inproceedings{bae2023digiface,
     title={DigiFace-1M: 1 Million Digital Face Images for Face Recognition},
     author={Bae, Gwangbin and de La Gorce, Martin and Baltru{\v{s}}aitis, Tadas and Hewitt, Charlie and Chen, Dong and Valentin, Julien and Cipolla, Roberto and Shen, Jingjing},
     booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
     pages={3526--3535},
     year={2023}
   }

The images are released for research use only, under the terms in the
DigiFace-1M repository. Each download writes the citation in plain
text, LaTeX and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`digiface1m5`: the release with 99,999 identities at five
  images each
- :doc:`../vision`: all vision datasets
- :doc:`../overview`: every dataset, with licenses
