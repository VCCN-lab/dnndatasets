DigiFace-1M (5 images per identity)
===================================

DigiFace1M5 holds 499,995 synthetic face images of 99,999 identities,
five images each. With many identities and few images of each, it
suits identity recognition across many classes and few-shot learning.

The faces are rendered from 3D models, so no image shows a real
person. DigiFace1M5 is one of the two releases of
`DigiFace-1M <https://microsoft.github.io/DigiFace1M/>`_; the other,
:doc:`digiface1m72`, holds 10,000 identities at 72 images each.

:Source: `microsoft.github.io/DigiFace1M <https://microsoft.github.io/DigiFace1M/>`_
:License: Research Use Only
   (`terms <https://github.com/microsoft/DigiFace1M>`_)
:Size: about 10 GB, three archives of about 3.4 GB
:Samples: 499,995
:Identities: 99,999, numbered 100,000 to 199,998
:Splits: none published

Access
------

Microsoft publishes DigiFace1M5 as three zip archives of 33,333
identities each, and you need no account or token. A download fetches
each archive your selection needs in full, keeps it in the cache
directory, and extracts the images of the selected identities from
it: all five of each, unless ``files_per_category`` sets fewer. The
archive for subset 1 is about 3.4 GB, and the three together about
10 GB.

.. note::

   ``download()`` looks for a set in the dataset directory before any
   archive is fetched. Where one is there, ``force_download=False``,
   the default, raises ``FileExistsError`` naming it.
   ``force_download=True`` downloads over it.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Subset
     - Identities
     - Archive
   * - 1
     - 100,000 to 133,332
     - ``subjects_100000-133332_5_imgs.zip``
   * - 2
     - 133,333 to 166,665
     - ``subjects_133333-166665_5_imgs.zip``
   * - 3
     - 166,666 to 199,998
     - ``subjects_166666-199998_5_imgs.zip``

Where you name subsets, every named archive is fetched. A count
without named subsets fetches the archives holding the first
identities of the release: one archive for up to 33,333 identities,
two for up to 66,666, three beyond that.
``DownloadConfig(cache_dir=...)`` names the directory the archives are
kept in, ``_cache`` under ``data_dir`` when it is not given. An
archive already there is reused, and several sets built from one
archive fetch it once (see :doc:`../../usage/downloading`). To see
the archives a configuration needs before anything is fetched, call
``get_download_urls()``.

Download
--------

To take the first three identities of archive 1, with their five
images each, set ``digiface5_subsets`` and ``num_identities``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DigiFace1M5Downloader, DigiFace1M5SubsetConfig, DownloadConfig,
         )

         config = DownloadConfig(data_dir="./data", cache_dir="./cache")
         config.subset_config = DigiFace1M5SubsetConfig(
             digiface5_subsets=[1], num_identities=3,
         )
         result = DigiFace1M5Downloader(config=config).download()
         print(result["num_identities"], result["num_stimuli"])

      The result holds ``dataset_dir``, ``num_identities``,
      ``files_per_identity``, ``split`` (``n/a``) and ``num_stimuli``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download digiface1m5 --subsets 1 --n-ids 3 \
             --cache-dir ./cache

      ``--n-ids`` sets the number of identities, and ``--subsets``
      names the archives. ``--files-per-identity`` sets
      ``files_per_category``, at most 5, and ``--splits`` names one
      split. The command takes identities in order, the first ones of
      the named archives, and ``--random-seed`` raises ``ValueError``.
      For a seeded draw, use the Python API with
      ``selection_mode="random"``.

Selection parameters
--------------------

You choose identities and images with the fields
``DigiFace1M5SubsetConfig`` reads. ``start_id`` and ``end_id`` raise
``ValueError``, and so do ``exclude_items`` and
``exclude_items_from``. A count below one raises ``ValueError`` when
the configuration is built.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Meaning
   * - ``digiface5_subsets``
     - ``None``
     - The archives to draw from: a number, a numeric string, a name
       such as ``"subset_3"``, or a list of these. ``"500_2"`` names
       the first 500 identities of subset 2. A subset outside 1 to 3
       raises ``ValueError``.
   * - ``num_identities``
     - ``None``
     - The number of identities. A count above what the named
       subsets, or the release, hold raises ``ValueError`` before any
       archive is fetched. With ``"500_2"`` the count is drawn from
       those 500 identities.
   * - ``files_per_category``
     - ``None``
     - Images taken of each identity, the first the archive holds of
       it; all five when unset. A value above 5 raises ``ValueError``
       before any archive is fetched.
   * - ``random_seed``
     - ``42``
     - Seeds the draw of identities in ``random`` mode and the cut
       into splits. ``random_seed=None`` draws differently on every
       run.
   * - ``splits``
     - ``None``
     - The splits to cut the set into. One split is carried by every
       row of the set. Several are cut from each identity's images
       separately and need ``split_ratios``: without them the request
       raises ``ValueError`` before any archive is fetched.
   * - ``split_ratios``
     - ``None``
     - Each split's share of an identity's images, as
       ``{"train": 0.8, "test": 0.2}``. A split the ratios do not name
       takes an equal part of what the named ones leave. Shares
       summing past 1, or a split left without an image of an
       identity, raise ``ValueError``.

A request naming neither subsets nor a count takes all of subset 1,
33,333 identities.

You can also pass a selection to the downloader as keyword arguments.
``subset_spec`` and ``digiface5_subsets`` build the subset
configuration. Given with a ``DownloadConfig`` that already carries
one, they raise ``ValueError``.

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Argument
     - Default
     - Meaning
   * - ``DigiFace1M5Downloader(subset_spec=...)``
     - ``None``
     - An integer is a number of identities; a string or a list
       names subsets.
   * - ``DigiFace1M5Downloader(digiface5_subsets=...)``
     - ``None``
     - Names subsets; combines with an integer ``subset_spec``, and
       raises beside a ``subset_spec`` that names subsets itself.
   * - ``DigiFace1M5Downloader(selection_mode=...)``
     - ``"sequential"``
     - ``"sequential"`` or ``"random"``. See
       `Sequential and random selection`_.

Subsets and counts
^^^^^^^^^^^^^^^^^^

How a count and subsets combine:

- A count alone takes the first identities of the release, from
  identity 100,000 on.
- Subsets alone take every identity of each named subset. A part
  written ``"<size>_<subset>"`` takes the first ``size`` identities of
  that subset.
- A count with named subsets is drawn from those subsets as the mode
  below decides. A part written ``"<size>_<subset>"`` contributes
  only its ``size`` identities to the pool the count is drawn from.

A count above that pool raises ``ValueError`` before any archive is
fetched. Each of the three forms, passed to the downloader:

.. code-block:: python

   from dnndatasets.api import DigiFace1M5Downloader

   # Identities 100,000 to 104,999, from archive 1
   DigiFace1M5Downloader(subset_spec=5000)

   # The first 1,000 identities of subset 1 and 2,000 of subset 3
   DigiFace1M5Downloader(digiface5_subsets=["1000_1", "2000_3"])

   # 100 identities of the first 500 of subset 2
   DigiFace1M5Downloader(subset_spec=100, digiface5_subsets=["500_2"])

Sequential and random selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The downloader's ``selection_mode`` applies to a count drawn from
named subsets. ``"sequential"``, the default, takes the first
identities of the named subsets in turn. ``"random"`` draws them
across the named subsets under the subset configuration's
``random_seed``, and the same seed repeats the draw. A count without
named subsets takes the first identities in either mode. Every named
archive is fetched in both modes.

To draw 5,000 identities across all three archives, pass
``selection_mode="random"`` to the downloader:

.. code-block:: python

   from dnndatasets.api import (
       DigiFace1M5Downloader, DigiFace1M5SubsetConfig, DownloadConfig,
   )

   config = DownloadConfig(
       subset_config=DigiFace1M5SubsetConfig(
           num_identities=5000, digiface5_subsets=[1, 2, 3],
           random_seed=42,
       )
   )
   # 5,000 identities drawn across all three archives
   DigiFace1M5Downloader(config=config, selection_mode="random")

Draws under different seeds can share identities. For
identity-disjoint pools, draw from different archives, for instance
``digiface5_subsets=[1]`` and ``digiface5_subsets=[2]``.

Class indices
^^^^^^^^^^^^^

.. warning::

   The events carry no ``label`` column, nor any other class column
   the loader reads. ``DNNDatasetLoader``'s ``get_labels``,
   ``get_label_mapping``, ``get_pytorch_dataset`` and
   ``get_tensorflow_dataset`` raise ``ValueError`` on a DigiFace1M5
   set.

To build class indices yourself, number the identities in
``identifier``:

.. code-block:: python

   from dnndatasets.api import load_events

   events = load_events("<your DigiFace1M5 set>")
   identities = sorted(events["identifier"].unique())
   index_of = {identity: i for i, identity in enumerate(identities)}
   labels = events["identifier"].map(index_of)

:doc:`../../usage/loading` describes the loaders.

Directory name
--------------

A set is written to ``ds-digiface1m5`` followed by the entities below,
in this order.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``subset-``
     - ``digiface5_subsets`` names fewer than all three subsets.
       Whole subsets run their numbers together; where any part is
       named, each is written apart, a part as
       ``<size>of<subset>``, joined with ``+``.
     - ``subset-1``, ``subset-13``, ``subset-500of2+3``
   * - ``split-``
     - ``splits`` is given, one split included; the names joined with
       ``+`` in the order requested.
     - ``split-train``, ``split-train+test``
   * - ``ids-``
     - ``num_identities`` is given.
     - ``ids-3``
   * - ``fpc-``
     - ``files_per_category`` is given and below 5.
     - ``fpc-2``

.. note::

   ``split_ratios``, the seed and ``selection_mode`` are not written
   into the name. Give sets that differ only in them a ``data_dir``
   each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Images are written under ``stimuli/<identity>/``, as the archive holds
them. A set holds one events file, ``events.tsv``, read as the split
``all``, or one ``events_<split>.tsv`` for each split you named. Each
has a ``.json`` sidecar describing its columns, and rows are sorted by
identity.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The identity number, which names its folder (``100000``).
   * - ``split``
     - The split the image was cut into; ``n/a`` where none was named.
   * - ``identifier``
     - The identity number.
   * - ``image``
     - The image's filename within the identity folder.
   * - ``database``
     - ``DigiFace1M``.
   * - ``stim_file``
     - Path to the image, relative to the set's root.
   * - ``source_ref``
     - The image's path inside the archive (``100000/0.png``).

There is no ``label`` column; see `Class indices`_ for building one.
:doc:`../../usage/troubleshooting` covers interrupted downloads and
disk space.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_vision_plot_digiface5_identities.py`
  downloads archive 1 into a shared cache, builds a set of a few of
  its identities, and reads back the identity folders and the events
  rows, which carry no ``label`` column.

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

- :doc:`digiface1m72`: the release with 10,000 identities at 72
  images each
- :doc:`../vision`: all vision datasets
- :doc:`../overview`: every dataset, with licenses
