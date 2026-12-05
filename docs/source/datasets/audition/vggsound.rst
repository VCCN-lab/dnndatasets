VGGSound
========

VGGSound is an index of 199,467 ten-second YouTube segments, labeled
with 310 audio event classes covering musical instruments, animal
vocalizations, human actions and environmental sounds. You can use its
labels for audio event classification; the audio itself stays on
YouTube.

Each segment carries a single label, and the audio-visual
correspondence was verified: the sound is produced by something
visible in the source video. The 199,467 segments span 161,810
distinct videos, so some videos contribute more than one segment. An
identifier on its own does not name a row; a row is named by its
identifier together with its start second.

:Source: `VGG, Oxford <https://www.robots.ox.ac.uk/~vgg/data/vggsound/>`_
:Index: `hche11/VGGSound <https://github.com/hche11/VGGSound>`_
:License: `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_
   for the annotations; clip copyright held by the original owners of
   the videos
:Size: ~0.008 GB
:Samples: 199,467
:Classes: 310
:Splits: ``train`` and ``test``

Access
------

.. warning::

   VGGSound ships no audio. A set lists YouTube segments and has no
   ``stimuli/`` directory. Obtaining the clips from YouTube, subject
   to YouTube's terms, is your own step.

The authors publish ``vggsound.csv`` and no audio. Each row names a
YouTube identifier, the start second of the segment, its class, and
the split it belongs to. Their terms state that the dataset is
available under CC BY 4.0 and that "the copyright remains with the
original owners of the video". The source site publishes no download
links.

A download fetches the index, about 8 MB, from the authors'
repository. It copies the index to ``sourcedata/vggsound/`` beside its
license and a record of where and when it was retrieved, and lists the
selected segments in events files. The scratch directory the index is
fetched into is removed, so a finished set holds no ``_fetched/``.

Download
--------

To list five segments for each of ten classes drawn under a seed, from
the ``test`` split, set ``splits``, ``num_categories`` and
``files_per_category``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, VggsoundDownloader, VggsoundSubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = VggsoundSubsetConfig(
             splits=["test"],
             num_categories=10,
             files_per_category=5,
             random_seed=42,
         )
         result = VggsoundDownloader(config=config).download()
         print(result["num_segments"], result["splits"])

      The result holds ``dataset_dir``, ``num_samples`` and
      ``num_segments`` (both the segments listed), ``splits``,
      ``num_stimuli`` and ``citation_files``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download vggsound --splits test --n-categories 10 \
             --n-per-category 5 --random-seed 42

      The command line reads ``--splits``, ``--n-categories``,
      ``--n-per-category`` and ``--random-seed``, which defaults to
      42. It has no option naming classes, so you choose classes in
      Python.

Selection parameters
--------------------

You choose splits, classes and segments with the fields of
``VggsoundSubsetConfig``. Both splits, every class and every segment
are listed when you give none.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Meaning
   * - ``splits``
     - ``["train", "test"]``
     - The published splits to list. An empty list or another name
       raises ``ValueError``.
   * - ``categories``
     - ``None``
     - Classes to keep, by name (``baby laughter``). A name VGGSound
       does not publish, or an empty list, raises ``ValueError``.
       Takes precedence over ``num_categories``.
   * - ``num_categories``
     - ``None``
     - Number of the 310 classes to keep. Without ``random_seed`` they
       are the first in sorted order; with one, a seeded draw from the
       class list shipped with the package.
   * - ``files_per_category``
     - ``None``
     - Segments listed for each class in each split, the first in
       published order. A class holding fewer raises ``ValueError``.
   * - ``sample_fraction``
     - ``None``
     - Share of each class's segments, rounded to at least one.
       Setting it together with ``files_per_category`` raises
       ``ValueError``.
   * - ``random_seed``
     - ``None``
     - Seeds the draw of classes under ``num_categories``.
   * - ``exclude_items``
     - ``None``
     - Segments to leave out, as ``<video_id>@<start>-<end>``.
   * - ``exclude_items_from``
     - ``None``
     - One or more earlier sets whose segments are left out, read from
       their events files.

Counts and shares
^^^^^^^^^^^^^^^^^

Each split is selected separately. The split filter, the class filter
and the exclusions apply first, and ``files_per_category`` and
``sample_fraction`` then work on what remains. A share is a share of a
class's segments in that split, and a class short by an excluded
segment fills from the segments that remain. The seed chooses classes,
not segments. See :doc:`../../usage/selection` for exclusion across
datasets, and :doc:`../../usage/configuration` for the shared
``sample_fraction`` field.

To list a tenth of every class in the ``test`` split, set
``sample_fraction``:

.. code-block:: python

   # A tenth of every class in the test split
   config.subset_config = VggsoundSubsetConfig(
       splits=["test"], sample_fraction=0.1,
   )

Directory name
--------------

A set is written to ``ds-vggsound`` followed by the entities below, in
this order. A listing of both splits in full, requested as
``["train", "test"]``, is written ``ds-vggsound`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``split-``
     - ``splits`` is not ``["train", "test"]``; the names joined
       with ``+`` in the order requested.
     - ``split-test``, ``split-test+train``
   * - ``cat-``
     - ``num_categories`` is given.
     - ``cat-10``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-5``

.. note::

   ``categories``, ``sample_fraction`` and ``random_seed`` are not
   written into the name. Give sets that differ only in them a
   ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset. A
finished set looks like this:

.. code-block:: text

   ds-vggsound_split-test_cat-10_fpc-5/
   ├── README
   ├── checksums.tsv
   ├── dataset_description.json
   ├── events_test.json
   ├── events_test.tsv
   └── sourcedata/
       ├── citation/
       └── vggsound/
           ├── LICENSE
           ├── README.txt
           └── vggsound.csv

Events columns
--------------

A set holds one events file for each split that lists any segment,
``events_train.tsv`` and ``events_test.tsv``, each with its JSON
sidecar. Rows are sorted by class, then by identifier and start
second.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``split``
     - The published split, ``train`` or ``test``.
   * - ``category``
     - The class name (``baby laughter``).
   * - ``end_seconds``
     - End of the segment, ten seconds after its start.
   * - ``source_ref``
     - The segment as ``<video_id>@<start>-<end>``.
   * - ``start_seconds``
     - Start of the segment within the video.
   * - ``target``
     - The class's index, 0 to 309, in the class list shipped with the
       package, so it does not depend on the selection.
   * - ``video_id``
     - The YouTube identifier. No audio is written.

A class name may contain a comma of its own, as in ``female speech,
woman speaking``. Multi-valued columns elsewhere in the package
therefore separate values with ``;``.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_audition_plot_vggsound_subset.py`
  lists five classes of the ``test`` split, draws the set's layout
  without ``stimuli/``, and shows that the index holds more rows than
  videos.

Citation and license
--------------------

Chen, H., Xie, W., Vedaldi, A., & Zisserman, A. (2020). VGG-Sound: A
large-scale audio-visual dataset. *ICASSP 2020*, 721-725.
https://doi.org/10.1109/ICASSP40776.2020.9053174

CC BY 4.0 covers the index: the identifiers, timestamps, class labels
and splits. It does not cover the audio, which belongs to the people
who uploaded the videos. The license travels with the set in
``sourcedata/vggsound/LICENSE``. Each download writes the citation in
plain text, LaTeX and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`audioset`: the other YouTube-derived index
- :doc:`fsd50k`: sound events over the AudioSet ontology, with audio
- :doc:`../audition`: all audio datasets
- :doc:`../overview`: every dataset, with licenses
