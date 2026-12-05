AudioSet
========

AudioSet is an index of ten-second YouTube segments labeled with 527
sound classes drawn from the AudioSet ontology. You can use its labels
and published embeddings for multi-label sound event recognition; the
audio itself stays on YouTube.

A segment carries one or more labels: across the ``eval`` split,
20,371 segments carry 51,804 labelings, and a single segment carries
up to eleven.

:Source: `Google Research <https://research.google.com/audioset/>`_
:Ontology: `audioset/ontology <https://github.com/audioset/ontology>`_
:License: `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_
   for the segments, vocabulary and embeddings;
   `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_
   for the ontology; clip copyright held by the uploaders
:Size: ~2.5 GB with embeddings, ~0.1 GB without
:Samples: 20,371 (eval), 22,160 (balanced train), 2,041,789
   (unbalanced train)
:Classes: 527
:Splits: ``eval``, ``balanced_train`` and ``unbalanced_train``

Access
------

.. warning::

   AudioSet ships no audio. A set lists YouTube segments and has no
   ``stimuli/`` directory. Obtaining the clips from YouTube, subject
   to YouTube's terms, is your own step.

Google publish AudioSet in two forms, and neither is audio:

- The index. It holds a segment CSV per split, each row naming a
  YouTube identifier, the start and end second of the segment, and
  the identifiers of every class present in it. It also holds the
  527-class vocabulary, ``class_labels_indices.csv``, mapping those
  identifiers to display names, and the ontology, ``ontology.json``,
  which gives the 632 nodes their names, descriptions and parent-child
  relations.
- 128-dimensional VGGish embeddings, one per second of each segment,
  quantized to a byte per dimension and stored as
  ``tensorflow.SequenceExample`` records.

A download fetches the segment CSV of each requested split, the
vocabulary and the ontology: a few MB for ``eval`` and about 101 MB
for ``unbalanced_train``. It copies them to ``sourcedata/audioset/``
beside their licenses and a record of where and when they were
retrieved, and lists the selected segments in events files. The
scratch directory the files are fetched into is removed, so a finished
set holds no ``_fetched/``.

Each segment CSV states its own coverage in a comment line, as
``num_ytids``, which ``published_segment_count`` reads. Where that
figure disagrees with the dataset page, the file is taken as the
authority. The sample counts above are the files' own.

Download
--------

To list at most five segments for each of the 527 classes, from the
``eval`` split, set ``splits`` and ``files_per_category``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             AudioSetDownloader, AudioSetSubsetConfig, DownloadConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = AudioSetSubsetConfig(
             splits=["eval"], files_per_category=5,
         )
         result = AudioSetDownloader(config=config).download()
         print(result["num_segments"], result["splits"])

      The result holds ``dataset_dir``, ``num_samples`` and
      ``num_segments`` (both the segments listed), ``splits``,
      ``num_stimuli`` and ``citation_files``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download audioset --splits eval --n-per-category 5
         dnndatasets download audioset --splits eval --include-features

      The command line reads ``--splits``, ``--n-per-category``,
      ``--include-features`` and ``--random-seed``. It has no option
      naming classes, so you choose classes in Python.

Selection parameters
--------------------

You choose splits, classes and segments with the fields of
``AudioSetSubsetConfig``. The ``eval`` split is listed in full when you
give nothing else.

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - Parameter
     - Default
     - Meaning
   * - ``splits``
     - ``["eval"]``
     - The published splits to fetch and list. An empty list or
       another name raises ``ValueError``. ``unbalanced_train`` is a
       101 MB CSV of roughly two million rows.
   * - ``categories``
     - ``None``
     - Class identifiers as the vocabulary spells them
       (``/m/09x0r`` for Speech). A segment is kept when it carries at
       least one of them, and keeps its whole label set.
   * - ``files_per_category``
     - ``None``
     - The most segments listed for each requested class; see
       `Class quotas`_.
   * - ``sample_fraction``
     - ``None``
     - Share of each requested class's segments, rounded to at least
       one. It is a whole percent, such as 0.01 or 0.29; a finer
       fraction, such as 0.005, raises ``ValueError`` before anything
       is fetched. Setting it together with ``files_per_category``
       raises ``ValueError``.
   * - ``include_features``
     - ``False``
     - ``True`` fetches the 2.4 GB archive of published embeddings.
   * - ``region``
     - ``"us"``
     - Which of Google's regions, ``us``, ``eu`` or ``asia``, the CSVs
       and embeddings are read from. Another name raises
       ``ValueError``.
   * - ``exclude_items``
     - ``None``
     - Segments to leave out, as ``<video_id>@<start>-<end>``.
   * - ``exclude_items_from``
     - ``None``
     - One or more earlier sets whose segments are left out, read from
       their events files.

``random_seed`` is accepted and recorded, and the selection does not
read it: segments are taken in published order.

Class quotas
^^^^^^^^^^^^

Each split is selected separately. The requested classes are the
classes ``categories`` names, or every class when it names none.
``files_per_category`` is the most segments listed per requested
class:

- A segment counts towards the quota of each requested class it is
  labeled with.
- A segment is skipped once any of those classes has reached its
  number, so a class can end with fewer segments than the number.
- A segment refused because one of its classes is full does not
  consume any other class's quota.
- The other classes on a kept segment are neither counted nor capped.

A requested class holding fewer segments than the number raises
``ValueError``. The segments are taken in published order.

To list at most five ``eval`` segments labeled Speech, name its
identifier in ``categories``:

.. code-block:: python

   # At most 5 eval segments labeled Speech
   config.subset_config = AudioSetSubsetConfig(
       splits=["eval"], categories=["/m/09x0r"], files_per_category=5,
   )

``sample_fraction`` takes a share of each requested class. The
population is the segments carrying that label once the class filter
and the exclusions have been applied. A class is never rounded away to
nothing. To take one percent of every class:

.. code-block:: python

   config.subset_config = AudioSetSubsetConfig(
       splits=["eval"], sample_fraction=0.01,
   )

Excluded segments are dropped before the quotas are worked out. A
class short by an excluded segment fills from the segments that
remain. See :doc:`../../usage/selection` for exclusion across
datasets.

Embeddings
^^^^^^^^^^

``include_features`` fetches the published embedding archive,
``features.tar.gz``, 2.4 GB, into ``sourcedata/audioset/features/``,
where it is kept as published. Fetching it needs no TensorFlow.

.. note::

   Reading the records the archive holds needs TensorFlow, an optional
   dependency. Install it with the ``tensorflow`` extra:

.. code-block:: bash

   uv sync --extra tensorflow

To iterate over one record file from the unpacked archive, call
``read_embeddings``:

.. code-block:: python

   from dnndatasets.audition.audioset import read_embeddings

   for video_id, embeddings, labels in read_embeddings(record_path):
       # embeddings is (frames, 128) uint8, one frame per second;
       # labels are class indices
       ...

Without TensorFlow installed, ``read_embeddings`` raises
``ImportError`` naming the extra.

Directory name
--------------

A set is written to ``ds-audioset`` followed by the entities below, in
this order. A listing of the whole ``eval`` split is written
``ds-audioset`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``split-``
     - ``splits`` is not ``eval`` alone; the names joined with ``+``
       in the order requested, each with its non-alphanumeric
       characters removed.
     - ``split-balancedtrain+eval``
   * - ``cat-``
     - ``categories`` is given; the first three identifiers joined
       with ``+`` in the order given, each with its non-alphanumeric
       characters removed, and any past them counted as ``+Nmore``.
     - ``cat-m09x0r``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-5``
   * - ``frac-``
     - ``sample_fraction`` is given, in whole percent; a fraction
       finer than a whole percent raises ``ValueError``.
     - ``frac-1pct``
   * - ``feat``
     - ``include_features`` is set.
     - ``feat``

The region is not named: Google serves the same corpus from each of
its three regions.

.. note::

   Two sets that differ only in their exclusions are written to the
   same directory name. Give each a ``data_dir`` of its own.

:doc:`../../usage/layout` lists the entities of every dataset. A
finished set looks like this:

.. code-block:: text

   ds-audioset/
   ├── README
   ├── checksums.tsv
   ├── dataset_description.json
   ├── events_eval.json
   ├── events_eval.tsv
   └── sourcedata/
       ├── citation/
       └── audioset/
           ├── LICENSE
           ├── README.txt
           ├── class_labels_indices.csv
           ├── eval_segments.csv
           ├── ontology.json
           └── features/            # with include_features
               └── features.tar.gz

Events columns
--------------

A set holds one events file for each split that lists any segment,
such as ``events_eval.tsv``, each with its JSON sidecar. Rows are in
published order.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``split``
     - The published split.
   * - ``category``
     - Display names of every class on the segment, separated by
       ``;``.
   * - ``end_seconds``
     - End of the segment within the video.
   * - ``label_ids``
     - Ontology identifiers of the same classes, in the same order,
       separated by ``;``.
   * - ``source_ref``
     - The segment as ``<video_id>@<start>-<end>``.
   * - ``start_seconds``
     - Start of the segment within the video.
   * - ``video_id``
     - The YouTube identifier. No audio is written.

Both multi-valued columns separate values with ``;``. A display name
may contain a comma of its own: class 1 is ``Male speech, man
speaking``.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_audition_plot_audioset_index.py`
  lists three segments each of Speech, Music and Dog from the
  ``eval`` index, shows the set holds no audio, and reads the
  multi-label rows against the vocabulary to show the quota rule.

Citation and license
--------------------

Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence,
W., Moore, R. C., Plakal, M., & Ritter, M. (2017). Audio Set: An
ontology and human-labeled dataset for audio events. *ICASSP 2017*,
776-780. https://doi.org/10.1109/ICASSP.2017.7952261

Two licenses apply, and they are not interchangeable. The segments,
the vocabulary and the embeddings are CC BY 4.0, while the ontology is
CC BY-SA 4.0. Neither covers the audio, which belongs to the people
who uploaded it. The licenses travel with the set in
``sourcedata/audioset/LICENSE``. Each download writes the citation in
plain text, LaTeX and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`vggsound`: the other YouTube-derived index
- :doc:`fsd50k`: sound events over the same ontology, with audio
- :doc:`../audition`: all audio datasets
- :doc:`../overview`: every dataset, with licenses
