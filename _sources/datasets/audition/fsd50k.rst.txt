FSD50K
======

FSD50K holds 51,197 Freesound clips, 108.3 hours in total, labeled
with 200 classes drawn from the AudioSet ontology. You can use it for
multi-label sound event recognition, with the audio included.

Each clip carries one or more labels, propagated upward through the
ontology. A selection by class therefore keeps clips that carry other
classes as well.

:Source: `Zenodo record <https://zenodo.org/records/4060432>`_
:License: CC-BY overall, with individual clips CC0, CC-BY, CC-BY-NC or
   CC Sampling+ (`terms <https://zenodo.org/records/4060432>`_)
:Size: ~24 GB
:Samples: 51,197
:Classes: 200
:Splits: ``dev`` and ``eval``

Access
------

Audio and ground truth come from the Zenodo record. A download fetches
the ground-truth archive, about 335 KB, and the whole audio archive of
each requested split into the cache directory: ``<cache_dir>/fsd50k``,
or ``./dnndatasets/cache/fsd50k`` in the working directory when no
``cache_dir`` is set (see :doc:`../../usage/downloading`). The unpacked
audio stays in the cache, and later sets built with the same cache
directory read it from there.

Every file is checked against the MD5 sum published on the record, and
a file that does not match is discarded. To turn the check off, set
``DownloadConfig(verify_integrity=False)``.

.. note::

   You need the ``zip`` command-line tool on ``PATH`` for either split.
   Both splits' audio is distributed as a split archive: ``dev`` as
   ``.z01`` through ``.z05`` plus ``.zip``, and ``eval`` as ``.z01``
   plus ``.zip``. Python's ``zipfile`` cannot read that layout, so the
   parts are merged with ``zip -s 0`` first. A missing ``zip`` raises
   with installation instructions.

If you cannot reach the record, point the download at local copies.
``download(ground_truth_dir=...)`` reads an unpacked copy of the
ground truth, and ``download(audio_archives={"eval": "<merged zip>"})``
reads a merged audio archive per split.

Download
--------

To take five clips for each of ten classes drawn under a seed, from
the ``eval`` split, set ``splits``, ``num_categories`` and
``files_per_category``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, Fsd50kDownloader, Fsd50kSubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = Fsd50kSubsetConfig(
             splits=["eval"],
             num_categories=10,
             files_per_category=5,
             random_seed=42,
         )
         result = Fsd50kDownloader(config=config).download()
         print(result["num_samples"], result["samples_per_split"])

      The result holds ``dataset_dir``, ``num_samples`` (the clips
      written), ``samples_per_split``, ``vocabulary`` (the 200 class
      names in published order), ``label_mapping`` (each class name to
      its published index), ``num_stimuli`` and ``citation_files``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download fsd50k --splits eval --n-categories 10 \
             --n-per-category 5 --random-seed 42

      The command line reads ``--splits``, ``--n-categories``,
      ``--n-per-category`` and ``--random-seed``, which defaults to
      42.

Selection parameters
--------------------

You choose splits, classes and clips with the fields of
``Fsd50kSubsetConfig``. Both splits, every class and every clip are
taken when you give none. A generic ``SubsetConfig`` is accepted and
rebuilt as an ``Fsd50kSubsetConfig``, carrying over the fields it
holds. A field FSD50K does not read raises ``TypeError``.

.. note::

   FSD50K selects its classes by count, through ``num_categories``.
   ``categories``, inherited from ``SubsetConfig``, raises
   ``ValueError``.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Meaning
   * - ``splits``
     - ``["dev", "eval"]``
     - The official splits to take. Another name raises
       ``ValueError``.
   * - ``num_categories``
     - ``None``
     - Number of the 200 classes to keep, drawn under
       ``random_seed``. Without a seed the draw differs on every run.
   * - ``files_per_category``
     - ``None``
     - Clips taken for each class across the requested splits; see
       `Counting`_ below.
   * - ``random_seed``
     - ``None``
     - Seeds the draw of classes under ``num_categories``.

FSD50K refuses ``sample_fraction``, ``exclude_items`` and
``exclude_items_from`` with ``ValueError``: it chooses its clips while
reading them.

Multi-label selection
^^^^^^^^^^^^^^^^^^^^^

With ``num_categories`` set, a clip is kept when **any** of its labels
is in the kept set. The clip retains its **full** label set, including
labels outside the kept classes. A set built for three classes
therefore lists more than three labels.

Counting
^^^^^^^^

``files_per_category`` counts across all requested splits together,
not per split. The clips of each split are read in filename order. A
clip is admitted while at least one of its counted labels is below the
number, and is then counted once for each of them. The counted labels
are the kept classes when ``num_categories`` is given, and every label
of the clip otherwise. A class can therefore end with more clips than
the number, through clips it shares with another counted class.

.. warning::

   Once every split is read, a counted class labeling fewer clips than
   the number raises ``ValueError`` naming it, and no events file is
   written. Without ``num_categories``, every class that labels a
   written clip is checked, so a rare class can raise even when you
   did not ask for it.

Directory name
--------------

A set is written to ``ds-fsd50k`` followed by the entities below, in
this order. A download of both splits in full, requested as
``["dev", "eval"]``, is written ``ds-fsd50k`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``split-``
     - ``splits`` is not ``["dev", "eval"]``; the names joined with
       ``+`` in the order requested, so ``["eval", "dev"]`` is
       written.
     - ``split-eval``, ``split-eval+dev``
   * - ``cat-``
     - ``num_categories`` is given.
     - ``cat-10``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-5``

.. note::

   ``random_seed`` is not written into the name. Give sets that differ
   only in their seed a ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Clips are written under ``stimuli/<split>/``, with one events file per
split, ``events_dev.tsv`` and ``events_eval.tsv``, each with its JSON
sidecar. Rows are sorted by clip identifier.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``split``
     - The upstream ``train`` or ``val`` partition of a ``dev`` clip;
       empty for an ``eval`` clip. The official split is the events
       file the row is in.
   * - ``stim_file``
     - Path to the clip, relative to the set's root.
   * - ``channels``
     - Number of audio channels.
   * - ``duration_s``
     - Clip duration in seconds.
   * - ``filename``
     - The clip's published filename.
   * - ``category``
     - Every label of the clip, separated by ``;``. Upstream separates
       them with commas, in a column it calls ``labels``, which the
       sidecar records as ``OriginalName``.
   * - ``sample_rate``
     - Sample rate in Hz.
   * - ``source_ref``
     - The clip's published filename, which names it in the source.
   * - ``stim_id``
     - The Freesound clip identifier.

To read a set back, one split at a time, see
:doc:`../../usage/loading`.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_audition_plot_fsd50k_multilabel.py`
  downloads three classes of the ``eval`` split and counts the labels
  the kept clips carry, more than the three asked for.

Citation and license
--------------------

Fonseca, E., Favory, X., Pons, J., Font, F., & Serra, X. (2022).
FSD50K: An Open Dataset of Human-Labeled Sound Events.
*IEEE/ACM TASLP*, 30, 829-852.

The corpus is released under CC-BY, and each clip under the license
its Freesound contributor chose: CC0, CC-BY, CC-BY-NC or CC Sampling+.
If you redistribute a set, each clip keeps its own terms; the corpus
license does not override them. Each download writes the citation in
plain text, LaTeX and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`audioset`: the index whose ontology FSD50K's classes come from
- :doc:`esc50`: single-label environmental sounds
- :doc:`../audition`: all audio datasets
- :doc:`../overview`: every dataset, with licenses
