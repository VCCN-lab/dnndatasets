HMDB51
======

HMDB51 holds 6,766 clips of 51 human actions, collected from films and
public video archives. You can use it to train and evaluate
action-recognition networks, or to draw short action clips as video
stimuli.

Each clip carries one action label, and every class holds at least
101 clips.

:Source: `HMDB51 <https://serre.lab.brown.edu/hmdb51.html>`_
:Retrieved from: ``innat/HMDB51`` on the Hugging Face Hub, at a
   recorded revision
:License: Research use; see the HMDB51 terms
   (`terms <https://serre.lab.brown.edu/hmdb51.html>`_)
:Size: ~2.1 GB
:Samples: 6,766
:Classes: 51
:Splits: none retrieved; a set is written as the single split ``all``

Access
------

The publisher distributes HMDB51 as RAR archives. The mirror read here
holds it as one zip archive, ``hmdb51_org.zip``, with a directory of
AVI clips per class, and you need no account or token. A download
reads the archive's directory first, then fetches only the selected
clips by HTTP byte range. A few classes at two clips each transfer a
few megabytes of the 2.1 GB archive.

The archive is read at one revision of the mirror. The revision is
resolved when the download starts, and the set's
``dataset_description.json`` records it as ``SourceVersion``. To
rebuild a set from its own record, pass that revision as
``DownloadConfig(revision=...)`` (see :doc:`../../usage/provenance`).

.. note::

   The official train/test splits are published separately and are
   not retrieved. Every clip of a set is in the split ``all``, and the
   events sidecar says so.

Download
--------

To take two named classes at two clips each, list them in ``classes``
and set ``clips_per_class``. Where a class holds more clips than you
asked for, the seed decides which ones are taken, so the same
configuration rebuilds the same set.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, Hmdb51Downloader, Hmdb51SubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = Hmdb51SubsetConfig(
             classes=["throw", "wave"], clips_per_class=2, random_seed=42,
         )
         result = Hmdb51Downloader(config=config).download()
         print(result["num_clips"], result["num_classes"])

      The result holds ``dataset_dir``, ``num_clips``,
      ``num_classes``, ``classes`` (the class names taken) and
      ``num_stimuli``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download hmdb51 --categories throw,wave \
             --n-per-category 2 --random-seed 42

      ``--categories`` names the classes, ``--n-categories`` draws a
      number of them, and ``--n-per-category`` sets the clips per
      class. ``--random-seed`` defaults to 42.

Selection parameters
--------------------

You choose classes and clips with the fields of
``Hmdb51SubsetConfig``. Every class is taken when you give neither
``classes`` nor ``num_classes``, and every clip of a class when you
give neither ``clips_per_class`` nor ``sample_fraction``.

.. note::

   A generic ``SubsetConfig`` is read with its ``categories`` as
   ``classes``, ``num_categories`` as ``num_classes`` and
   ``files_per_category`` as ``clips_per_class``. The set's
   ``dataset_description.json`` records them under those names
   (``Classes``, ``NumClasses``, ``ClipsPerClass``).

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Meaning
   * - ``classes``
     - ``None``
     - Classes to take, as the archive spells its directories
       (``clap``, ``ride_bike``, ``wave``). A name the archive does
       not hold raises ``ValueError``.
   * - ``num_classes``
     - ``None``
     - Number of classes drawn under ``random_seed`` when
       ``classes`` is not given. More than the archive holds raises
       ``ValueError``.
   * - ``clips_per_class``
     - ``None``
     - Clips taken from each class, drawn under ``random_seed``. A
       number above what a class holds raises ``ValueError``.
   * - ``sample_fraction``
     - ``None``
     - Share of each class's clips, rounded to at least one. The
       archive's directory lists every clip, so a class's size is
       known before anything is fetched. Setting it together with
       ``clips_per_class`` raises ``ValueError``.
   * - ``random_seed``
     - ``42``
     - Seeds the draw of classes and of clips.
   * - ``exclude_items``
     - ``None``
     - Clips to leave out, by their path in the archive
       (``wave/<clip>.avi``).
   * - ``exclude_items_from``
     - ``None``
     - One or more earlier sets whose clips are left out, read from
       their events files.

Excluded clips are dropped before a class's clips are counted. A class
short by an excluded clip fills from the clips that remain, and two
sets of the same classes built this way share no clip.
See :doc:`../../usage/selection` for item references and exclusion
across all datasets, and :doc:`../../usage/configuration` for the
``DownloadConfig`` fields.

To take two further clips of each class of an earlier set, pass that
set's directory as ``exclude_items_from`` and its recorded revision as
``revision``:

.. code-block:: python

   # Two further clips of each class of an earlier set, read at the
   # revision that set recorded
   config = DownloadConfig(data_dir="./data", revision="<recorded revision>")
   config.subset_config = Hmdb51SubsetConfig(
       classes=["throw", "wave"], clips_per_class=2,
       exclude_items_from="./data/ds-hmdb51_cat-2_cpc-2",
   )

Directory name
--------------

A set is written to ``ds-hmdb51`` followed by the entities below, in
this order. A request for every class and every clip is written
``ds-hmdb51`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``cat-``
     - ``num_classes`` is given, or ``classes`` names classes; the
       value counts them.
     - ``cat-2``
   * - ``cpc-``
     - ``clips_per_class`` is given.
     - ``cpc-2``

.. note::

   ``sample_fraction``, ``random_seed`` and the exclusions are not
   written into the name. Give sets that differ only in them a
   ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Clips are written under ``stimuli/all/<class>/``, with one events file,
``events_all.tsv``, and its sidecar ``events_all.json``. Rows are
sorted by class and clip.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The class directory holding the clip (``wave``).
   * - ``label``
     - Numbers the selected classes from 0 in sorted order, so a
       class's label depends on the selection.
   * - ``category``
     - The class, as the archive spells it; the sidecar's
       ``OriginalName`` is ``action category``.
   * - ``split``
     - ``all``.
   * - ``database``
     - ``HMDB51``.
   * - ``stim_file``
     - Path to the clip, relative to the set's root
       (``stimuli/all/wave/<clip>.avi``).
   * - ``clip``
     - The clip's filename.
   * - ``source_ref``
     - The clip's path inside the archive (``wave/<clip>.avi``).

To read a set back, see :doc:`../../usage/loading`.
:doc:`../../usage/comparison` compares two sets on features read from
the video containers.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_video_plot_hmdb51_classes.py` draws
  three classes at two clips each, reports the bytes the selection
  transferred and the revision the set recorded, and builds a second
  set of the same classes that shares no clip with the first.
- :ref:`sphx_glr_auto_examples_video_plot_video_comparison.py` builds
  two HMDB51 sets of different actions and compares them on features
  read from the video containers.

Citation and license
--------------------

Kuehne, H., Jhuang, H., Garrote, E., Poggio, T., & Serre, T. (2011).
HMDB: A large video database for human motion recognition. *ICCV*.

The clips are released for research use under the terms on the
HMDB51 page. Each download writes the citation in plain text, LaTeX
and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`ucf101`: the other action dataset read by byte range
- :doc:`../video`: all video datasets
- :doc:`../overview`: every dataset, with licenses
