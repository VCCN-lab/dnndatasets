ESC-50
======

ESC-50 holds 2,000 five-second environmental recordings across 50
balanced categories, 40 clips each. You can use it to train and
evaluate environmental sound classifiers, with five predefined folds
that keep your cross-validation results comparable with published
ones.

The categories fall into five broad types: animals, natural
soundscapes and water, human non-speech sounds, interior and domestic
sounds, and exterior and urban noises. Every clip carries exactly one
label.

:Source: `karolpiczak/ESC-50 <https://github.com/karolpiczak/ESC-50>`_
:Retrieved from: the Hugging Face mirror `ashraq/esc50
   <https://huggingface.co/datasets/ashraq/esc50>`_, at a recorded
   revision
:License: `CC BY-NC-SA 4.0 <https://creativecommons.org/licenses/by-nc-sa/4.0/>`_
:Size: ~0.6 GB
:Samples: 2,000
:Classes: 50
:Folds: 1 to 5, 400 clips each
:Splits: ``fold-1`` to ``fold-5``, one per fold, reported by the
   overview and by ``dnndatasets info esc50``; a set selects them with
   ``folds``

Access
------

The clips are read from the Hugging Face mirror ``ashraq/esc50``,
which holds the whole corpus as one split, and you need no account or
token. The mirror is loaded through the Hugging Face ``datasets``
library. The first download fetches all of it, about 0.6 GB, into the
Hugging Face cache, and later downloads read it from there. Your
selection is applied while the clips are written.

The mirror is read at one revision. The revision is resolved when the
download starts, and the set's ``dataset_description.json`` records
it as ``SourceVersion``. To read an earlier revision, pass
``DownloadConfig(revision=...)`` (see :doc:`../../usage/provenance`).

Each selected clip is decoded and written as a 16-bit PCM WAV file.

Download
--------

To take five clips of each of ten categories drawn under a seed, from
folds 1 and 2, set ``folds``, ``num_categories`` and
``files_per_category``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, Esc50Downloader, Esc50SubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = Esc50SubsetConfig(
             folds=[1, 2],
             num_categories=10,
             files_per_category=5,
             random_seed=42,
         )
         result = Esc50Downloader(config=config).download()
         print(result["num_samples"], result["folds"])

      The result holds ``dataset_dir``, ``num_samples`` (the clips
      written), ``folds``, ``num_stimuli`` and ``citation_files``.

   .. tab-item:: Command line
      :sync: cli

      .. note::

         The command line has no option for ``categories`` or
         ``num_categories``, so a command-line set holds all 50
         categories.

      .. code-block:: bash

         dnndatasets download esc50 --folds 1,2 --n-per-category 5

      The command line reads ``--folds``, ``--n-per-category`` and
      ``--random-seed``.

Selection parameters
--------------------

You choose folds, categories and clips with the fields of
``Esc50SubsetConfig`` that ESC-50 reads. Every fold, every category
and every clip is taken when you give none.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Meaning
   * - ``folds``
     - ``[1, 2, 3, 4, 5]``
     - The published folds to take. A fold outside 1 to 5 raises
       ``ValueError``.
   * - ``categories``
     - ``None``
     - The categories to keep, by their published names
       (``brushing_teeth``). An empty list raises ``ValueError``, and
       so does a name the source does not hold, once the source is
       read.
   * - ``num_categories``
     - ``None``
     - Number of the 50 categories to keep. Without ``random_seed``
       they are the first in source order; with one, a seeded draw.
       Given with ``categories``, it has to equal the number of
       categories named, or it raises ``ValueError``.
   * - ``files_per_category``
     - ``None``
     - Clips taken from each category in each selected fold, at most
       8. A larger number raises ``ValueError``.
   * - ``random_seed``
     - ``None``
     - Seeds the draw of categories under ``num_categories``.

You choose categories by name through ``categories`` or by count
through ``num_categories``. ESC-50 refuses ``sample_fraction``,
``exclude_items`` and ``exclude_items_from`` with ``ValueError``: it
chooses its clips while reading them.

Folds
^^^^^

The five folds are the dataset's own partitioning. Clips from the same
source recording never span folds. Selecting folds keeps that
property: a set built from folds 1 to 4 and a set built from fold 5
hold none of each other's recordings.

Clips per fold
^^^^^^^^^^^^^^

A fold holds 8 clips of each category, so ``files_per_category`` is at
most 8. It applies to each fold separately: ten categories at five
clips in two folds write 100 clips. The clips are the first of each
category in source order. The seed chooses categories, not clips.

Directory name
--------------

A set is written to ``ds-esc50`` followed by the entities below, in
this order. A download of all of ESC-50 is written ``ds-esc50`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``fold-``
     - ``folds`` is not all five; the fold numbers sorted and run
       together.
     - ``fold-12``
   * - ``cat-``
     - ``categories`` is given: the first three names in the order
       given, with everything but letters and digits removed and
       joined with ``+``, and any further names counted as
       ``+<n>more``. Otherwise ``num_categories`` is given, and the
       value is the count.
     - ``cat-dog+rain``, ``cat-dog+rain+brushingteeth+1more``,
       ``cat-10``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-5``

.. note::

   ``random_seed`` is not written into the name. Give sets that differ
   only in their seed a ``data_dir`` each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Clips are written under ``stimuli/fold-<n>/<category>/``. Every fold
gets one events file, ``events_fold-<n>.tsv``, with its sidecar
``events_fold-<n>.json``. Rows are sorted by category and clip.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``stim_file``
     - Path to the clip, relative to the set's root.
   * - ``category``
     - The class name (``brushing_teeth``).
   * - ``channels``
     - Number of audio channels.
   * - ``duration_s``
     - Clip duration in seconds.
   * - ``filename``
     - The clip's published filename (``1-137-A-32.wav``).
   * - ``fold``
     - The published fold, 1 to 5.
   * - ``sample_rate``
     - Sample rate in Hz.
   * - ``source_ref``
     - The clip's published filename, which names it in the source.
   * - ``stim_id``
     - The filename without its extension.
   * - ``target``
     - ESC-50's class index, 0 to 49.

To read a set back, see :doc:`../../usage/loading`. You read a set
divided by folds one fold at a time, by the split name ``fold-<n>``.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_audition_plot_esc50_folds.py` prints
  the directory name folds produce, downloads the same three
  categories from two folds and compares the two sets on their audio
  features.

Citation and license
--------------------

Piczak, K. J. (2015). ESC: Dataset for environmental sound
classification. *ACM MM'15*, 1015-1018.
https://doi.org/10.1145/2733373.2806390

The clips are released under CC BY-NC-SA 4.0: non-commercial use, with
attribution, and derived sets shared under the same terms. Each
download writes the citation in plain text, LaTeX and BibTeX under
``sourcedata/citation/`` (see :doc:`../../usage/citation`).

See also
--------

- :doc:`fsd50k`: multi-label sound events, with audio
- :doc:`../audition`: all audio datasets
- :doc:`../overview`: every dataset, with licenses
