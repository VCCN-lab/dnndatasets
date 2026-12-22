Natural-Sounds-165
==================

Natural-Sounds-165 is the set of 165 two-second natural sounds used in
human auditory fMRI experiments. You can use it to compare auditory
cortex with deep networks on the same stimuli: it was introduced by
Norman-Haignere et al. (2015) and has been reused in that work.

The sounds were chosen to cover everyday auditory experience, and
listeners assigned them to 11 supercategories.

:Source: `McDermott lab <http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html>`_
:License: Research use; see McDermott lab terms
   (`terms <http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html>`_)
:Size: ~0.05 GB
:Samples: 165
:Categories: 11 supercategories
:Splits: none published; a set is written as the single split ``all``

Access
------

The stimuli come as one archive, ``naturalsounds165.zip``, from the
McDermott lab. A download fetches it whole, about 50 MB, into the
cache directory and unpacks it there. The cache directory is
``<cache_dir>/natural-sounds-165``, or
``./dnndatasets/cache/natural-sounds-165`` in the working directory
when no ``cache_dir`` is set (see :doc:`../../usage/downloading`).

The archive is one flat directory. The supercategory of each sound
comes from the published assignment, ``category_labels.csv``, fetched
from the authors' repository for the paper. A sound the assignment
does not cover raises ``KeyError``; its category is not guessed from
its filename. To use local copies of both, pass
``download(archive_path=..., category_labels_path=...)``, and nothing
is fetched.

Download
--------

To take every sound of two supercategories, English speech and music,
list them in ``supercategories``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig,
             NaturalSounds165Downloader,
             NaturalSounds165SubsetConfig,
         )

         config = DownloadConfig(data_dir="./data")
         config.subset_config = NaturalSounds165SubsetConfig(
             supercategories=["EngSpeech", "Music"],
         )
         result = NaturalSounds165Downloader(config=config).download()
         print(result["num_samples"], result["supercategories"])

      The result holds ``dataset_dir``, ``num_samples`` (the sounds
      written), ``supercategories`` (those written, sorted),
      ``num_stimuli`` and ``citation_files``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         dnndatasets download natural-sounds-165 \
             --supercategories EngSpeech,Music --files-per-supercategory 5

      The command line reads ``--supercategories`` and
      ``--files-per-supercategory``. ``--random-seed`` raises
      ``ValueError`` with any value, since the sounds are taken in a
      fixed order.

The whole set is only 165 sounds, and you can often download all of
it.

Selection parameters
--------------------

You choose supercategories and sounds with the fields of
``NaturalSounds165SubsetConfig``. Every supercategory and every sound
is taken when you give none.

.. note::

   ``categories`` or ``files_per_category`` given to
   ``NaturalSounds165SubsetConfig`` raises ``ValueError`` naming
   ``supercategories`` or ``files_per_supercategory``.

A generic ``SubsetConfig`` is accepted and rebuilt as a
``NaturalSounds165SubsetConfig``: its ``categories`` is read as
``supercategories`` and its ``files_per_category`` as
``files_per_supercategory``. A field neither class reads raises
``TypeError``.

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - Parameter
     - Default
     - Meaning
   * - ``supercategories``
     - ``None``
     - The supercategories to take, by their published names. An
       empty list or an unpublished name raises ``ValueError``.
   * - ``files_per_supercategory``
     - ``None``
     - Sounds taken from each selected supercategory, the first in
       filename order. A value below one raises ``ValueError``, and so
       does a supercategory holding fewer, before anything is written.
   * - ``random_seed``
     - ``None``
     - Raises ``ValueError`` when given. Nothing is drawn at random:
       the sounds of each supercategory are taken in filename order.

Natural-Sounds-165 refuses ``sample_fraction``, ``exclude_items`` and
``exclude_items_from`` with ``ValueError``.

Supercategories
^^^^^^^^^^^^^^^

The 11 supercategories are the dataset's own grouping. You narrow the
stimulus set to a contrast of interest, such as English speech against
music, by selecting supercategories. ``files_per_supercategory``
balances a contrast whose supercategories hold different numbers of
sounds. The names are those of the published assignment:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Name
     - Sounds
   * - ``Music``
     - Instrumental music
   * - ``Song``
     - Music with singing
   * - ``EngSpeech``
     - English speech
   * - ``ForSpeech``
     - Speech in other languages
   * - ``HumVoc``
     - Human non-speech vocalizations
   * - ``AniVoc``
     - Animal vocalizations
   * - ``HumNonVoc``
     - Human non-vocal sounds
   * - ``AniNonVoc``
     - Animal non-vocal sounds
   * - ``Nature``
     - Nature sounds
   * - ``Mechanical``
     - Mechanical sounds
   * - ``EnvSound``
     - Environmental sounds

Directory name
--------------

A set is written to ``ds-natural-sounds-165`` followed by the entities
below, in this order. A download of all 165 sounds is written
``ds-natural-sounds-165`` alone.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``super-``
     - ``supercategories`` is given; the value counts them.
     - ``super-2``
   * - ``fps-``
     - ``files_per_supercategory`` is given.
     - ``fps-5``

.. note::

   The entity counts the supercategories and does not name them. Give
   two selections of two different supercategories a ``data_dir``
   each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Sounds are written under ``stimuli/<supercategory>/``, with one events
file, ``events_all.tsv``, and its sidecar ``events_all.json``. Rows are
sorted by category and sound.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``stim_file``
     - Path to the sound, relative to the set's root.
   * - ``channels``
     - Number of audio channels.
   * - ``duration_s``
     - Duration in seconds.
   * - ``filename``
     - The sound's published filename.
   * - ``sample_rate``
     - Sample rate in Hz.
   * - ``source_ref``
     - The sound's published filename, which names it in the source.
   * - ``stim_id``
     - The filename without its extension.
   * - ``category``
     - The published supercategory (``EngSpeech``); the sidecar's
       ``OriginalName`` is ``category``, the term of the published
       assignment.

To read a set back, as the split ``all``, see
:doc:`../../usage/loading`.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_audition_plot_natural_sounds_165.py`
  lists the published supercategories, downloads two of them and
  reports how many sounds each holds and their duration and sample
  rate.

Citation and license
--------------------

Norman-Haignere, S., Kanwisher, N. G., & McDermott, J. H. (2015).
Distinct cortical pathways for music and speech revealed by
hypothesis-free voxel decomposition. *Neuron*, 88(6), 1281-1296.
https://doi.org/10.1016/j.neuron.2015.11.035

The sounds are released for research use under the McDermott lab's
terms. The repository the supercategory assignment is fetched from
declares no license. Each download writes the citation in plain text,
LaTeX and BibTeX under ``sourcedata/citation/`` (see
:doc:`../../usage/citation`).

See also
--------

- :doc:`esc50`: environmental sounds in 50 categories
- :doc:`../audition`: all audio datasets
- :doc:`../overview`: every dataset, with licenses
