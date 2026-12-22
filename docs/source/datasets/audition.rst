:tocdepth: 2

Audition datasets
=================

This page gathers the audio datasets in DNNDatasets, for
environmental sound classification, multi-label sound event
recognition and auditory neuroscience. Compare them in the table, then
follow a dataset's section for the shortest path to a download.

.. toctree::
   :titlesonly:
   :hidden:

   audition/esc50
   audition/fsd50k
   audition/natural_sounds_165
   audition/audioset
   audition/vggsound

Quick comparison
----------------

.. list-table::
   :header-rows: 1
   :widths: 15 10 20 15 15 15 15

   * - Dataset
     - Modality
     - Task
     - Size
     - Samples
     - Classes
     - Documentation
   * - **ESC-50**
     - Audio
     - Environmental Sound Classification
     - ~0.6 GB
     - 2,000
     - 50
     - :doc:`audition/esc50`
   * - **FSD50K**
     - Audio
     - Multi-label Sound Event Recognition
     - ~24 GB
     - 51,197
     - 200
     - :doc:`audition/fsd50k`
   * - **Natural-Sounds-165**
     - Audio
     - Auditory Neuroscience Stimuli
     - ~0.05 GB
     - 165
     - 11 supercategories
     - :doc:`audition/natural_sounds_165`
   * - **AudioSet**
     - Audio (index)
     - Multi-label Sound Event Recognition
     - ~2.5 GB
     - 20,371 (eval)
     - 527
     - :doc:`audition/audioset`
   * - **VGGSound**
     - Audio (index)
     - Audio Event Classification
     - ~0.008 GB
     - 199,467
     - 310
     - :doc:`audition/vggsound`

.. note::

   AudioSet and VGGSound are indexes, not stimulus sets. Their
   publishers distribute YouTube identifiers, timestamps and labels,
   and no audio; the clips belong to the people who uploaded them. A
   download of either writes the published index under
   ``sourcedata/`` with its license and lists the segments in events
   files. ``stimuli/`` is absent, and fetching the media is your own
   step. ESC-50, FSD50K and Natural-Sounds-165 carry audio from their
   publishers.

Datasets
--------

Each section below gives you what you need to download one dataset.
The reference page linked at its end covers the rest: selection
strategies, events structure and worked recipes.

.. _dataset-esc50:

ESC-50
^^^^^^

2,000 five-second environmental recordings across 50 balanced
categories, distributed in five predefined folds for cross-validation.
Each clip carries exactly one label.

:Source: `karolpiczak/ESC-50 <https://github.com/karolpiczak/ESC-50>`_
:Retrieved from: the Hugging Face mirror `ashraq/esc50 <https://huggingface.co/datasets/ashraq/esc50>`_
:License: `CC BY-NC-SA 4.0 <https://creativecommons.org/licenses/by-nc-sa/4.0/>`_
:Size: ~0.6 GB
:Samples: 2,000
:Classes: 50
:Splits: five cross-validation folds, ``fold-1`` to ``fold-5``

To take five clips of each category from folds 1 and 2:

.. code-block:: python

   from dnndatasets.api import Esc50Downloader, Esc50SubsetConfig, DownloadConfig

   config = DownloadConfig(data_dir="./data")
   # 5 clips of each category from each fold; a fold holds 8 per category
   config.subset_config = Esc50SubsetConfig(folds=[1, 2], files_per_category=5)
   Esc50Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download esc50 --folds 1,2 --n-per-category 5

Full reference: :doc:`audition/esc50`

.. _dataset-fsd50k:

FSD50K
^^^^^^

51,197 Freesound clips, 108.3 hours in total, labeled with 200 classes
drawn from the AudioSet ontology. Each clip carries one or more
labels, so FSD50K poses a multi-label sound event classification
problem. It ships two official splits, ``dev`` and ``eval``, and the
events files of ``dev`` also record an upstream ``train``/``val``
partition.

Audio and ground truth are fetched from the Zenodo record. Labels are
written to the events files separated by ``;``. Selecting a subset of
categories keeps a clip when any of its labels is in the kept set, and
the clip retains its full label set.

:Source: `Zenodo record <https://zenodo.org/records/4060432>`_
:License: CC-BY, with individual clips CC0, CC-BY, CC-BY-NC or CC Sampling+ (`terms <https://zenodo.org/records/4060432>`_)
:Size: ~24 GB
:Samples: 51,197
:Classes: 200
:Splits: ``dev``, ``eval``

.. note::

   You need the ``zip`` command-line tool for either split. Both
   splits' audio is distributed as a split archive: ``dev`` as
   ``.z01`` through ``.z05`` plus ``.zip``, and ``eval`` as ``.z01``
   plus ``.zip``. Python's ``zipfile`` cannot read that layout, so the
   parts are merged with ``zip -s 0`` first.

To take five clips for each of ten classes drawn under a seed, from
the ``eval`` split:

.. code-block:: python

   from dnndatasets.api import Fsd50kDownloader, Fsd50kSubsetConfig, DownloadConfig

   config = DownloadConfig(data_dir="./data")
   config.subset_config = Fsd50kSubsetConfig(
       splits=["eval"], num_categories=10, files_per_category=5, random_seed=42
   )
   Fsd50kDownloader(config=config).download()

.. code-block:: bash

   dnndatasets download fsd50k --splits eval --n-categories 10 --n-per-category 5

Full reference: :doc:`audition/fsd50k`

.. _dataset-natural-sounds-165:

Natural-Sounds-165
^^^^^^^^^^^^^^^^^^

165 two-second natural sound stimuli grouped into 11 supercategories,
used in human auditory fMRI experiments.

:Source: `McDermott lab <http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html>`_
:License: Research use; see McDermott lab terms (`terms <http://mcdermottlab.mit.edu/svnh/Natural-Sound/Stimuli.html>`_)
:Size: ~0.05 GB
:Samples: 165
:Categories: 11 supercategories: ``Music``, ``Song``,
    ``EngSpeech``, ``ForSpeech``, ``HumVoc``, ``AniVoc``,
    ``HumNonVoc``, ``AniNonVoc``, ``Nature``, ``Mechanical``,
    ``EnvSound``

.. note::

   The archive is one flat directory of 165 files. Each stimulus's
   category comes from the assignment published with
   Norman-Haignere et al. (2015), which is fetched alongside the
   archive from the authors' repository; it is not inferred from a
   filename or a directory. A category the assignment does not use is
   refused.

To take every sound of two supercategories:

.. code-block:: python

   from dnndatasets.api import (
       NaturalSounds165Downloader,
       NaturalSounds165SubsetConfig,
       DownloadConfig,
   )

   config = DownloadConfig(data_dir="./data")
   config.subset_config = NaturalSounds165SubsetConfig(
       supercategories=["EngSpeech", "Music"]
   )
   NaturalSounds165Downloader(config=config).download()

.. code-block:: bash

   dnndatasets download natural-sounds-165 --supercategories EngSpeech,Music

Full reference: :doc:`audition/natural_sounds_165`

.. _dataset-audioset:

AudioSet
^^^^^^^^

An index of ten-second YouTube segments labeled with 527 sound
classes from the AudioSet ontology. A segment carries one or more
labels; across the ``eval`` split, 20,371 segments carry 51,804
labelings, up to eleven on a single segment.

Google publish the index: a segment CSV per split, the 527-class
vocabulary, the ontology, and 128-dimensional VGGish embeddings at one
per second. A download writes those under ``sourcedata/audioset/`` and
lists the segments in an events file per split. The embeddings are a
2.4 GB archive of TensorFlow records, fetched only when you ask for
them, and reading them needs the ``tensorflow`` extra.

:Source: `Google Research <https://research.google.com/audioset/>`_
:License: `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_ for the segments, vocabulary and embeddings; `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_ for the `ontology <https://github.com/audioset/ontology>`_; clip copyright held by the uploaders
:Size: ~2.5 GB with embeddings, ~0.1 GB without
:Samples: 20,371 (eval), 22,160 (balanced train), 2,041,789 (unbalanced train)
:Classes: 527
:Splits: ``eval``, ``balanced_train``, ``unbalanced_train``

.. warning::

   Google publish no audio. Obtaining the clips from YouTube, subject
   to YouTube's terms, is your own step.

To list at most five segments of each class from the ``eval`` split:

.. code-block:: python

   from dnndatasets.api import (
       AudioSetDownloader,
       AudioSetSubsetConfig,
       DownloadConfig,
   )

   config = DownloadConfig(data_dir="./data")
   config.subset_config = AudioSetSubsetConfig(
       splits=["eval"], files_per_category=5,
   )
   AudioSetDownloader(config=config).download()

.. code-block:: bash

   dnndatasets download audioset --splits eval --n-per-category 5

Full reference: :doc:`audition/audioset`

.. _dataset-vggsound:

VGGSound
^^^^^^^^

An index of 199,467 ten-second YouTube segments labeled with 310
audio event classes covering musical instruments, animal
vocalizations, human actions and environmental sounds. Each segment
carries a single label. The index ships ``train`` and ``test`` splits
and spans 161,810 distinct videos, so some videos contribute more
than one segment.

The authors state that the copyright remains with the original owners
of the videos. A download writes ``vggsound.csv`` under
``sourcedata/vggsound/`` and lists the segments in an events file per
split.

:Source: `VGG, Oxford <https://www.robots.ox.ac.uk/~vgg/data/vggsound/>`_ (index at `hche11/VGGSound <https://github.com/hche11/VGGSound>`_)
:License: `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_ for the annotations; clip copyright held by the original owners of the videos
:Size: ~0.008 GB
:Samples: 199,467
:Classes: 310
:Splits: ``train``, ``test``

.. warning::

   The authors publish no audio. Obtaining the clips from YouTube,
   subject to YouTube's terms, is your own step.

To list five segments for each of ten classes drawn under a seed, from
the ``test`` split:

.. code-block:: python

   from dnndatasets.api import (
       DownloadConfig,
       VggsoundDownloader,
       VggsoundSubsetConfig,
   )

   config = DownloadConfig(data_dir="./data")
   config.subset_config = VggsoundSubsetConfig(
       splits=["test"], num_categories=10, files_per_category=5,
       random_seed=42,
   )
   VggsoundDownloader(config=config).download()

.. code-block:: bash

   dnndatasets download vggsound --splits test --n-categories 10 --n-per-category 5

Full reference: :doc:`audition/vggsound`

Output structure
----------------

Audition datasets are written in the same BIDS-like layout as the
vision datasets, with audio files under ``stimuli/`` and one events
file per split, ``events_<split>.tsv``, describing each clip. FSD50K
events carry ``stim_id``, ``filename``, ``category``, ``split``,
``duration_s``, ``sample_rate``, ``channels``, ``stim_file`` and
``source_ref``. ESC-50 writes one events file per fold,
``events_fold-<n>.tsv``, and Natural-Sounds-165 one for the whole
set, ``events_all.tsv``. AudioSet and VGGSound write no ``stimuli/``.

Audio dataset contributions
---------------------------

To contribute an audio dataset downloader:

1. See :doc:`../architecture` for implementation guidelines.
2. Follow the same patterns as the vision downloaders.
3. Record audio-specific metadata, such as duration and sample rate.
4. Support common audio formats (WAV, MP3, FLAC).

Dataset requests
----------------

If you need a specific audio dataset:

1. Open an issue on `GitHub <https://github.com/VCCN-lab/dnndatasets/issues>`_
2. Provide dataset details (name, URL, license)
3. Describe your use case
4. If possible, provide download URLs and example code

See also
--------

- :doc:`overview`: all datasets
- :doc:`vision`: vision datasets
- :doc:`video`: video datasets
- :doc:`../usage`: the usage guide
- :doc:`../auto_examples/index`: the gallery examples
- :doc:`../contributing`: how to contribute
