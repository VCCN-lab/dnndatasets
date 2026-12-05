Datasets overview
=================

DNNDatasets downloads datasets used in deep learning and neuroscience
research and builds stimulus sets from them. This page lists every
dataset the package offers. Each one comes with download options and
subset selection, and every set you build is written in the same
directory layout, modeled on BIDS.

Available datasets
------------------

The table below lists every dataset the package registers, one row
each, generated from the registry. Sizes are those of the published
source; ``--`` means the source publishes no single figure. Use the
filters to narrow the table, for example to the datasets you can
stream.

.. tab-set::

   .. tab-item:: Columns

      .. list-table::
         :header-rows: 1
         :widths: 20 80

         * - Column
           - What it holds
         * - **Dataset**
           - The name :func:`dnndatasets.api.create_dataset_downloader`
             is called with. Links to the dataset's own section.
         * - **Modality**
           - ``image``, ``audio`` or ``video``.
         * - **Tasks**
           - What the dataset is normally used for, from the
             controlled vocabulary in
             :mod:`dnndatasets.vocabulary`. A dataset carrying
             several matches a filter if **any** of them is selected.
         * - **Classes**
           - How many labels the full dataset draws from. ``--``
             where the publisher states none.
         * - **Size (GB)**
           - Approximate size of the full download. Index-only
             datasets are small here: they ship labels only.
         * - **Splits**
           - The publisher's own splits, where there are any, and
             ``none`` where a selection has to make its own.
         * - **License**
           - The license as the dataset states it, linked to its
             terms: the license deed, or the publisher's statement of
             terms where the license is the publisher's own.
         * - **License type**
           - The license identifier: an SPDX identifier such as
             ``CC-BY-NC-SA-4.0`` where one applies, ``custom`` for terms
             published only as prose, and ``mixed`` for a dataset whose
             items carry different licenses.
         * - **Access**
           - ``open`` where anybody can fetch it, otherwise the
             ``DownloadConfig`` field that carries the credential its
             terms grant: ``auth_token`` for a Hugging Face token,
             ``password`` for an archive password.
         * - **Retrieval**
           - ``bulk`` downloads the archive, ``stream`` reads without
             materializing it. A dataset offering both can be asked
             for either with ``mode``.

   .. tab-item:: Filters

      .. list-table::
         :header-rows: 1
         :widths: 20 80

         * - Filter
           - Behavior
         * - **Modality**, **Splits**, **License type**, **Access**
           - Multi-select. Selecting nothing leaves the column
             unfiltered.
         * - **License**
           - The search box above the table, which matches the
             license text, such as ``non-commercial``, along with every
             other column.
         * - **Tasks**, **Retrieval**
           - Multi-select with any-match semantics: a dataset
             registered as ``("audio-classification", "sound-event-recognition")``
             matches a filter on either.
         * - **Classes**, **Size (GB)**
           - Numeric minimum and maximum. Leaving a box blank
             disables that bound. A dataset that states no value is
             excluded once either bound is set: ``--`` cannot be
             compared.

.. raw:: html

   <div class="dnndatasets-overview">

.. raw:: html
   :file: ../_generated/dataset_overview.html

.. raw:: html

   </div>

Registry queries
----------------

Everything in the table is also reachable from Python.
:func:`dnndatasets.api.list_available_datasets` names the datasets,
and :func:`dnndatasets.api.get_all_dataset_info` returns the fields
the columns show. To list the datasets you can stream:

.. code-block:: python

    from dnndatasets.api import get_all_dataset_info
    from dnndatasets.builtin import register_builtin_datasets

    register_builtin_datasets()
    info = get_all_dataset_info()

    streamable = [
        name
        for name, dataset in info.items()
        if "stream" in dataset.retrieval_modes
    ]

To search the categories within datasets, use
:func:`dnndatasets.api.search_categories`. To compare two built sets,
use :func:`dnndatasets.api.compare_stimulus_sets`.
:func:`dnndatasets.api.match_datasets_by_property` matches two built
sets, given as their ``DatasetDiagnostics``, on the distribution of a
per-image property such as resolution, file size or sharpness.

Datasets by modality
--------------------

Each dataset links to its section on the modality page, with what you
need to download it, and to its reference page, which covers every
download option.

.. tab-set::

   .. tab-item:: Vision

      Face recognition, object classification and fine-grained
      categorization. :doc:`vision` compares them.

      .. list-table::
         :header-rows: 1
         :widths: 22 40 14 24

         * - Dataset
           - Content
           - Classes
           - Reference
         * - :ref:`ImageNet-1K <dataset-imagenet1k>`
           - 1,431,167 images of objects, WordNet hierarchy
           - 1,000
           - :doc:`vision/imagenet1k`
         * - :ref:`Food-101 <dataset-food101>`
           - 101,000 food photographs
           - 101
           - :doc:`vision/food101`
         * - :ref:`ecoset <dataset-ecoset>`
           - 1,500,000 images of basic-level object categories
           - 565
           - :doc:`vision/ecoset`
         * - :ref:`THINGS <dataset-things>`
           - 1,854 (``cc0``) or 26,107 (``full``) images of object
             concepts
           - 1,854
           - :doc:`vision/things`
         * - :ref:`DigiFace-1M72 <dataset-digiface1m72>`
           - 720,000 synthetic faces, 72 per identity
           - 10,000 identities
           - :doc:`vision/digiface1m72`
         * - :ref:`DigiFace-1M5 <dataset-digiface1m5>`
           - 499,995 synthetic faces, 5 per identity
           - 99,999 identities
           - :doc:`vision/digiface1m5`

   .. tab-item:: Audition

      Environmental sounds, sound events and auditory neuroscience
      stimuli. :doc:`audition` compares them.

      .. list-table::
         :header-rows: 1
         :widths: 22 40 14 24

         * - Dataset
           - Content
           - Classes
           - Reference
         * - :ref:`ESC-50 <dataset-esc50>`
           - 2,000 five-second environmental recordings in five folds
           - 50
           - :doc:`audition/esc50`
         * - :ref:`FSD50K <dataset-fsd50k>`
           - 51,197 multi-label Freesound clips
           - 200
           - :doc:`audition/fsd50k`
         * - :ref:`Natural-Sounds-165 <dataset-natural-sounds-165>`
           - 165 two-second natural sounds used in auditory fMRI
           - 11 supercategories
           - :doc:`audition/natural_sounds_165`
         * - :ref:`AudioSet <dataset-audioset>`
           - Index of ten-second YouTube segments, multi-label; no audio
           - 527
           - :doc:`audition/audioset`
         * - :ref:`VGGSound <dataset-vggsound>`
           - Index of 199,467 ten-second YouTube segments; no audio
           - 310
           - :doc:`audition/vggsound`

   .. tab-item:: Video

      Human action recognition. :doc:`video` compares them.

      .. list-table::
         :header-rows: 1
         :widths: 22 40 14 24

         * - Dataset
           - Content
           - Classes
           - Reference
         * - :ref:`HMDB51 <dataset-hmdb51>`
           - 6,766 action clips from films and public video archives
           - 51
           - :doc:`video/hmdb51`
         * - :ref:`UCF101 <dataset-ucf101>`
           - 13,320 action clips from YouTube
           - 101
           - :doc:`video/ucf101`

Shared features
---------------

Every set DNNDatasets writes has these features:

**Directory layout**
   A set is laid out after BIDS: ``dataset_description.json`` and
   ``README`` at the top, the stimuli under ``stimuli/`` where the
   publisher distributes them, events files beside them, and source
   material under ``sourcedata/``.

**Subset selection**
   Download only the data you need: specific categories, identity
   counts, or sample fractions.

**Metadata files**
   Each set carries ``dataset_description.json``, events files and
   ``checksums.tsv``. A set with splits has one events file per split,
   ``events_<split>.tsv``. THINGS, and a DigiFace set cut into no
   splits, write ``events.tsv``; Natural-Sounds-165, HMDB51 and UCF101
   write ``events_all.tsv``; ESC-50 writes one per fold,
   ``events_fold-<n>.tsv``.

**Resumed downloads**
   A rerun reuses files already complete and re-fetches interrupted ones.

**Integrity records**
   ``checksums.tsv`` records the size and SHA-256 of every file a set
   holds, and :func:`dnndatasets.api.verify_manifest` checks a set
   against it.

**Caching**
   Downloaded archives are cached for reuse across multiple subsets.

**Splits**
   You select a dataset's published splits by the names listed on its
   page, and the split each item came from is recorded.

New datasets
------------

To add a dataset:

1. Implement a downloader class that inherits from
   ``BaseDatasetDownloader``.
2. Register the dataset in the registry.
3. Add its documentation.

See :doc:`../architecture` and :doc:`../contributing` for details.

Dataset requests
----------------

If you would like a specific dataset added to DNNDatasets:

1. Open an issue on `GitHub <https://github.com/VCCN-lab/dnndatasets/issues>`_
2. Provide dataset information:

   - Dataset name and homepage
   - Download URLs (if publicly accessible)
   - License information

3. If possible, provide example download code or API details.

See also
--------

- :doc:`../usage`: the usage guide for downloading datasets
- :doc:`../api_ref`: the API reference
- :doc:`../auto_examples/index`: the gallery examples
- :doc:`../architecture`: extending DNNDatasets with new datasets