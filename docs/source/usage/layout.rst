Directory layout
================

This page helps you read a set on disk: its directory name, the files
it holds, and the columns of its events files. Every set the package
writes follows one layout, modeled on BIDS (the Brain Imaging Data
Structure): a directory named after the selection, the stimuli under
``stimuli/``, one events file per split listing every stimulus, and
metadata files describing the set.

The layout follows BIDS conventions, but a set is not a BIDS dataset.
There are no subjects, sessions or runs, ``SubsetInfo`` is not part of
the specification, and the package's own ``verify()`` checks the
structure.

Directory names
---------------

A set's directory name is ``ds-{dataset}`` followed by the entities
that describe its selection, each written as ``_{key}-{value}``.
Selections that differ in these entities land in different
directories under the same data directory, and you can read a set's
contents from its name. Some sets written by the gallery examples:

.. code-block:: text

   data/
   ├── ds-digiface1m72_subset-1_ids-3_fpc-5/                         # 3 identities of archive 1, 5 images each
   ├── ds-food101_split-train_cat-3_fpc-5/                           # 3 categories, 5 training images each
   ├── ds-food101_split-train+test_cat-5_fpc-3/                      # Two splits, 3 images per category in each
   ├── ds-imagenet1k_split-validation_group-fish_cat-16_fpc-2_stream/  # A semantic group, streamed
   ├── ds-esc50_fold-1_cat-3_fpc-4/                                  # Fold 1 only
   ├── ds-natural-sounds-165_super-2/                                # 2 supercategories
   └── ds-ucf101_cat-4_cpc-2/                                        # 4 classes, 2 clips each

Directory name components
^^^^^^^^^^^^^^^^^^^^^^^^^

Only the entities a configuration sets appear in its name, in the
order the dataset writes them. Split, node, group, edition, concept
and category names are stripped of every character that is not a
letter or a digit. A name therefore never introduces a separator of
its own: the node ``living_thing`` is written ``node-livingthing``, and
the AudioSet split ``balanced_train`` is written ``balancedtrain``.

.. list-table::
   :header-rows: 1
   :widths: 13 35 22 30

   * - Entity
     - Meaning
     - Example
     - Written by
   * - ``ds-``
     - Dataset prefix (``dataset_prefix``) and the registered dataset
       name.
     - ``ds-food101``
     - every dataset
   * - ``split-``
     - The splits the set holds, each in full, joined with ``+`` in
       the order requested. ImageNet-1K and Food-101 always write it.
       ecoset, FSD50K and VGGSound write it unless the list holds
       every published split in published order, AudioSet unless it
       is ``eval`` alone, and DigiFace whenever splits are requested,
       one split included.
     - ``split-train+validation``, ``split-eval+dev``,
       ``split-train``
     - ImageNet-1K, Food-101, ecoset, FSD50K, VGGSound, AudioSet,
       DigiFace-1M72, DigiFace-1M5
   * - ``subset-``
     - The archives the identities come from, their numbers run
       together; absent where every archive is used. DigiFace-1M5
       writes a part of an archive as ``<size>of<archive>``.
     - ``subset-1``, ``subset-135``, ``subset-500of2+3``
     - DigiFace-1M72, DigiFace-1M5
   * - ``ids-``
     - Number of identities.
     - ``ids-2000``
     - DigiFace-1M72, DigiFace-1M5
   * - ``edition-``
     - The THINGS edition.
     - ``edition-cc0``
     - THINGS
   * - ``node-``
     - The WordNet node the classes were drawn from.
     - ``node-vehicle``
     - ImageNet-1K
   * - ``group-``
     - The semantic groups the classes were drawn from, sorted and
       joined with ``+``.
     - ``group-fish``, ``group-birds+fish``
     - ImageNet-1K, Food-101
   * - ``cat-``
     - Number of categories or classes. THINGS, ESC-50 and AudioSet
       write the names where they were given: the first three joined
       with ``+`` in the order given, followed by ``+<n>more`` for the
       rest. AudioSet writes only names, the class identifiers in
       ``categories``.
     - ``cat-3``, ``cat-m09x0r``
     - ImageNet-1K, Food-101, ecoset, THINGS, ESC-50, FSD50K,
       VGGSound, AudioSet, HMDB51, UCF101
   * - ``fold-``
     - The ESC-50 folds held, their numbers run together; absent where
       all five are.
     - ``fold-1``, ``fold-1234``
     - ESC-50
   * - ``super-``
     - Number of supercategories.
     - ``super-2``
     - Natural-Sounds-165
   * - ``fpc-``
     - Files per category. DigiFace-1M72 and DigiFace-1M5 write it
       where an identity contributes fewer than its 72 or 5 images.
     - ``fpc-5``
     - ImageNet-1K, Food-101, ecoset, THINGS, ESC-50, FSD50K,
       AudioSet, VGGSound, DigiFace-1M72, DigiFace-1M5
   * - ``frac-``
     - The sample fraction, in whole percent. A fraction that is
       not a whole percent, such as 0.005, raises ``ValueError``.
     - ``frac-10pct``
     - AudioSet
   * - ``fps-``
     - Files per supercategory.
     - ``fps-5``
     - Natural-Sounds-165
   * - ``cpc-``
     - Clips per class.
     - ``cpc-2``
     - HMDB51, UCF101
   * - ``files-``
     - Total number of files across the set, written when no
       per-category count is set.
     - ``files-500``
     - ImageNet-1K
   * - ``feat``
     - The set includes the VGGish embeddings AudioSet publishes.
     - ``feat``
     - AudioSet
   * - ``stream``
     - The set was read in streaming mode.
     - ``stream``
     - ImageNet-1K, Food-101

A configuration that sets no entity yields ``ds-{dataset}`` alone, as
a download of all of ESC-50 does.

.. note::

   Only AudioSet writes a sample fraction into the name, and no
   built-in dataset writes a seed. Give sets that differ only in
   ``random_seed``, or in ``sample_fraction`` outside AudioSet, a
   ``data_dir`` each.

In the gallery,
:ref:`sphx_glr_auto_examples_audition_plot_esc50_folds.py` and
:ref:`sphx_glr_auto_examples_vision_plot_ecoset_gated.py` print the
name fragment a configuration writes, with ``to_suffix()``, before
anything is downloaded.

Set contents
------------

A set holds the stimuli, the events files describing them, and the
metadata files. Here is a DigiFace-1M72 set built without splits, as
:ref:`sphx_glr_auto_examples_vision_plot_digiface_basic.py` builds it:

.. code-block:: text

   ds-digiface1m72_subset-1_ids-3_fpc-5/
   ├── sourcedata/
   │   └── citation/                 # Methods-section text and BibTeX
   ├── stimuli/
   │   ├── id_000051/
   │   │   ├── 0.png
   │   │   ├── 1.png
   │   │   └── ...
   │   ├── id_000228/
   │   └── id_001309/
   ├── checksums.tsv                 # Size and SHA-256 of every file
   ├── dataset_description.json      # Metadata and construction record
   ├── events.json                   # Column descriptions
   ├── events.tsv                    # One row per stimulus (no splits requested)
   └── README                        # Dataset information

An ImageNet-1K set with two splits keeps one stimulus directory and one
events file per split, as
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_multisplit.py`
writes it:

.. code-block:: text

   ds-imagenet1k_split-train+validation_cat-3_fpc-3_stream/
   ├── sourcedata/
   │   └── citation/
   ├── stimuli/
   │   ├── train/
   │   │   ├── class_0000/
   │   │   ├── class_0001/
   │   │   └── class_0002/
   │   └── validation/
   │       ├── class_0000/
   │       ├── class_0001/
   │       └── class_0002/
   ├── checksums.tsv
   ├── dataset_description.json
   ├── events_train.json
   ├── events_train.tsv
   ├── events_validation.json
   ├── events_validation.tsv
   └── README

To print a set's layout in this form, call
``dataset_tree(dataset_dir)`` from ``dnndatasets.api``.

.. important::

   The events files are named after the unit a set is divided by. A set
   with splits has one ``events_<split>.tsv`` per split. THINGS, and a
   DigiFace set cut into no splits, write ``events.tsv``;
   Natural-Sounds-165, HMDB51 and UCF101 write ``events_all.tsv``;
   ESC-50 writes one per fold, ``events_fold-<n>.tsv``. AudioSet and
   VGGSound, whose publishers distribute labels and no audio, write no
   ``stimuli/`` and keep the published index under ``sourcedata/``.

Metadata files
--------------

dataset_description.json
^^^^^^^^^^^^^^^^^^^^^^^^

This file holds the dataset-level metadata and the record of how the
set was built. Below is the record written for the DigiFace-1M72 set
above. The author list and ``Configuration`` are shortened here; the
written ``Configuration`` holds every field of the subset
configuration.

.. code-block:: json

   {
     "Name": "digiface1m72",
     "Description": "DigiFace1M72: 72 images per identity, 10k identities",
     "GeneratedBy": [{
       "Name": "DNNDatasets",
       "Version": "0.1.dev423+ge08765767.d20261204",
       "CodeURL": "https://github.com/VCCN-lab/dnndatasets",
       "ConfigurationClass": "DigiFace1M72SubsetConfig",
       "Configuration": {"num_identities": 3,
                         "files_per_category": 5,
                         "random_seed": 42,
                         "digiface72_subsets": [1],
                         "selection_mode": "random"}
     }],
     "Created": "2026-12-04T10:12:28.210341",
     "License": "Research Use Only",
     "Authors": ["Bae, G.", "de La Gorce, M.", "...", "Shen, J."],
     "ReferencesAndLinks": ["https://microsoft.github.io/DigiFace1M/"],
     "HowToAcknowledge": "Bae et al. DigiFace-1M: 1 Million Digital Face Images for Face Recognition. WACV 2023",
     "SubsetInfo": {
       "RandomSeed": 42,
       "NumIdentities": 3,
       "FilesPerCategory": 5
     }
   }

``License`` and ``Authors`` are written where the dataset states them,
and ``SourceVersion`` for a source read from the Hugging Face Hub.
:doc:`provenance` explains ``SubsetInfo`` and ``GeneratedBy``. To read
the file back, call ``load_dataset_info(dataset_dir)``: it returns the
whole record under ``metadata`` and ``SubsetInfo`` under
``subset_info``.

.. _checksums-manifest:

checksums.tsv
^^^^^^^^^^^^^

The manifest has one row per file the set holds, with the file's size
in bytes and the SHA-256 of its contents. Paths are relative to the
set's root, so a set you copy or move elsewhere still verifies. The
manifest is written after everything else: it lists the record, the
events files, the README, the citation material and every stimulus,
but not itself. The first rows of the DigiFace-1M72 set above:

.. code-block:: text

   path                       bytes   sha256
   README                     783     9d3d8063...
   dataset_description.json   1396    df1cc2e4...
   events.json                880     9a05a034...
   events.tsv                 1227    7e07bcd0...

``verify_manifest`` compares a set against its manifest and names
each path that disagrees: ``missing`` where a listed file is gone from
the set, ``changed`` where its contents differ, and ``unlisted``
where the set holds a file the manifest does not name. An empty result
means the set is as it was written. ``read_manifest`` returns the rows,
keyed by path, with each file's ``size`` and ``sha256``.

To check a set and print any disagreements:

.. code-block:: python

   from dnndatasets.api import verify_manifest

   disagreements = verify_manifest('ds-digiface1m72_subset-1_ids-3_fpc-5')
   if disagreements:
       print(disagreements)

``verify_manifest`` raises for a set that carries no ``checksums.tsv``.

Events files
------------

The events files list every stimulus of a set, one row each: its
class, its split, its file and its place in the source. The loaders,
the comparison functions and an exclusion all read them, and they are
the authoritative list of a set's contents. Each ``.tsv`` has a
``.json`` sidecar of the same name describing its columns.

Events table
^^^^^^^^^^^^

The first rows of ``events_train.tsv`` in
``ds-food101_split-train_cat-3_fpc-5``, the set
:ref:`sphx_glr_auto_examples_vision_plot_food101_basic.py` writes:

.. list-table::
   :header-rows: 1

   * - identity_folder
     - label
     - category
     - split
     - identifier
     - image
     - database
     - stim_file
     - source_ref
   * - 058_ice_cream
     - 58
     - ice cream
     - train
     - 26327
     - 000000.jpg
     - Food-101
     - stimuli/train/058_ice_cream/000000.jpg
     - train:26327
   * - 058_ice_cream
     - 58
     - ice cream
     - train
     - 26602
     - 000001.jpg
     - Food-101
     - stimuli/train/058_ice_cream/000001.jpg
     - train:26602
   * - 076_pizza
     - 76
     - pizza
     - train
     - 7505
     - 000000.jpg
     - Food-101
     - stimuli/train/076_pizza/000000.jpg
     - train:7505
   * - 076_pizza
     - 76
     - pizza
     - train
     - 7570
     - 000001.jpg
     - Food-101
     - stimuli/train/076_pizza/000001.jpg
     - train:7570
   * - 095_sushi
     - 95
     - sushi
     - train
     - 67540
     - 000000.jpg
     - Food-101
     - stimuli/train/095_sushi/000000.jpg
     - train:67540

``label`` is the category's index among Food-101's 101 categories, and
``identifier`` the image's position in the published ``train`` split.
``source_ref`` repeats that position with the split's name. ``image``
numbers the images written to each category folder.

To read an events file as a ``pandas`` DataFrame, use ``load_events``:

.. code-block:: python

   from dnndatasets.api import load_events

   events = load_events('ds-food101_split-train_cat-3_fpc-5', split='train')
   print(events.groupby('category').size())
   # category
   # ice cream    5
   # pizza        5
   # sushi        5
   # dtype: int64

Column descriptions
^^^^^^^^^^^^^^^^^^^

The table below lists the columns of the image and video datasets.
``create_events_files`` writes them in this order: the class
information first, then the split, then the file. Columns a dataset
adds of its own follow, sorted by name; ``source_ref`` is one of them.
Each dataset writes only the columns that apply to it, listed under
`Dataset-specific columns`_.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Column
     - Meaning
   * - ``identity_folder``
     - The folder holding the stimulus under ``stimuli/``: the class,
       category or identity it belongs to.
   * - ``label``
     - Numeric label of the class.
   * - ``synset_id``
     - WordNet synset of the class (ImageNet-1K).
   * - ``category``
     - The stimulus's category, a human-readable name; every dataset
       writes it to this column. The sidecar's ``OriginalName`` says
       what the source dataset calls it.
   * - ``split``
     - The split the stimulus belongs to; ``n/a`` in a set cut into no
       splits.
   * - ``identifier``
     - The item's identifier in the source: its position in the
       published split, or the identity number.
   * - ``image``
     - Image filename within ``identity_folder``.
   * - ``database``
     - Name of the source dataset.
   * - ``stim_file``
     - Path to the stimulus file, relative to the set's root.
   * - ``source_ref``
     - Where the item is in the source, in the form the dataset's
       ``source_ref_form`` names (see :doc:`selection`).

Dataset-specific columns
^^^^^^^^^^^^^^^^^^^^^^^^

The table lists the columns each dataset writes, in their written
order, with the values that differ between datasets. The audio
datasets describe a clip by its file and its audio format, and the two
index datasets by a YouTube segment.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Dataset
     - Columns
     - Values
   * - ImageNet-1K
     - ``identity_folder``, ``label``, ``synset_id``, ``category``,
       ``split``, ``identifier``, ``image``, ``database``,
       ``stim_file``, ``source_ref``
     - ``identity_folder`` is ``class_<label>`` (``class_0000``),
       ``label`` the class index (0 to 999), and ``category`` the
       published class name (``tench, Tinca tinca``).
   * - Food-101
     - ``identity_folder``, ``label``, ``category``, ``split``,
       ``identifier``, ``image``, ``database``, ``stim_file``,
       ``source_ref``
     - ``identity_folder`` is ``<label>_<category>`` (``076_pizza``),
       ``label`` the category index (0 to 100), and ``category`` the
       category with underscores as spaces (``ice cream``).
   * - ecoset
     - ``identity_folder``, ``label``, ``category``, ``split``,
       ``image``, ``database``, ``stim_file``, ``source_ref``
     - ``identity_folder`` is ecoset's directory name (``0001_man``)
       and ``category`` that name without its number (``man``).
       ``label`` numbers the selected categories from 0, so a category's
       label depends on the selection.
   * - THINGS
     - ``identity_folder``, ``label``, ``category``, ``split``,
       ``image``, ``database``, ``stim_file``, ``source_ref``
     - ``identity_folder`` and ``category`` are the concept;
       ``split`` is ``n/a``.
   * - DigiFace-1M72
     - ``identity_folder``, ``label``, ``category``, ``split``,
       ``identifier``, ``image``, ``database``, ``stim_file``,
       ``source_ref``
     - ``identity_folder`` is ``id_<number>`` (``id_000051``), and
       ``label``, ``category`` and ``identifier`` are the identity
       number (``51``).
   * - DigiFace-1M5
     - ``identity_folder``, ``category``, ``split``, ``identifier``,
       ``image``, ``database``, ``stim_file``, ``source_ref``
     - ``identity_folder``, ``category`` and ``identifier`` are the
       identity number; there is no ``label`` column.
   * - ESC-50
     - ``stim_file``, ``category``, ``channels``, ``duration_s``,
       ``filename``, ``fold``, ``sample_rate``, ``source_ref``,
       ``stim_id``, ``target``
     - ``category`` is the class name (``brushing_teeth``), ``target``
       ESC-50's class index (0 to 49), and ``fold`` the published fold.
   * - FSD50K
     - ``split``, ``stim_file``, ``channels``, ``duration_s``,
       ``filename``, ``category``, ``sample_rate``, ``source_ref``,
       ``stim_id``
     - ``category`` holds every label of the clip, separated by ``;``.
       ``split`` holds the upstream ``train``/``val`` partition for a
       ``dev`` clip, and is empty for an ``eval`` clip.
   * - Natural-Sounds-165
     - ``stim_file``, ``channels``, ``duration_s``, ``filename``,
       ``sample_rate``, ``source_ref``, ``stim_id``, ``category``
     - ``category`` is the published category (``EngSpeech``).
   * - AudioSet
     - ``split``, ``category``, ``end_seconds``, ``label_ids``,
       ``source_ref``, ``start_seconds``, ``video_id``
     - ``category`` holds the class names and ``label_ids`` the
       ontology identifiers, each separated by ``;``. ``video_id`` is
       the YouTube identifier; no audio is written.
   * - VGGSound
     - ``split``, ``category``, ``end_seconds``, ``source_ref``,
       ``start_seconds``, ``target``, ``video_id``
     - ``category`` is the class name (``baby laughter``) and
       ``target`` its index (0 to 309). ``video_id`` is the YouTube
       identifier; no audio is written.
   * - HMDB51, UCF101
     - ``identity_folder``, ``label``, ``category``, ``split``,
       ``database``, ``stim_file``, ``clip``, ``source_ref``
     - ``identity_folder`` and ``category`` are the class directory
       of the archive (``Basketball``), ``label`` numbers the selected
       classes from 0, ``split`` is ``all`` and ``clip`` the clip's
       filename.

Every gallery example reads the events files it wrote, for
instance :ref:`sphx_glr_auto_examples_audition_plot_esc50_folds.py`
for ESC-50,
:ref:`sphx_glr_auto_examples_audition_plot_fsd50k_multilabel.py` for
the multi-label FSD50K and
:ref:`sphx_glr_auto_examples_audition_plot_vggsound_subset.py` for the
VGGSound index.
