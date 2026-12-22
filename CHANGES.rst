=======
Changes
=======
Unreleased
==========

Events files
------------

- Every dataset writes a stimulus's category to the ``category``
  column of its events files. The column was ``class_name`` in
  ImageNet-1K, Food-101, ecoset, THINGS, HMDB51 and UCF101, ``labels``
  in FSD50K and ``supercategory`` in Natural-Sounds-165; DigiFace-1M5
  and DigiFace-1M72 gain it, holding the identity. The events sidecar describes the column
  and records what the source calls the category as ``OriginalName``,
  which each downloader states as ``category_original_name``
- ``create_events_files`` takes ``category_original_name`` and refuses
  a row naming no category; several categories of one stimulus are
  separated by ``events.CATEGORY_SEPARATOR``
- A merged set carries the ``category`` of its source rows, and a
  merge refuses a source whose events file has no ``category``
  column before copying any stimulus

Reading a set
-------------

- ``set_categories(dataset_dir)`` reports the categories a set holds,
  each with the directory its stimuli are in below ``stimuli/`` and
  their number, read from the ``category`` column of the events files;
  a set without that column is refused. In VGGSound and AudioSet,
  which hold segment references and no stimulus files, each segment
  is counted by its ``source_ref`` under an empty directory

Naming
------

- The ``cat-`` part of a set name is the number of categories the set
  keeps, ``cat-2`` for two listed categories as for ``num_categories=2``;
  the listed categories are recorded in ``dataset_description.json``
  and the events files. ``parse_dataset_name`` and
  ``get_dataset_summary`` read it as ``num_categories``, and a ``cat-``
  part that is not a whole number is a structural problem

Command-line interface
----------------------

- ``download ecoset --password-file PATH`` reads the archive password
  from a file and sets ``DownloadConfig.password``; a final line break
  is not part of the password, and an empty file is refused. Other
  datasets refuse the flag

Citation System
---------------

- The LaTeX methods paragraph cites the source once, with ``\citep``
  in the sentence naming it, and closes the dataset description with
  a full stop
- The methods paragraph counts and names categories given as a list
  (up to 20; a longer list is referred to ``SubsetInfo``), and states
  the seed the items were drawn under, or that they were read in the
  source's order, as the set's ``dataset_description.json`` records it
- Split ratios such as 2/3 and 1/3 are written as fractions
- The BibTeX entry for ImageNet-1K names all twelve authors and gives
  volume, issue, pages and DOI

Version 0.1.0
=============

Command-line interface
----------------------

- A command that fails now prints one line to standard error and exits
  with status 1, composed in one place for all six commands.
  ``DNNDATASETS_TRACEBACK`` gives the full traceback, for a bug report
- ``inspect`` no longer carries on with a partial report when it cannot
  read the split it was asked about
- ``download`` refuses a flag the named dataset does not read, naming
  the flags it does read, and a count flag below one
- ``download`` refuses a directory holding an incomplete set, the start
  of a download that did not finish, unless ``--force`` is given
- ``--auth-token`` sets ``DownloadConfig.auth_token`` for ImageNet-1K;
  every other dataset refuses it, and the token is never printed.
  ``HF_TOKEN`` keeps the token out of the shell history and the
  process list
- ``--files-per-identity`` sets ``files_per_category`` for
  DigiFace-1M5, at most 5
- ``--random-seed`` is unset by default; a dataset that reads a seed
  receives 42 when it is not given
- ``dnndatasets download digiface1m5`` takes identities in order and
  refuses ``--random-seed``

Directory Names
---------------

- ImageNet-1K and Food-101 write each split in full, joined with ``+``
  in the order requested: ``split-train+validation``
- ecoset, FSD50K, VGGSound and AudioSet join their splits with ``+``
  in the order requested: FSD50K ``["eval", "dev"]`` gives
  ``split-eval+dev``
- AudioSet names the requested classes in ``cat-`` and
  ``sample_fraction`` in ``frac-``; the region is not named, since
  Google serves the same corpus from each region
- DigiFace-1M72 and DigiFace-1M5 sets requested with splits carry
  ``split-<names>``, one split included: ``split-train``
- ImageNet-1K and Food-101 name the semantic groups a set drew from in
  ``group-``, sorted and joined with ``+``: ``group-birds+fish``
- DigiFace sets taking fewer than all images of an identity carry
  ``fpc-<n>``; a DigiFace-1M5 part of a subset reads ``subset-500of2``
- ``_stream`` is part of the name before a download starts: the name
  resolves the retrieval mode as the download does
- ESC-50 names listed categories in ``cat-``, the first three with
  letters and digits only and the rest counted:
  ``cat-dog+rain+brushingteeth+1more``
- A DigiFace-1M72 request naming no archive, or more archives than
  its identities need, is named by the archives its selection draws
  from before the download starts, so ``download`` looks for the set
  where it is written: ``get_digiface1m72_config()`` gives
  ``ds-digiface1m72_subset-1_ids-2000``. A downloader chooses its
  archives and identities once, at the first call that needs them
- ``frac-`` names the fraction in whole percent, rounded:
  ``sample_fraction=0.29`` gives ``frac-29pct``, where it gave
  ``frac-28pct``
- A set written under an earlier name is not found under its new one

Refused Requests
----------------

Requests that were ignored or met with something else now raise.

- A count below one, or above what the source holds, raises
  ``ValueError``
- A subset configuration field the dataset does not read raises
  ``TypeError``
- Natural-Sounds-165 refuses any explicit ``random_seed`` or
  ``--random-seed``, since its clips are taken in a fixed order
- ``NaturalSounds165SubsetConfig`` refuses ``categories`` and
  ``files_per_category``, naming ``supercategories`` and
  ``files_per_supercategory``; a generic ``SubsetConfig`` is still
  read with them renamed
- FSD50K refuses ``categories``; it selects classes by
  ``num_categories``
- A ``sample_fraction`` that is not a whole percent, such as 0.005 or
  0.125, raises ``ValueError`` where the name writes ``frac-``,
  before anything is fetched
- DigiFace-1M72 refuses ``files_per_category`` above 72 before any
  archive is fetched
- DigiFace-1M5 refuses several ``splits`` without ``split_ratios``
  before any archive is fetched
- DigiFace-1M72 refuses several ``splits`` without ``split_ratios``
  before any archive is chosen or fetched
- ImageNet-1K and Food-101 refuse a listed category that the
  ``exclude_existing_dataset`` set holds, naming it
- Food-101 takes a listed selection as listed beside
  ``exclude_existing_dataset``; it was padded with other categories

Download Fixes
--------------

- FSD50K with ``num_categories`` counts ``files_per_category`` against
  the kept classes only, and checks only those for a shortfall
- AudioSet sets quotas only for the classes in ``categories``; a class
  that only co-occurs with them is neither capped nor checked
- DigiFace-1M72 draws identities under the configuration's
  ``selection_mode`` and ``random_seed``, and fetches the archives
  holding the identities drawn
- Both DigiFace releases default ``random_seed`` to 42, so a request
  repeats its draw of archives, identities and splits
- DigiFace-1M5 reads ``files_per_category``, at most 5, taking the
  first images the archive holds of each identity
- AudioSet and VGGSound remove the ``_fetched/`` copy of the index once
  it is written under ``sourcedata/``
- DigiFace and VGGSound show a progress bar only when ``show_progress``
  asks for one
- ImageNet-1K declares its Hugging Face agreement as an
  ``AccessRequirement``, and passes ``auth_token`` to each
  ``load_dataset`` call and to the Hub request that resolves the source
  revision
- ``get_digiface1m72_config()`` defaults ``subsets`` to ``None``: a
  count of 2,000 or fewer is taken from one archive, chosen by
  ``selection_mode`` and ``random_seed``, and a larger count from the
  fewest archives that hold it. DigiFace-1M72 reports ``size_gb`` as
  14.7 and DigiFace-1M5 as 10.2
- DigiFace-1M5 ``download()`` checks for an existing set before any
  archive is fetched
- ImageNet-1K and Food-101 draw categories with a generator of their
  own, leaving the global ``random`` state as it was; a seed gives the
  same categories as before
- ESC-50 reports its five folds as predefined splits, ``fold-1`` to
  ``fold-5``, in the overview and in ``dnndatasets info esc50``; its
  directory names are unchanged
- HMDB51 and UCF101 read a generic ``categories`` and
  ``files_per_category`` as ``classes`` and ``clips_per_class``, and
  their ``dataset_description.json`` no longer repeats ``Categories``
  and ``FilesPerCategory``

Reading and Checking Sets
-------------------------

- ``count_stimuli`` and the readers of events files, among them
  ``exclude_items_from`` and ``find_near_duplicates``, read the
  ``events.tsv`` of a set written without splits
- ``verify()`` accepts a set holding ``events.tsv``
- ``is_complete()`` reports whether the dataset directory holds a
  complete set
- ``compare_manifests`` lists the paths two manifests disagree on, by
  SHA-256 or by being listed in one only
- ``dnndatasets.events.events_files`` lists a set's events files,
  ``events_<split>.tsv`` and ``events.tsv``

Dependencies
------------

- ``psutil`` is in the ``version-control`` and ``docs`` extras;
  DataLad reads process information through it
- ``imagehash`` is in the ``docs`` extra, for the near-duplicate
  example

Audition Datasets
-----------------

**AudioSet**

- Added an AudioSet downloader for the index Google publish: a segment
  CSV per split, the 527-class vocabulary, and the ontology. Each row
  names a YouTube identifier, the start and end second of a ten-second
  segment, and every class present in it
- Multi-label: 20,371 ``eval`` segments carry 51,804 labellings, up to
  eleven on one segment. Capping with ``files_per_category`` counts a
  segment against every class it carries, and a segment kept for one
  class keeps its whole label set
- ``include_features`` also fetches the published 128-dimensional
  VGGish embeddings, 2.4 GB of TensorFlow records at one frame per
  second. Reading them needs the ``tensorflow`` extra, and asking
  without it raises and names the extra
- Two licences, recorded separately: CC BY 4.0 for the segments,
  vocabulary and embeddings, CC BY-SA 4.0 for the ontology. Neither
  covers the audio, which belongs to the uploaders
- No audio is published, so a download writes no ``stimuli/``. The
  index lands under ``sourcedata/audioset/`` with its licences and a
  record of where and when it was retrieved
- Available from ``dnndatasets.api`` and as
  ``dnndatasets download audioset``, with ``--splits``,
  ``--n-per-category`` and ``--include-features``
- Honours ``sample_fraction``: the index is read whole before anything
  is selected, so a class's size is known before choosing. The share
  is of the segments carrying a label once the other filters have been
  applied, and a segment kept for one label counts towards the share
  of each of its others

**VGGSound**

- Added a VGGSound downloader for the index its authors publish:
  ``vggsound.csv``, 199,467 rows over 310 audio event classes in the
  official ``train`` and ``test`` splits. The rows span 161,810
  distinct videos, so a row is named by its identifier together with
  its start second
- No audio is published, so a download writes no ``stimuli/``. The
  index lands under ``sourcedata/vggsound/`` with its licence and a
  record of where and when it was retrieved
- Subsetting by ``splits``, ``num_categories`` and
  ``files_per_category`` via ``VggsoundSubsetConfig``
- Honours ``sample_fraction``, taking a share of each class. The share
  is of the rows the selection would otherwise keep, so the split
  filter applies first
- Available from ``dnndatasets.api`` and as
  ``dnndatasets download vggsound``, with ``--splits``,
  ``--n-categories`` and ``--n-per-category``
- Corrected two pieces of metadata that described a third-party
  mirror: ``num_samples`` read 199,094, the
  mirror's row count, against the published 199,467; and the licence
  read ``CC BY 4.0`` flat, which covers the annotations while the clip
  copyright stays with the original owners of the videos. See
  `Datasets downloaded before these fixes`_
- Audio retrieval from the mirror is removed: the downloader fetches
  ``vggsound.csv`` from the authors' repository and writes it under
  ``sourcedata/vggsound/`` with its licence and provenance; no clips
  are streamed

**ESC-50**

- Added an ESC-50 downloader: 2,000 five-second environmental
  recordings across 50 balanced categories (CC BY-NC-SA 4.0, ~0.6 GB)
- Subsetting by ``folds``, ``num_categories`` and
  ``files_per_category``, so the five predefined cross-validation folds
  can be selected individually

**Natural-Sounds-165**

- Added a Natural-Sounds-165 downloader: the 165 stimulus clips used in
  human auditory fMRI experiments, grouped into 11 supercategories
  (~0.05 GB, research use under the McDermott lab terms)
- Subsetting by ``supercategories`` and ``files_per_supercategory``

**FSD50K**

- Added an FSD50K downloader: 51,197 Freesound clips, 108.3 hours, 200
  AudioSet-ontology classes, in the official ``dev`` and ``eval`` splits
- Multi-label: clips carry one or more labels, written to the events
  files separated by ``;``
- Audio and ground truth come from the Zenodo record, which carries the
  sound-event annotations
- The ``dev`` audio ships as a split archive and is merged with
  ``zip -s 0``, so the ``zip`` command-line tool is required
- Subsetting by ``splits``, ``num_categories`` and ``files_per_category``;
  a kept clip retains its full label set
- Available from ``dnndatasets.api`` and as ``dnndatasets download fsd50k``,
  with ``--splits``, ``--n-categories`` and ``--n-per-category``

Download Integrity
------------------

**Atomic Downloads**

- Transfers write to a scratch file and are promoted to the target path
  only once complete, so an interrupted download no longer leaves a
  truncated file that a later run treats as a finished copy
- The written size is checked against the advertised ``content-length``

**Checksum Verification**

- ``download_file_with_progress`` accepts ``expected_hash`` and
  ``hash_algorithm``; a mismatch discards the transfer
- FSD50K verifies the ground truth archive and all eight audio parts
  against the MD5 sums published on its Zenodo record
- ``DownloadConfig.verify_integrity`` now takes effect for FSD50K; the
  remaining datasets accept the flag but do not yet supply checksums

**Error Reporting**

- Local failures such as a permission or disk error propagate; they are
  no longer reported as an unreachable server

Video Datasets
--------------

**HMDB51**

- Added an HMDB51 downloader: 6,766 clips of 51 human actions collected
  from films and public video archives (~2.1 GB, research use under the
  HMDB51 terms)
- Subsetting by ``classes`` or ``num_classes`` and
  ``clips_per_class``, reproducible through ``random_seed``

**UCF101**

- Added a UCF101 downloader: 13,320 clips of 101 human actions
  collected from YouTube (~7.0 GB, research use under the UCF101 terms)
- Same subsetting as HMDB51

**Shared retrieval**

- Both are published as a single zip of AVI clips in one directory per
  class, read by byte range, so selecting a few classes transfers only
  their clips of the 2.1 GB or 7.0 GB archive
- ``RemoteZip`` now reads deflated entries as well as stored ones,
  which is what makes that possible: both archives mix the two methods
- Each is retrieved from a zip mirror on the Hugging Face Hub
- The official train/test splits of either dataset are published
  separately and are not retrieved, so a set is written as one split

Vision Datasets
---------------

**DigiFace-1M**

- Added downloaders for both DigiFace-1M releases of synthetic faces,
  distributed for research use
- ``digiface1m72``: 720,000 images across 10,000 identities at 72 images
  each (about 15 GB in five archives), with subsetting by
  ``digiface72_subsets``, ``selection_mode`` and ``split_ratios``
- ``digiface1m5``: 499,995 images across 99,999 identities at 5 images
  each (about 10 GB in three archives), with subsetting by
  ``digiface5_subsets``, ``files_per_category`` and ``split_ratios``
- Being synthetic, neither carries the consent questions that attach to
  scraped face corpora

**THINGS**

- Added a ``things`` downloader for the THINGS object concept and image
  database: 1,854 concepts chosen for concreteness and nameability,
  the stimulus set behind the THINGS-fMRI, THINGS-MEG and THINGS-EEG
  recordings
- ``edition`` chooses between the two image sets the repository
  publishes. ``"cc0"``, the default, is THINGSplus: one CC0 image per
  concept, 1,854 in all, which may be redistributed. ``"full"`` is
  26,107 images whose copyright belongs to their owners, released for
  research and educational use only
- The ``full`` edition needs the archive password, which is how its
  licence is accepted, so it is supplied through
  ``DownloadConfig(password=...)`` and is not carried in the package;
  a download without it refuses before the archive is contacted
- Images of the ``full`` edition are written byte for byte, since its
  licence does not permit modification, and
  building a set from it warns that the set may not be redistributed
- Both archives are read over HTTP byte ranges, so a subset transfers
  only the images it selects

**ecoset**

- Added an ecoset downloader: 1.5 million images over 565 basic-level
  categories reflecting the objects people name and encounter, in the
  published ``train``, ``val`` and ``test`` splits
  (CC BY-NC-SA 2.0, ~154 GB)
- Released under a licence that must be read and accepted before the
  archive password is issued, so the download takes two steps: accept
  the terms at https://codeocean.com/capsule/9570390 and pass the
  password in ``DownloadConfig``. No password ships with the package,
  and a download without one refuses before contacting the archive
- The archive is a single zip of 1,503,109 stored entries with no
  per-category download, so the downloader reads its directory once and
  then only the byte ranges of the entries selected; ten categories
  transfer roughly ten categories of the 154 GB archive
- Subsetting by ``splits``, ``categories`` or ``num_categories``, and
  ``files_per_category``, reproducible through ``random_seed``

Dataset Diagnostics
-------------------

**Descriptive Diagnostics**

- Added ``dnndatasets.diagnostics``: image statistics (resolution, file
  size, Laplacian-variance sharpness), per-class population counts, and
  filters over both
- ``run_diagnostics`` and ``compare_datasets`` orchestrate these across
  one or two downloaded datasets; ``plot_comparison`` and the per-panel
  plotters render the results
- Scope is limited to describing the data as downloaded. Model-side work
  such as embeddings and representational comparison lives in clipness,
  which consumes datasets downloaded here

Download Access
---------------

**Two-Step Access for Gated Datasets**

- ``dnndatasets.access`` adds ``AccessRequirement``, which a dataset's
  ``DatasetInfo`` sets to declare that it is released under an
  agreement, recording which ``DownloadConfig`` field carries the
  credential and where the terms are accepted
- The requirement records the field name and the terms URL; the
  credential is read from ``DownloadConfig`` when the download runs
- ``DownloadConfig`` no longer renders ``auth_token``, ``username`` or
  ``password`` in its repr, which reaches logs, tracebacks and
  debuggers; all three stay readable as attributes

**Reading Large Remote Archives**

- ``dnndatasets.remote_zip`` reads selected entries from a ZIP over HTTP
  range requests, for datasets published as one very large archive with
  no per-category download

Events File Improvements
-------------------------

**Class-Sorted Events Files**

- All events files are now sorted by class/identity (identity_folder)
- Events are sorted the same way across all datasets (ImageNet-1K, Food-101, DigiFace-1M)

**Standardized Column Ordering**

- Implemented priority column ordering with class information first
- Standard order: identity_folder, label, synset_id, class_name, split, identifier, image, database, stim_file
- The same order across all datasets

**Food-101 Enhancements**

- Added ``class_name`` column to Food-101 events files with human-readable names
- Example: the source's "apple_pie" becomes "apple pie", and
  "beef_carpaccio" becomes "beef carpaccio"

Citation System
---------------

**Auto-Generated Citation Files**

- Every download now automatically generates citation files in ``sourcedata/citation/``
- Three formats provided:
  
  - ``boilerplate.txt``: Plain text for manuscripts
  - ``boilerplate.tex``: LaTeX formatted for papers
  - ``citation.bib``: BibTeX entry for references

**Configuration Details Included**

- Citations include the dataset configuration
- Documents splits used, number of categories, files per category
- Records category selection method (random/sequential)
- Includes semantic category groups when used
- Notes any excluded categories

**Citation Text**

- Citations are formatted as Methods-section text
- References to the original dataset papers

Bug Fixes
---------

**Food-101 Category Selection**

- ``categories`` was documented and used to name the dataset
  directory, but never read when selecting: naming three categories
  downloaded the first ten alphabetically into a directory named
  ``cat-3``. It now selects, taking names or identifiers
- ``split``, inherited from ``SubsetConfig``, was ignored, so
  ``split="train"`` downloaded both splits
- A split Food-101 does not publish was forwarded to Hugging Face and
  failed there; it is now refused before the download starts
- An unknown category name was skipped with a printed warning, making
  a typo produce a smaller dataset with no error

**Food-101 Class Names**

- The shipped class names held 102 entries: ``cobb_salad`` and
  ``coffee``, which are not Food-101 classes, and no ``crab_cakes``,
  which is. Every identifier from 26 onwards was one or two places off
- These names are used when ``streaming=True`` and whenever the
  Hugging Face metadata cannot be loaded, so a named selection fetched
  the wrong classes: ``pizza`` resolved to ``pork_chop``, ``sushi`` to
  ``tacos``, ``ice_cream`` to ``lasagna``

**Food-101 Semantic Groups**

- The groups named 40 classes Food-101 does not publish, across 13 of
  16 groups. ``vegetables`` named eight, none of which exist, so
  selecting it downloaded nothing; ``fruits`` advertised nine and
  delivered two
- Groups now name published classes only. ``fruits`` is removed, since
  Food-101 has no fruit class, and ``vegetables`` is rebuilt from the
  vegetable and legume dishes that exist. An unknown group raises

**Food-101 Download Speed**

- The bulk download filtered on the whole row, so every image in the
  split was decoded to read its label. Filtering on the label column
  leaves the images untouched: a fifteen-image download that spent 96
  seconds in the filter now spends no measurable time there

**ImageNet-1K Category Selection**

- ``categories`` was compared against integer labels unresolved, so
  names matched no sample. An empty selection then read as "no
  filter", so naming two classes downloaded every class up to
  ``files_per_category``: up to 50,000 images at the default
- Selections are now resolved to identifiers, and one that resolves to
  nothing raises
- ``get_category_names`` requested the dataset with
  ``trust_remote_code``, which ``datasets`` 4 does not accept, so it
  always fell back to ``class_000``-``class_999`` placeholders. Names
  are read from ``features["label"]`` on the streaming handle, and a
  hub failure is reported

**ImageNet-1K WordNet Synsets**

- Every ``synset_id`` written into a dataset was fabricated as ``n``
  followed by the zero-padded label, in a column described as the
  WordNet synset: ``golden retriever`` was recorded as ``n00000207``
  where ILSVRC-2012 says ``n02099601``. The values were well formed,
  so joining them against WordNet gave wrong answers without raising
- Synsets now come from ``classes.py`` in the ``ILSVRC/imagenet-1k``
  repository the images come from, and categories can be selected by
  synset

**ImageNet-1K Semantic Groups**

- The groups were blocks of consecutive identifiers: ``mammals`` was
  0-124, holding a tench, a rock python and a crayfish; ``fish``
  included the ostrich; ``vehicles`` began at an academic gown
- Groups are now derived from each category's WordNet hypernym
  closure, with the anchor synset recorded per group. An unknown group
  raises. Deriving ``animals`` gives 0-397, its previous range
- The anchors are strict: ``buildings`` is ``building.n.01`` and
  excludes other structures, and ``plants`` excludes fungi, which
  leaves it at two categories

**FSD50K and ecoset Verification**

- ``verify()`` looked for ``*_events.tsv`` while events files are
  written as ``events_<split>.tsv``, so it reported every dataset as
  incomplete, including complete ones

**Food-101 Dataset Naming**

- Fixed bug where category count was incorrectly reported as ``cat-10`` for full dataset
- Now correctly shows ``cat-101`` when all categories are downloaded
- Fixed by adding category_ids check to default configuration logic

**Food-101 Test Split**

- Fixed bug where ``events_test.tsv`` file was not generated
- Issue was caused by return statement inside the split loop
- Test split events are now properly created alongside train events

**Empty Citation Files**

- Replaced stub implementation with full citation generator
- Citation files are no longer empty templates
- Include all relevant configuration and reference information

Datasets downloaded before these fixes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Five of the fixes above change data written to disk. A dataset
produced before them is not repaired by upgrading; it has to be
downloaded again, or its events files read with these caveats.

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Dataset
     - Affected data
     - Recognition
   * - ImageNet-1K
     - Every ``synset_id`` is fabricated
     - ``synset_id`` equals ``n`` followed by the zero-padded
       ``label``: category 207 reads ``n00000207`` where ILSVRC-2012
       has ``n02099601``
   * - ImageNet-1K
     - Categories selected by semantic group are not the group
     - The group's categories are an identifier range, so a
       ``mammals`` subset holds low identifiers such as 0-124
   * - Food-101
     - Categories named in ``categories`` are not the ones fetched
     - ``identity_folder`` names the first ten categories
       alphabetically, while the directory name says ``cat-3``
   * - Food-101
     - Categories named while streaming are off by one or two
     - The class written for an image is one or two positions after
       the class requested, for anything from ``crab_cakes`` onwards
   * - VGGSound
     - The recorded licence does not cover the audio on disk
     - ``dataset_description.json`` reads ``CC BY 4.0`` with no
       qualification, and the set holds clips under ``stimuli/``
       and no index under ``sourcedata/vggsound/``

The loader reads a set's ``events.tsv`` as split ``'all'`` and no
longer as ``'train'``. A DigiFace set built without splits, which
holds only ``events.tsv``, is loaded with ``split='all'``.

Documentation Updates
---------------------

- Updated README.md with events file structure and citation information
- Enhanced usage.rst with detailed events file column descriptions
- Updated Food-101 documentation to highlight class_name column
- Updated ImageNet-1K documentation with events structure details
- Enhanced example scripts to mention new features
- Added citation usage examples
- The documentation page on dataset corrections is folded into this
  changelog, under `Datasets downloaded before these fixes`_

BIDS-Inspired Layout
--------------------

- Standardized metadata in ``dataset_description.json``
- The same column order across all datasets
- JSON sidecar files describe the events columns
- The layout follows BIDS conventions without being a BIDS dataset