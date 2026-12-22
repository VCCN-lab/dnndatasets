.. _api_ref:

.. currentmodule:: dnndatasets

API reference
=============

This page documents the modules, classes and functions of dnndatasets.
In your own code, import public names from :mod:`dnndatasets.api`.

.. contents:: **List of modules**
   :local:

.. _ref_public:

:mod:`dnndatasets.api` - Public names
-------------------------------------

.. py:module:: dnndatasets.api

You import the names below from :mod:`dnndatasets.api`, for example
``from dnndatasets.api import load_events``. Each name links to a
page with its full signature and parameters.

.. currentmodule:: dnndatasets.api

Downloaders and subset configurations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each dataset has a downloader and a subset configuration that selects
the part of the dataset a set holds.

**Images**

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   ImageNet1KDownloader
   ImageNet1KSubsetConfig
   Food101Downloader
   Food101SubsetConfig
   EcosetDownloader
   EcosetSubsetConfig
   ThingsDownloader
   ThingsSubsetConfig
   DigiFace1M72Downloader
   DigiFace1M72SubsetConfig
   DigiFace1M5Downloader
   DigiFace1M5SubsetConfig

**Sounds**

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   Esc50Downloader
   Esc50SubsetConfig
   Fsd50kDownloader
   Fsd50kSubsetConfig
   NaturalSounds165Downloader
   NaturalSounds165SubsetConfig
   AudioSetDownloader
   AudioSetSubsetConfig
   VggsoundDownloader
   VggsoundSubsetConfig

**Videos**

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   Hmdb51Downloader
   Hmdb51SubsetConfig
   Ucf101Downloader
   Ucf101SubsetConfig

Configuration helpers
~~~~~~~~~~~~~~~~~~~~~

These functions return a complete ``DownloadConfig`` from keyword
arguments.

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   get_imagenet1k_config
   get_imagenet1k_wordnet_config
   get_food101_config
   get_digiface1m72_config

Configuration and base classes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   DownloadConfig
   SubsetConfig
   DatasetInfo
   BaseDatasetDownloader
   BaseDatasetInfo

Registry
~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   create_dataset_downloader
   list_available_datasets
   print_available_datasets
   get_dataset_info
   get_all_dataset_info
   register_dataset
   subset_config_class
   build_subset_config
   UnknownDatasetError

Category search across datasets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   search_categories
   print_category_search_results
   CategoryMatch
   MultiDatasetDownloader

Reading a set
~~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   load_dataset_info
   load_events
   set_categories
   dataset_tree
   DNNDatasetLoader
   DNNDatasetInfo
   create_pytorch_dataloader
   create_tensorflow_dataset

Manifests
~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   read_manifest
   verify_manifest
   compare_manifests

Citations
~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   generate_dataset_boilerplate
   generate_boilerplate_from_download
   save_citation_boilerplate_on_download

Stimulus set comparison
~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   describe_stimulus_set
   compare_stimulus_sets
   stimulus_features
   plot_stimulus_comparison
   plot_raincloud_panel

Image diagnostics
~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   run_diagnostics
   compare_datasets
   plot_comparison
   DatasetDiagnostics
   DatasetComparison
   compute_image_stats
   laplacian_variance
   compute_class_populations
   compute_pool_populations

Filters
~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   filter_images_by_quality
   filter_classes_by_population
   match_datasets_by_property
   FilterResult

Shared items
~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   find_near_duplicates
   near_duplicates
   identical_items

Download utilities
~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   download_file_with_progress
   extract_archive
   format_bytes
   get_download_cache_dir
   verify_file_integrity

.. currentmodule:: dnndatasets

Access errors
~~~~~~~~~~~~~

A download from a dataset that needs a credential raises this error
when the credential is missing. You import it from
``dnndatasets.access``.

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   ~access.DatasetAccessError

Dataset module helpers
~~~~~~~~~~~~~~~~~~~~~~

These functions read the index files AudioSet and VGGSound publish,
and check whether a dataset is released under an agreement. You
import each from the module in its full name, for example
``from dnndatasets.audition.vggsound import parse_vggsound_csv``.

.. autosummary::
   :toctree: gen_modules/
   :nosignatures:

   ~audition.audioset.parse_segments_csv
   ~audition.audioset.parse_class_labels
   ~audition.audioset.published_segment_count
   ~audition.vggsound.parse_vggsound_csv
   ~access.requires_agreement

.. _ref_base:

:mod:`dnndatasets.base` - Base classes and configuration
---------------------------------------------------------
.. automodule:: dnndatasets.base
   :noindex:

BaseDatasetInfo
~~~~~~~~~~~~~~~

Base class for dataset metadata, directory naming and BIDS
utilities. Every dataset downloader inherits from it, through
``BaseDatasetDownloader``, and adds its own download logic.

It provides:

- **Metadata**: the dataset's ``DatasetInfo``, from the ``info``
  property.
- **BIDS-like naming**: the directory name of the configured
  selection, from ``get_dataset_dir()``.
- **Split awareness**: the split enters the directory name of a
  dataset with predefined splits.
- **Per-dataset retrieval**: each downloader implements its own
  ``download()``.

.. autoclass:: dnndatasets.base.BaseDatasetInfo
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

DatasetInfo
~~~~~~~~~~~

Dataclass holding the metadata the package records about a dataset.

.. autoclass:: dnndatasets.base.DatasetInfo
   :no-index:
   :show-inheritance:

SubsetConfig
~~~~~~~~~~~~

Base configuration for the part of a dataset a set holds, such as the
first N samples or a list of categories. Each dataset has its own
subclass.

.. autoclass:: dnndatasets.base.SubsetConfig
   :no-index:
   :show-inheritance:

DownloadConfig
~~~~~~~~~~~~~~

Settings for a download: the data directory, BIDS-like naming, and
download behavior.

.. autoclass:: dnndatasets.base.DownloadConfig
   :no-index:
   :show-inheritance:

.. _ref_naming:

:mod:`dnndatasets.naming` - BIDS-like naming utilities
-------------------------------------------------------
.. automodule:: dnndatasets.naming
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:

Naming functions
~~~~~~~~~~~~~~~~

.. autofunction:: dnndatasets.naming.create_dataset_name
.. autofunction:: dnndatasets.naming.parse_dataset_name
.. autofunction:: dnndatasets.naming.validate_dataset_name
.. autofunction:: dnndatasets.naming.get_dataset_summary
.. autofunction:: dnndatasets.naming.list_dataset_variants

.. _ref_bids:

:mod:`dnndatasets.bids` - BIDS structure utilities
---------------------------------------------------
.. automodule:: dnndatasets.bids
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:

BIDS functions
~~~~~~~~~~~~~~

.. autofunction:: dnndatasets.bids.create_bids_structure
.. autofunction:: dnndatasets.bids.create_dataset_description
.. autofunction:: dnndatasets.bids.write_dataset_description
.. autofunction:: dnndatasets.bids.create_events_files
.. autofunction:: dnndatasets.bids.create_participants_file
.. autofunction:: dnndatasets.bids.create_readme
.. autofunction:: dnndatasets.bids.validate_bids_structure
.. autofunction:: dnndatasets.bids.get_bids_summary

.. _ref_registry:

:mod:`dnndatasets.registry` - Dataset registry system
------------------------------------------------------
.. automodule:: dnndatasets.registry
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:

Functions to register datasets and find them by name. The registry
starts empty: ``dnndatasets.builtin.register_builtin_datasets()``
registers the shipped datasets. Looking up a name that is not
registered raises ``UnknownDatasetError``.

.. autofunction:: dnndatasets.registry.register_dataset

.. autofunction:: dnndatasets.registry.list_available_datasets

.. autofunction:: dnndatasets.registry.create_dataset_downloader

.. autofunction:: dnndatasets.registry.print_available_datasets

.. _ref_downloaders:


Dataset downloaders
-------------------

Each dataset has a module of its own, holding its downloader and its
subset configuration. ``dnndatasets.vision.api``,
``dnndatasets.audition.api`` and ``dnndatasets.video.api`` collect the
public names of each modality, and :mod:`dnndatasets.api` re-exports
all of them. The page linked for each dataset describes its options.

.. list-table::
   :header-rows: 1
   :widths: 34 46 20

   * - Module
     - Public names
     - Page
   * - ``dnndatasets.vision.imagenet1k``
     - ``ImageNet1KDownloader``, ``ImageNet1KSubsetConfig``,
       ``get_imagenet1k_config``, ``get_imagenet1k_wordnet_config``
     - :doc:`datasets/vision/imagenet1k`
   * - ``dnndatasets.vision.food101``
     - ``Food101Downloader``, ``Food101SubsetConfig``,
       ``get_food101_config``
     - :doc:`datasets/vision/food101`
   * - ``dnndatasets.vision.digiface1m72``
     - ``DigiFace1M72Downloader``, ``DigiFace1M72SubsetConfig``,
       ``get_digiface1m72_config``
     - :doc:`datasets/vision/digiface1m72`
   * - ``dnndatasets.vision.digiface1m5``
     - ``DigiFace1M5Downloader``, ``DigiFace1M5SubsetConfig``
     - :doc:`datasets/vision/digiface1m5`
   * - ``dnndatasets.vision.ecoset``
     - ``EcosetDownloader``, ``EcosetSubsetConfig``
     - :doc:`datasets/vision/ecoset`
   * - ``dnndatasets.vision.things``
     - ``ThingsDownloader``, ``ThingsSubsetConfig``
     - :doc:`datasets/vision/things`
   * - ``dnndatasets.audition.esc50``
     - ``Esc50Downloader``, ``Esc50SubsetConfig``
     - :doc:`datasets/audition/esc50`
   * - ``dnndatasets.audition.fsd50k``
     - ``Fsd50kDownloader``, ``Fsd50kSubsetConfig``
     - :doc:`datasets/audition/fsd50k`
   * - ``dnndatasets.audition.natural_sounds_165``
     - ``NaturalSounds165Downloader``, ``NaturalSounds165SubsetConfig``
     - :doc:`datasets/audition/natural_sounds_165`
   * - ``dnndatasets.audition.audioset``
     - ``AudioSetDownloader``, ``AudioSetSubsetConfig``
     - :doc:`datasets/audition/audioset`
   * - ``dnndatasets.audition.vggsound``
     - ``VggsoundDownloader``, ``VggsoundSubsetConfig``
     - :doc:`datasets/audition/vggsound`
   * - ``dnndatasets.video.hmdb51``
     - ``Hmdb51Downloader``, ``Hmdb51SubsetConfig``
     - :doc:`datasets/video`
   * - ``dnndatasets.video.ucf101``
     - ``Ucf101Downloader``, ``Ucf101SubsetConfig``
     - :doc:`datasets/video`

.. _ref_duplicates:

:mod:`dnndatasets.diagnostics.duplicates` - Shared items between sets
---------------------------------------------------------------------
.. automodule:: dnndatasets.diagnostics.duplicates
   :members: find_near_duplicates, identical_items, near_duplicates, perceptual_hashes
   :noindex:

.. _ref_utils:

:mod:`dnndatasets.utils` - Utility functions
---------------------------------------------
.. automodule:: dnndatasets.utils
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:

Functions for file operations, hashing and archive handling.

.. _ref_cli:

:mod:`dnndatasets.cli` - Command-line interface
------------------------------------------------

The ``dnndatasets`` command lets you list, describe, download and
inspect datasets from the shell.

Main commands
~~~~~~~~~~~~~

- ``dnndatasets list``: list all available datasets.
- ``dnndatasets info <dataset>``: show a dataset's information.
- ``dnndatasets download <dataset>``: download a set from a dataset.
- ``dnndatasets boilerplate <dataset_dir>``: generate the citation
  boilerplate of a downloaded set.
- ``dnndatasets inspect <dataset_dir>``: show the structure and
  contents of a downloaded set.
- ``dnndatasets ls [<base_dir>]``: list the downloaded sets in a
  directory (default ``./dnndatasets``).

Command failures
~~~~~~~~~~~~~~~~

A command that cannot finish prints one line to standard error and
exits with status 1:

.. code-block:: text

    error: 'burger' is not a category published by Food-101. The published names are returned by get_category_names().

To print the full traceback, for example for a bug report, set
``DNNDATASETS_TRACEBACK`` to a non-empty value:

.. code-block:: bash

    DNNDATASETS_TRACEBACK=1 dnndatasets download food101 -c burger

Usage examples
~~~~~~~~~~~~~~

List the available datasets:

.. code-block:: bash

    dnndatasets list

Download 1000 DigiFace-1M72 identities from archive 1 into
``./datasets``:

.. code-block:: bash

    dnndatasets download digiface1m72 --subsets 1 --n-ids 1000 -o ./datasets

Show the information recorded for a dataset:

.. code-block:: bash

    dnndatasets info digiface1m72
