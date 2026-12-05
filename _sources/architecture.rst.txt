.. _architecture:

Architecture overview
=====================

This page explains how the package is built and walks you through
adding a dataset of your own. It is written for contributors and for
anyone who wants to add a source; to use the shipped datasets, the
:doc:`usage` is all you need.

Structure
---------

The package keeps the parts every stimulus set shares apart from the
parts that differ between sources. ``BaseDatasetInfo`` provides
metadata and directory naming. Each downloader, a subclass of
``BaseDatasetDownloader``, implements retrieval from its own source and
returns the events rows of the stimuli it wrote. ``dnndatasets.bids``
provides the functions that write the layout and its metadata files,
and every set has the same structure whichever source it came from.
The registry in ``dnndatasets.registry`` maps a dataset's name to its
downloader class.

The shipped sources fall into five groups:

- **Archives fetched whole**: a zip archive is downloaded and cached,
  and the selected files are extracted from it (DigiFace-1M, FSD50K,
  Natural-Sounds-165).
- **Archives read by byte range**: the directory of a remote zip is
  read first, and only the selected entries are fetched with HTTP range
  requests (ecoset, THINGS, HMDB51, UCF101).
- **Hugging Face datasets**: a split is streamed item by item or
  materialised whole through the ``datasets`` library, at a recorded
  revision (ImageNet-1K, Food-101, ESC-50).
- **Published indexes**: a CSV listing YouTube segments and their
  labels is fetched and selected from; no media is retrieved (AudioSet,
  VGGSound).
- **Gated sources**: a credential issued after the publisher's terms
  are accepted is read from ``DownloadConfig`` (ImageNet-1K, ecoset,
  the full THINGS edition).

Core components
---------------

BaseDatasetInfo
~~~~~~~~~~~~~~~

``BaseDatasetInfo`` is the base class of ``BaseDatasetDownloader``,
which every dataset downloader inherits from. A downloader declares its
dataset through the ``info`` property and implements ``download()``:

.. code-block:: python

   from dnndatasets.api import BaseDatasetDownloader, DatasetInfo

   class MyDatasetDownloader(BaseDatasetDownloader):
       @property
       def info(self) -> DatasetInfo:
           """Return dataset metadata."""
           return DatasetInfo(
               name="mydataset",
               description="My custom dataset",
               # How the source can be read; a download raises
               # ValueError when none is declared
               retrieval_modes=("bulk",),
               # How an events row's source_ref addresses an item
               source_ref_form="archive-path",
               # ... further metadata fields
           )

       def download(self, **kwargs):
           """Implement download logic."""
           pass

The base classes provide the methods every dataset shares:

- ``get_dataset_dir()``: the BIDS-like directory name of the
  configured selection, before anything is fetched.
- ``is_downloaded()`` and ``is_complete()``: ``True`` when the
  directory holds a set, and when that set is complete.
- ``check_existing_dataset()``: the ``force_download`` handling of an
  existing set.
- ``get_cache_dir()``: where fetched files are cached.
- ``info``: the dataset's metadata.

``BaseDatasetDownloader`` also wraps each subclass's ``download()``.
Before it runs, the retrieval mode is resolved, and a mode the source
does not support is refused. After it returns, the stimuli are
counted, the README, citation files and ``checksums.tsv`` are written,
and the set is put under version control when ``version_control=True``.
Your downloader implements retrieval and the events rows, and every
set it writes carries the same records.

DatasetInfo
~~~~~~~~~~~

``DatasetInfo`` is the dataclass holding the package's metadata about
a published dataset. The registry, the overview table, the citation
files and each set's ``dataset_description.json`` all read it, so a
field you declare here appears in each of them. The listing below is
abridged; :doc:`api_ref` has every field:

.. code-block:: python

   @dataclass
   class DatasetInfo:
       name: str
       description: str
       homepage: Optional[str] = None
       license: Optional[str] = None
       license_id: Optional[str] = None
       license_url: Optional[str] = None
       citation: Optional[str] = None
       version: Optional[str] = None

       # Size information
       size_gb: Optional[float] = None
       num_samples: Optional[int] = None
       num_classes: Optional[int] = None

       # Dataset organization
       modality: str = "image"
       tasks: List[str] = field(default_factory=list)
       tags: List[str] = field(default_factory=list)

       # Split awareness
       has_predefined_splits: bool = False
       available_splits: List[str] = field(default_factory=list)

       # Source
       access: Optional[AccessRequirement] = None
       retrieval_modes: tuple = ()
       source_urls: tuple = ()
       source_ref_form: Optional[str] = None
       repo_id: Optional[str] = None

``license`` is the license in words a reader understands, and
``license_id`` the identifier the overview table filters on, from
``dnndatasets.vocabulary.LICENSE_IDS``. ``license_url`` is required
where that identifier is ``custom`` or ``mixed``. ``retrieval_modes``
names the ways the source can be read, ``"bulk"``, ``"stream"`` or
both, in preferred order. A download of a dataset that declares none
raises ``ValueError``. ``source_ref_form`` names the form of an events
row's ``source_ref``, one of ``split-position``, ``archive-path``,
``published-filename``, ``identity-path`` and ``segment-reference``.
``repo_id`` names the Hugging Face repository of a Hub-backed source;
its revision is then recorded with every set.

**Split awareness**

Datasets come in two kinds of organization:

- **No predefined splits** (e.g., DigiFace-1M): a set holds one pool,
  which ``splits`` and ``split_ratios`` can cut.
- **Predefined splits** (e.g., ImageNet-1K, Food-101): the publisher's
  splits are kept, and a set reads from them by name.

Set ``has_predefined_splits=True`` for datasets with official splits.
The setting affects:

- **Directory naming**: the split enters the directory name, as in
  ``ds-imagenet1k_split-train_cat-10_fpc-50``; a DigiFace-1M72 set is
  named by the archives it draws from and its identities, as in
  ``ds-digiface1m72_subset-1_ids-2000``.
- **Events files**: one ``events_<split>.tsv`` per split, such as
  ``events_train.tsv``; a set built without splits writes
  ``events.tsv``, which the loader reads as split ``'all'``.

SubsetConfig
~~~~~~~~~~~~

``SubsetConfig`` is the base of every dataset's selection: the
identities, categories and splits, and the number of items. Its fields
are the ones the datasets share:

.. code-block:: python

   @dataclass
   class SubsetConfig:
       start_id: Optional[int] = None
       end_id: Optional[int] = None
       num_identities: Optional[int] = None
       num_samples: Optional[int] = None
       categories: Optional[List[str]] = None
       class_indices: Optional[List[int]] = None
       files_per_category: Optional[int] = None
       split: Optional[str] = None
       splits: Optional[List[str]] = None
       sample_fraction: Optional[float] = None
       exclude_items: Optional[List[str]] = None
       exclude_items_from: Optional[Union[str, List[str]]] = None
       random_seed: Optional[int] = None

Each dataset has its own subclass, such as ``ImageNet1KSubsetConfig``,
with the fields that dataset reads and a ``to_suffix()`` method that
writes the selection into the directory name. A downloader declares its
class as ``subset_config_class``. A configuration of another class is
converted to it, and a field the dataset does not read raises a
``TypeError``.

DownloadConfig
~~~~~~~~~~~~~~

``DownloadConfig`` holds the settings that apply to every dataset:
directories, naming, network behavior, output, retrieval mode, source
revision and credentials. A downloader reads it as ``self.config``:

.. code-block:: python

   @dataclass
   class DownloadConfig:
       # Basic settings
       data_dir: Union[str, Path] = "./dnndatasets"
       cache_dir: Optional[Union[str, Path]] = None
       subset_config: Optional[SubsetConfig] = None
       splits: List[str] = field(default_factory=lambda: ["train", "test"])

       # BIDS-like naming
       use_bids_naming: bool = True
       dataset_prefix: str = "ds"

       # Download behavior
       force_download: bool = False
       verify_integrity: bool = True
       extract_archives: bool = True
       cleanup_archives: bool = False

       # Network settings
       max_retries: int = 3
       timeout: int = 300
       chunk_size: int = 8192

       # Progress
       show_progress: bool = True
       verbose: bool = True

       # Version control, retrieval mode and source revision
       version_control: bool = False
       mode: Optional[str] = None
       revision: Optional[str] = None

       # Credentials, for gated sources
       auth_token: Optional[str] = None
       username: Optional[str] = None
       password: Optional[str] = None

No built-in downloader reads ``extract_archives`` or
``cleanup_archives``. They are available to a downloader of your own,
such as the one in `Multi-part downloads`_.

BIDS utilities
~~~~~~~~~~~~~~

``dnndatasets.bids`` writes the layout every set shares: the directory
structure, ``dataset_description.json``, and the events files with
their JSON sidecars. ``create_events_files`` orders the columns of the
rows you give it, with the class information first, and writes one
file per split. In your ``download()`` method:

.. code-block:: python

   from dnndatasets.bids import (
       create_bids_structure,
       create_events_files,
       validate_bids_structure,
   )

   # In your download() method:
   bids_dirs = create_bids_structure(dataset_dir)
   self.write_dataset_description(dataset_dir)

   # One events file per split: events_train.tsv and events_train.json
   events_files = create_events_files(
       dataset_dir=dataset_dir,
       split="train",
       events_data=rows,
   )

   # Without splits: events.tsv and events.json
   events_files = create_events_files(
       dataset_dir=dataset_dir,
       split=None,
       events_data=rows,
   )

``validate_bids_structure`` checks a written set against the layout.

New downloaders
---------------

To add a dataset, you write a downloader class, add an entry to the
registry, and write tests. The steps below walk through each.

Downloader class
~~~~~~~~~~~~~~~~

The class declares the dataset's metadata and implements
``download()``. ``download()`` retrieves the selected items, writes
them under ``stimuli/``, writes one events row per stimulus, and
returns a dictionary naming at least ``dataset_dir``:

.. code-block:: python

   from typing import Any, Dict

   from dnndatasets.base import BaseDatasetDownloader, DatasetInfo
   from dnndatasets.bids import create_bids_structure, create_events_files

   class MyDatasetDownloader(BaseDatasetDownloader):
       """Downloader for My Dataset."""

       @property
       def info(self) -> DatasetInfo:
           """Return dataset information."""
           return DatasetInfo(
               name="mydataset",
               description="Description of my dataset",
               license="MIT",
               license_id="MIT",
               citation="Author et al. (2024). My Dataset. Conference.",
               version="1.0",
               size_gb=10.0,
               num_samples=100000,
               num_classes=100,
               modality="image",
               tasks=["image-classification"],
               tags=["synthetic", "objects"],
               has_predefined_splits=True,  # Set based on dataset
               available_splits=["train", "val", "test"],
               retrieval_modes=("bulk",),          # Required: "bulk", "stream" or both
               source_ref_form="archive-path",     # One of the five forms
           )

       def download(self, **kwargs) -> Dict[str, Any]:
           """Download the dataset."""
           subset_config = self.config.subset_config

           # Get dataset directory
           dataset_dir = self.get_dataset_dir()

           # Create the layout and the dataset description
           bids_dirs = create_bids_structure(dataset_dir)
           self.write_dataset_description(dataset_dir)

           # YOUR DOWNLOAD LOGIC HERE
           # - Download files
           # - Extract archives
           # - Organize data into stimuli/
           # - Collect one events row per stimulus in `rows`
           rows = []

           # One events file per split
           split = subset_config.split if subset_config else None
           events_files = create_events_files(
               dataset_dir=dataset_dir,
               split=split,
               events_data=rows,
           )

           return {
               "dataset_dir": str(dataset_dir),
               "stimuli_dir": bids_dirs["stimuli"],
               **events_files,
           }

The base class writes the README, citation files and
``checksums.tsv`` once ``download()`` returns. Your class does not
write them.

Registration
~~~~~~~~~~~~

Put the downloader module in ``dnndatasets/vision/``,
``dnndatasets/audition/`` or ``dnndatasets/video/``, depending on the
data type. To register it, add an entry to ``BUILTIN_DATASETS`` in
``dnndatasets/builtin.py``. The dataset is then reachable by name, and
the next documentation build adds it to the overview table. Export the
public names from the modality's ``api.py`` and from
``dnndatasets/api.py``. The ``__init__.py`` files stay empty.

.. code-block:: python

   # dnndatasets/vision/mydataset.py
   class MyDatasetDownloader(BaseDatasetDownloader):
       ...

   # dnndatasets/builtin.py
   from dnndatasets.vision.mydataset import MyDatasetDownloader

   BUILTIN_DATASETS = (
       # ... existing entries ...
       ("mydataset", MyDatasetDownloader),
   )

   # dnndatasets/vision/api.py
   from dnndatasets.vision.mydataset import MyDatasetDownloader

The overview table links each dataset to the section
``.. _dataset-<name>:`` on its modality page. Add that section for
your dataset in ``docs/source/datasets/``.

Tests
~~~~~

Put the tests in ``tests/test_mydataset.py``. Mark tests that need the
network with the ``integration`` marker; the default run, ``pytest -m
"not integration"``, then stays offline:

.. code-block:: python

   from pathlib import Path

   import pytest

   from dnndatasets.base import DownloadConfig
   from dnndatasets.vision.mydataset import MyDatasetDownloader


   def test_mydataset_info():
       """The metadata names the dataset and its splits."""
       downloader = MyDatasetDownloader(DownloadConfig())
       assert downloader.info.name == "mydataset"
       assert downloader.info.has_predefined_splits is True


   @pytest.mark.integration
   def test_mydataset_download(tmp_path):
       """A download writes the set and its stimuli directory."""
       config = DownloadConfig(data_dir=str(tmp_path))
       result = MyDatasetDownloader(config).download()

       assert Path(result["dataset_dir"]).exists()
       assert result["stimuli_dir"].exists()

Common patterns
---------------

The patterns below recur across the shipped downloaders.

Multi-part downloads
~~~~~~~~~~~~~~~~~~~~

A dataset split across several archives fetches and extracts each in
turn. ``download_file_with_progress`` retries, reports progress and
checks a published hash. ``extract_archive`` checks the archive before
it writes anything:

.. code-block:: python

   from dnndatasets.api import download_file_with_progress, extract_archive

   def download(self, **kwargs):
       dataset_dir = self.get_dataset_dir()
       base_url = "https://example.com/dataset"
       parts = [f"part_{i:03d}.zip" for i in range(1, 11)]

       for part in parts:
           local_path = self.get_cache_dir() / part
           download_file_with_progress(f"{base_url}/{part}", local_path)

           if self.config.extract_archives:
               extract_archive(local_path, dataset_dir)

           if self.config.cleanup_archives:
               local_path.unlink()

Authentication
~~~~~~~~~~~~~~

A dataset released under an agreement declares an
``AccessRequirement`` naming the ``DownloadConfig`` field that carries
the credential and the page where the terms are accepted.
``resolve_credential`` returns the credential. When none was
supplied, it raises ``DatasetAccessError`` naming that page, before
any request is made:

.. code-block:: python

   from dnndatasets.access import AccessRequirement, resolve_credential

   # In info():
   access=AccessRequirement(
       credential="password",
       obtain_url="https://example.com/terms",
       instructions="Accept the license to receive the password.",
   )

   # In download():
   password = resolve_credential(self.info, self.config)

Hugging Face streaming
~~~~~~~~~~~~~~~~~~~~~~

You can stream a dataset on the Hugging Face Hub: a small selection
from a large split then transfers only the items it reads. Pass on
``self.source_revision``, the revision resolved for the download, to
read every split at the commit the record names:

.. code-block:: python

   from datasets import load_dataset

   def download(self, **kwargs):
       dataset = load_dataset(
           "organization/dataset",
           split="train",
           streaming=True,
           revision=self.source_revision,
       )

       for item in dataset:
           # Keep the items of the selected categories,
           # and stop once every category holds its quota
           pass

Best practices
--------------

We recommend the following for a new downloader:

1. **Validate inputs**: check split names against ``available_splits``
   before anything is fetched.
2. **Raise on errors**, with a message naming the cause.
3. **Show progress**: use ``tqdm`` for downloads and processing.
4. **Verify integrity**: check file hashes where the source publishes
   them.
5. **Clean up**: remove temporary files if ``cleanup_archives=True``.
6. **Document**: add docstrings describing the dataset's specifics.
7. **Test**: write tests for metadata, download, and edge cases.

See also
--------

- :doc:`api_ref` for every public class and function.
- :doc:`usage`, with :doc:`usage/layout` for the naming conventions.
- :doc:`contributing` for the contribution workflow.
