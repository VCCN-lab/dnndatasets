Contributing to dnndatasets
===========================

Thank you for considering contributing to ``dnndatasets``! This guide
shows you how to add a dataset, a feature or a fix, from setting up your
environment to opening a pull request.

.. contents:: Table of Contents
   :local:
   :depth: 2

Ways to contribute
------------------

You can contribute in several ways:

**Add new datasets**
   Implement downloaders for datasets in computer vision, audio, video or
   other domains. A dataset used by one research community is in scope.

**Fix bugs**
   Report issues you run into or submit fixes for existing bugs. A bug
   report with a short reproducible example helps even without a fix. If
   you send a fix, add a test that fails before it and passes after it.

**Improve documentation**
   Fix typos, add examples, clarify explanations or write tutorials. This
   covers code comments, docstrings, user guides and examples.

**Add features**
   Implement new functionality such as additional dataset formats, new
   loading utilities or improved download strategies. For a major
   feature, please open an issue first. We can then discuss it with you
   and check that it fits the project's goals before you invest
   significant time.

**Write tests**
   Improve test coverage for existing code or add tests for edge cases.

**Suggest improvements**
   Open an issue with your idea for an enhancement, a better API or an
   architectural improvement. A feature request with a clear use case
   helps guide the project's development. Include an example of how you
   would use the improvement.

Setup
-----

Prerequisites
^^^^^^^^^^^^^

Before you start, check that you have the following background.

**Python experience**
   You should be comfortable with Python 3.11+, including object-oriented
   programming, type hints and common standard library modules
   (``pathlib``, ``json``, ``dataclasses``). Knowing decorators (like
   ``@property``) and context managers helps. If you are new to Python,
   we recommend working through the
   `Official Python Tutorial <https://docs.python.org/3/tutorial/>`_
   first.

**Git and GitHub knowledge**
   You need to know how to clone repositories, create branches, commit
   changes and open pull requests. Merge conflicts and rebasing are
   helpful to know but not required, and we can guide you through them.
   GitHub's
   `Git Handbook <https://guides.github.com/introduction/git-handbook/>`_
   covers the basics.

**Familiarity with pytest**
   We will guide you through writing tests, but basic ``pytest``
   knowledge helps: test functions, assertions and fixtures. The
   `pytest documentation <https://docs.pytest.org/>`_ has a getting
   started guide, and the tests for existing datasets are good examples
   to follow.

**Basic understanding of BIDS**
   The Brain Imaging Data Structure (BIDS) is a standard for organizing
   scientific datasets. ``dnndatasets`` uses a BIDS-inspired layout for
   its directories and metadata files. The key concepts are:
   
   - Datasets have descriptive directory names (``ds-mydataset``)
   - Metadata is stored in JSON and TSV files
   - Images/data go in a ``stimuli/`` directory
   - Each dataset has a ``dataset_description.json`` file
   
   See the :doc:`usage` guide and the
   `BIDS specification <https://bids-specification.readthedocs.io/>`_
   for more details.

**Familiarity with deep learning frameworks (PyTorch, TensorFlow)**
   Knowing how researchers use datasets with PyTorch's ``Dataset`` and
   ``DataLoader`` or TensorFlow's ``tf.data.Dataset`` helps you design
   better downloaders. You do not need to be an expert: basic
   familiarity with loading images and creating batches is enough.
   Experience with
   `torchvision.datasets <https://pytorch.org/vision/stable/datasets.html>`_
   or `tensorflow_datasets <https://www.tensorflow.org/datasets>`_ gives
   you useful context.

**Basic understanding of datasets**
   You should know common dataset concepts:
   
   - **Splits**: train/validation/test divisions
   - **Labels/classes**: How samples are categorized
   - **Metadata**: Information about samples (image dimensions, file paths, labels)
   - **Common formats**: Images (JPEG, PNG), archives (ZIP, TAR), tabular data (CSV, TSV)
   - **Dataset types**: Classification, detection, segmentation, face recognition
   
   If you use datasets regularly for research or development, you
   already have this background.

**Recommended but optional:**

- Experience with dataset downloading and organization
- Knowledge of data formats (JSON, TSV, YAML)
- Understanding of file checksums and integrity verification
- Familiarity with continuous integration (CI/CD)

Development environment
^^^^^^^^^^^^^^^^^^^^^^^

Follow these steps to set up your own copy of the repository.

1. **Fork the repository** on GitHub

2. **Clone your fork**:

   .. code-block:: bash

      git clone https://github.com/YOUR-USERNAME/dnndatasets.git
      cd dnndatasets

3. **Add upstream remote**:

   .. code-block:: bash

      git remote add upstream https://github.com/VCCN-lab/dnndatasets.git

4. **Install in development mode**:

   .. code-block:: bash

      uv sync --extra dev --extra docs

   ``uv sync`` creates the environment in ``.venv`` and installs what
   ``uv.lock`` resolves, the same install CI performs. You get:

   - Base dependencies
   - Development tools (pytest, black, flake8, mypy)
   - Documentation tools (sphinx, etc.)

   For PyTorch, add the ``torch`` extra (``--extra torch``). It is
   resolved from the PyTorch CPU index, and the tests of the PyTorch
   loaders need it. For ``get_tensorflow_dataset()`` and the AudioSet
   embeddings, add the ``tensorflow`` extra.

5. **Verify the installation**:

   .. code-block:: bash

      uv run python -c "from importlib.metadata import version; print(version('dnndatasets'))"
      uv run pytest tests/ -m "not integration"

Fork synchronization
^^^^^^^^^^^^^^^^^^^^

To bring your fork up to date with the upstream repository:

.. code-block:: bash

   git checkout main
   git fetch upstream
   git merge upstream/main
   git push origin main

New datasets
------------

This section walks you through adding a dataset downloader.

Feasibility
^^^^^^^^^^^

Before you start, check that the dataset meets these requirements.

**Dataset is publicly available**
   The dataset must be freely accessible, or available with credentials
   that users can obtain (e.g., academic licenses, registration forms).
   Datasets behind paywalls or that require institutional access are
   generally not suitable. If the dataset requires authentication, your
   downloader should explain clearly how to obtain and configure
   credentials.

**Dataset has clear licensing terms**
   Check the dataset's license to make sure redistribution or automated
   downloading is permitted. Common acceptable licenses include MIT,
   Apache, CC-BY and CC0. "Academic use only" or "non-commercial"
   licenses are fine if they are clearly documented. If the licensing is
   unclear, contact the dataset authors before you go further. Document
   the license prominently in your code and documentation.

**Dataset size is reasonable**
   Think about the bandwidth and storage of typical users. Datasets under
   100 GB suit most users; those under 1 TB need subset support. For very
   large datasets (>1 TB), implement subset selection so users can
   download only what they need, and consider offering several download
   options (e.g., low-resolution versions, subset by category).

**Dataset has documented structure**
   You need to know how files are organized, named and formatted. Look
   for official documentation, README files or published papers that
   describe the dataset structure. If the documentation is poor, consider
   contacting the dataset authors or examining sample downloads to work
   out the structure.

**You can legally redistribute or provide download instructions**
   Make sure the dataset license permits either (a) direct
   redistribution or (b) automated download tools. Most academic
   datasets allow the latter. If you are unsure, ask the dataset
   maintainers for permission first. Never include proprietary data or
   copyrighted material in your contribution.

Architecture
^^^^^^^^^^^^

Your downloader works with four core classes:

1. **BaseDatasetDownloader**: Abstract base class that all dataset
   downloaders inherit from. It provides common functionality such as
   directory management, BIDS metadata generation and download
   coordination. You implement the dataset-specific parts and inherit
   the rest.

2. **DatasetInfo**: A dataclass that holds metadata about your dataset
   (name, size, license, etc.). The registry uses it, users see it, and
   it is written to the BIDS ``dataset_description.json`` file.

3. **DownloadConfig**: Controls how downloads behave (output directory,
   integrity verification, progress bars, etc.). Users can customize it,
   and your downloader should respect these settings.

4. **SubsetConfig**: Defines which part of a dataset to download
   (specific categories, splits, sample fractions). Your downloader
   should implement subsetting logic that respects this configuration.

**Shared steps:**

``BaseDatasetDownloader`` wraps the ``download()`` of every subclass.
When your ``download()`` returns a result with a ``dataset_dir``, the
base class counts the stimuli (``num_stimuli``), writes the README and
the citation files (``citation_files``) and writes ``checksums.tsv``.
When ``version_control=True``, it also places the set under version
control.

**Example:**

.. code-block:: python

   from dnndatasets.base import BaseDatasetDownloader, DatasetInfo, DownloadConfig

   class MyDatasetDownloader(BaseDatasetDownloader):
       """Downloader for MyDataset."""
       
       @property
       def info(self) -> DatasetInfo:
           """
           Return dataset metadata.
           
           This property is called whenever metadata is needed (by the registry,
           during downloads, when generating BIDS files). It should return a
           DatasetInfo object with accurate information about your dataset.
           """
           return DatasetInfo(
               name="mydataset",
               description="Brief description",
               homepage="https://...",
               license="License info",
               size_gb=10.5,
               num_samples=100000,
               num_classes=1000,
               modality="image",  # or "audio", "video", "text", "multimodal"
               has_predefined_splits=True,
               available_splits=["train", "val", "test"],
               # Required: how the source can be read ("bulk", "stream"
               # or both); a download raises ValueError without it
               retrieval_modes=("bulk",),
               # How an events row's source_ref addresses an item:
               # "split-position", "archive-path", "published-filename",
               # "identity-path" or "segment-reference"
               source_ref_form="archive-path",
           )
       
       def download(self, **kwargs):
           """
           Download and organize the dataset.
           
           This is the main entry point. It should:
           1. Check if dataset already exists (unless force_download=True)
           2. Download files from source URLs
           3. Verify integrity (checksums)
           4. Extract archives
           5. Organize into BIDS structure
           6. Generate metadata files (dataset_description.json, events_*.tsv)
           7. Return a results dictionary with a ``dataset_dir`` key
           """
           # Implementation here
           pass

**Required parts:**

Your downloader implements:

- ``info`` property: Return ``DatasetInfo`` with accurate metadata
- ``download()`` method: Download and organize the dataset, writing
  ``dataset_description.json`` and the events files

You do not need to write ``verify()``. The base class provides a
default that checks for ``dataset_description.json`` and at least one
events file.

Optional:

- Configuration helper function (``get_mydataset_config()``)
- Custom subset configuration class (if dataset has unique subsetting needs)
- Validation methods to check downloaded data integrity

Downloader module
^^^^^^^^^^^^^^^^^

Create a new file in the matching modality directory:

- Vision datasets: ``dnndatasets/vision/mydataset.py``
- Audio datasets: ``dnndatasets/audition/mydataset.py``
- Video datasets: ``dnndatasets/video/mydataset.py``

Template structure
~~~~~~~~~~~~~~~~~~

Start from this template and fill in the parts specific to your
dataset:

.. code-block:: python

   """
   MyDataset downloader.
   
   Dataset description and key details.
   """
   
   from pathlib import Path
   from typing import Dict, Any, Optional, List
   from dnndatasets.base import BaseDatasetDownloader, DatasetInfo, DownloadConfig, SubsetConfig
   from dnndatasets.utils import download_file_with_progress, extract_archive, verify_file_integrity
   import pandas as pd
   
   
   class MyDatasetDownloader(BaseDatasetDownloader):
       """
       Downloader for MyDataset.
       
       MyDataset contains X samples across Y classes...
       
       Homepage: https://...
       Paper: https://...
       
       Example:
           >>> from dnndatasets.api import MyDatasetDownloader
           >>> downloader = MyDatasetDownloader()
           >>> result = downloader.download()
       """
       
       # Dataset URLs and checksums
       URLS = {
           'train': 'https://example.com/train.zip',
           'val': 'https://example.com/val.zip',
       }
       
       CHECKSUMS = {
           # Bare hex digests, as verify_file_integrity compares them
           'train': '9f2c4ab17c55e03d...',
           'val': '4ab19f2ce03d7c55...',
       }
       
       @property
       def info(self) -> DatasetInfo:
           """Get dataset information."""
           return DatasetInfo(
               name="mydataset",
               description="Detailed description of the dataset",
               homepage="https://dataset-homepage.com",
               license="MIT",  # or "CC-BY-4.0", "Research Use Only", etc.
               citation="@article{...}",
               version="1.0",
               size_gb=15.0,
               num_samples=100000,
               num_classes=1000,
               modality="image",
               tasks=["image-classification"],  # From dnndatasets.vocabulary.TASKS
               tags=["natural-images", "indoor"],  # Optional
               has_predefined_splits=True,
               available_splits=["train", "val", "test"],
               retrieval_modes=("bulk",),
               source_ref_form="archive-path",
           )
       
       def download(self, **kwargs) -> Dict[str, Any]:
           """
           Download and organize MyDataset.
           
           Returns:
               Dictionary with download results:
                   - dataset_dir: Path to organized dataset
                   - num_samples: Number of downloaded samples
                   - splits: List of downloaded splits
           """
           dataset_dir = self.get_dataset_dir()
           cache_dir = self.get_cache_dir()
           
           # Check if already downloaded
           if self.is_downloaded() and not self.config.force_download:
               print(f"Dataset already exists at {dataset_dir}")
               return {"dataset_dir": str(dataset_dir), "status": "exists"}
           
           dataset_dir.mkdir(parents=True, exist_ok=True)
           
           # Download files
           downloaded_files = {}
           for split, url in self.URLS.items():
               if self.config.subset_config and self.config.subset_config.split:
                   # Only download requested split
                   if split != self.config.subset_config.split:
                       continue
               
               filename = Path(url).name
               output_path = cache_dir / filename
               
               if not output_path.exists() or self.config.force_download:
                   print(f"Downloading {split} split...")
                   # Raises if the transfer fails or is rejected
                   download_file_with_progress(
                       url,
                       output_path,
                       show_progress=self.config.show_progress
                   )
               
               # Verify integrity
               if self.config.verify_integrity:
                   expected_hash = self.CHECKSUMS[split]
                   if not verify_file_integrity(output_path, expected_hash, algorithm='sha256'):
                       raise RuntimeError(f"Integrity check failed for {filename}")
               
               downloaded_files[split] = output_path
           
           # Extract and organize
           for split, archive_path in downloaded_files.items():
               print(f"Extracting {split} split...")
               extract_archive(
                   archive_path,
                   dataset_dir,
                   remove_archive=self.config.cleanup_archives
               )
           
           # Organize into BIDS structure
           self._organize_dataset(dataset_dir)
           
           # Write BIDS metadata
           self.write_dataset_description(dataset_dir)
           self._write_events_files(dataset_dir)
           
           return {
               "dataset_dir": str(dataset_dir),
               "num_samples": self._count_samples(dataset_dir),
               "splits": list(downloaded_files.keys()),
               "status": "success"
           }
       
       def _organize_dataset(self, dataset_dir: Path):
           """Organize downloaded files into BIDS structure."""
           # Move images to stimuli/ directory
           # Create proper directory structure
           # Handle split organization
           pass
       
       def _write_events_files(self, dataset_dir: Path):
           """Create events TSV files for each split."""
           for split in self.info.available_splits:
               events_data = self._collect_events_data(dataset_dir, split)
               if events_data:
                   events_df = pd.DataFrame(events_data)
                   events_df.to_csv(
                       dataset_dir / f'events_{split}.tsv',
                       sep='\t',
                       index=False
                   )
       
       def _collect_events_data(self, dataset_dir: Path, split: str) -> List[Dict]:
           """Collect image metadata for events file."""
           events = []
           # Scan directory structure
           # Create metadata for each image
           # Return list of dictionaries
           return events
       
       def _count_samples(self, dataset_dir: Path) -> int:
           """Count total number of samples."""
           count = 0
           # Count images in stimuli/ directory
           return count

Configuration helper (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can add a helper that builds a ``DownloadConfig`` with the common
options for your dataset:

.. code-block:: python

   def get_mydataset_config(
       categories: Optional[List[str]] = None,
       split: str = 'train',
       sample_fraction: float = 1.0,
       **kwargs
   ) -> DownloadConfig:
       """
       Create a DownloadConfig for MyDataset with common options.
       
       Args:
           categories: List of category IDs to download
           split: Dataset split ('train', 'val', 'test')
           sample_fraction: Share of each category to take. Only
               available where a category's size is known before
               retrieval; see honours_sample_fraction below.
           **kwargs: Additional arguments for DownloadConfig
       
       Returns:
           Configured DownloadConfig instance
       
       Example:
           >>> config = get_mydataset_config(
           ...     categories=['cat', 'dog'],
           ...     split='train',
           ...     sample_fraction=0.1
           ... )
           >>> downloader = MyDatasetDownloader(config=config)
       """
       if split not in ('train', 'val', 'test'):
           raise ValueError(
               f"MyDataset has no split {split!r}; use 'train', 'val' or 'test'."
           )
       subset_config = SubsetConfig(
           categories=categories,
           split=split,
           sample_fraction=sample_fraction if sample_fraction < 1.0 else None
       )
       
       return DownloadConfig(
           subset_config=subset_config,
           **kwargs
       )

.. important::

   ``sample_fraction`` is a share of a category's population. A
   downloader can honor it when it knows how large a category is before
   it retrieves anything, for example from an archive listing. A
   downloader that counts items as it reads them cannot honor it.

   Declare which case applies to your downloader with the class
   attribute ``honours_sample_fraction``. It defaults to ``False``, and
   the base class then refuses a configuration that sets
   ``sample_fraction``.

   If your downloader can honor it, take the count from
   :func:`dnndatasets.base.per_category_quota`. This function also
   refuses a configuration that sets both a count and a share.

Registration
^^^^^^^^^^^^

Add your downloader to ``BUILTIN_DATASETS`` in
``dnndatasets/builtin.py``. ``register_builtin_datasets()`` registers
every entry in it:

.. code-block:: python

   # dnndatasets/builtin.py
   from dnndatasets.vision.mydataset import MyDatasetDownloader

   BUILTIN_DATASETS = (
       # ... existing entries ...
       ("mydataset", MyDatasetDownloader),
   )

Then export the public names from the modality's ``api.py``
(``dnndatasets/vision/api.py`` for a vision dataset) and from
``dnndatasets/api.py``, and list them in its ``__all__``:

.. code-block:: python

   # dnndatasets/vision/api.py
   from dnndatasets.vision.mydataset import (
       MyDatasetDownloader,
       get_mydataset_config,
   )

Leave the ``__init__.py`` files empty.

Tests
^^^^^

Create ``tests/test_mydataset.py``. Write your tests as functions, and
use fixtures for objects that several tests share:

.. code-block:: python

   """Tests for MyDataset downloader."""

   from pathlib import Path

   import pytest

   from dnndatasets.api import (
       MyDatasetDownloader,
       get_dataset_info,
       get_mydataset_config,
       list_available_datasets,
   )
   from dnndatasets.builtin import register_builtin_datasets


   @pytest.fixture
   def downloader():
       """A downloader with the default configuration."""
       return MyDatasetDownloader()


   def test_info(downloader):
       """The metadata names the dataset and its splits."""
       info = downloader.info

       assert info.name == "mydataset"
       assert info.num_samples > 0
       assert info.num_classes > 0
       assert "train" in info.available_splits


   def test_get_dataset_dir(downloader):
       """The directory name carries the dataset entity."""
       assert "ds-mydataset" in str(downloader.get_dataset_dir())


   def test_config_helper():
       """The helper places the selection on the subset config."""
       config = get_mydataset_config(categories=['cat', 'dog'], split='train')

       assert config.subset_config.categories == ['cat', 'dog']
       assert config.subset_config.split == 'train'


   @pytest.mark.integration
   def test_download_subset(tmp_path):
       """A one-category download writes the layout."""
       config = get_mydataset_config(
           categories=['cat'], split='train', data_dir=tmp_path
       )
       result = MyDatasetDownloader(config=config).download()

       dataset_dir = Path(result['dataset_dir'])
       assert (dataset_dir / 'dataset_description.json').exists()
       assert (dataset_dir / 'events_train.tsv').exists()
       assert (dataset_dir / 'stimuli').exists()


   def test_registry_registration():
       """The dataset resolves by name once the built-ins register."""
       register_builtin_datasets()

       assert 'mydataset' in list_available_datasets()
       assert get_dataset_info('mydataset').name == 'mydataset'

Run the tests with ``pytest``. The ``integration`` marker selects the
tests that download:

.. code-block:: bash

   # Run all tests in the file
   uv run pytest tests/test_mydataset.py -v

   # Skip the tests that download
   uv run pytest tests/test_mydataset.py -v -m "not integration"

   # Run only the tests that download (requires internet)
   uv run pytest tests/test_mydataset.py -v -m integration

Dataset documentation
^^^^^^^^^^^^^^^^^^^^^

Document your dataset in ``docs/source/datasets/vision/mydataset.rst``:

.. code-block:: rst

   MyDataset
   =========
   
   Overview
   --------
   
   MyDataset is a dataset for...
   
   **Statistics:**
   
   - **Size**: 15 GB
   - **Samples**: 100,000 images
   - **Classes**: 1,000 categories
   - **Format**: PNG/JPEG
   - **License**: MIT
   
   **Key Features:**
   
   - High-quality images
   - Diverse categories
   - Predefined splits
   
   Citation
   --------
   
   .. code-block:: bibtex
   
      @article{author2024mydataset,
        title={MyDataset: A Dataset for...},
        author={Author, First and Author, Second},
        journal={Conference},
        year={2024}
      }
   
   **Links:**
   
   - `Homepage <https://mydataset.com>`_
   - `Paper <https://arxiv.org/abs/...>`_
   - `Source <https://github.com/author/mydataset>`_
   
   Download Options
   ----------------
   
   Basic Download
   ^^^^^^^^^^^^^^
   
   .. code-block:: python
   
      from dnndatasets.api import MyDatasetDownloader
      
      downloader = MyDatasetDownloader()
      result = downloader.download()
   
   Specific Categories
   ^^^^^^^^^^^^^^^^^^^
   
   .. code-block:: python
   
      from dnndatasets.api import get_mydataset_config, MyDatasetDownloader
      
      config = get_mydataset_config(
          categories=['cat', 'dog', 'bird'],
          split='train'
      )
      downloader = MyDatasetDownloader(config=config)
      result = downloader.download()
   
   Dataset Loading
   ---------------
   
   .. code-block:: python
   
      from dnndatasets.api import DNNDatasetLoader
      
      loader = DNNDatasetLoader('./dnndatasets/ds-mydataset')
      events = loader.load_events('train')
      print(f"Total images: {len(events)}")

Then add your dataset to the toctree in
``docs/source/datasets/vision.rst``:

.. code-block:: rst

   .. toctree::
      :maxdepth: 1
      
      vision/digiface1m72
      vision/digiface1m5
      vision/imagenet1k
      vision/food101
      vision/mydataset

Changelog entry
^^^^^^^^^^^^^^^

Add an entry to ``CHANGES.rst``:

.. code-block:: rst

   Version X.Y.Z (Unreleased)
   --------------------------
   
   New Features
   ~~~~~~~~~~~~
   
   - Added MyDataset downloader with support for categorical subsets

Submission checklist
^^^^^^^^^^^^^^^^^^^^

Before you open a pull request, go through this checklist:

- [ ] Dataset downloader implemented and working
- [ ] Tests written and passing
- [ ] Documentation added
- [ ] Dataset registered in ``BUILTIN_DATASETS`` in ``dnndatasets/builtin.py``
- [ ] Code follows style guide (run ``black`` and ``flake8``)
- [ ] CHANGES.rst updated
- [ ] Example usage tested

Code style
----------

The code follows common Python conventions, plus the project settings
below.

Python style
^^^^^^^^^^^^

Your code should follow **PEP 8**:

**Line length: 79 characters**
   Set for black in ``pyproject.toml``; flake8 checks the same limit.

**Use Black for formatting**
   `Black <https://black.readthedocs.io/>`_ formats your code:
   indentation, spacing, quotes and more. Run it before you commit, and
   you do not need to think about formatting.

**Use flake8 for linting**
   `flake8 <https://flake8.pycqa.org/>`_ catches style violations, unused
   imports, undefined variables and other issues. It also checks things
   Black does not format, such as unused imports or overly complex
   functions.

**Use type hints for all functions**
   Type hints make code clearer and catch bugs early. Many functions here
   accept several types (``Union[str, Path]``), and type hints make that
   explicit. They also give your IDE autocomplete and inline
   documentation.

Format your code with Black:

.. code-block:: bash

   # Format all Python files
   uv run black dnndatasets/ tests/
   
   # Check what would change (dry run)
   uv run black --check dnndatasets/ tests/

Check the style with flake8:

.. code-block:: bash

   # Check for style violations
   uv run flake8 dnndatasets/ tests/

Check type hints with mypy:

.. code-block:: bash

   # Check type hints (optional but recommended)
   uv run mypy dnndatasets/
   
   # Check specific file
   uv run mypy dnndatasets/vision/mydataset.py

Code organization
^^^^^^^^^^^^^^^^^

**One class per file for dataset downloaders**
   Each dataset gets its own file (e.g., ``imagenet1k.py``,
   ``food101.py``). Helper classes for a dataset can live in the same
   file. Prefix them with ``_`` if they are not part of the public API.

**Group related functionality in modules**
   Vision datasets go in ``dnndatasets/vision/``, audio datasets in
   ``dnndatasets/audition/``, etc. Shared utilities go in
   ``dnndatasets/utils.py``. Each modality has its own subpackage.

**Use descriptive variable and function names**
   Favor clarity over brevity: ``calculate_image_checksum()``, not
   ``calc_hash()``. A variable name should say what it holds:
   ``dataset_dir``, not ``dir``; ``image_paths``, not ``paths``. Avoid
   abbreviations unless they are standard in the domain (e.g., ``num``
   is fine, ``n`` is not).

**Add docstrings to all public functions and classes**
   Every public function, class and method needs a docstring that states
   what it does, its parameters, its return value and the exceptions it
   raises. Give a private function (starting with ``_``) a docstring too
   when its name and implementation do not make its purpose obvious.

Docstring style
^^^^^^^^^^^^^^^

Write docstrings in the **numpydoc** format:

.. code-block:: python

   def download_subset(
       categories: List[str], split: str = 'train'
   ) -> Dict[str, Any]:
       """Download the given categories of one split.

       The download follows the DownloadConfig settings for cache
       location, integrity verification, and progress display.

       Parameters
       ----------
       categories : list of str
           Category names as the dataset publishes them.
       split : str, default='train'
           Dataset split; not every dataset has every split.

       Returns
       -------
       dict
           ``dataset_dir`` (str) and ``num_stimuli`` (int), among
           others.

       Raises
       ------
       ValueError
           If a category is not one the dataset publishes.
       RuntimeError
           If the download fails after all retry attempts.

       Examples
       --------
       >>> result = download_subset(['cat', 'dog'], split='train')
       >>> print(result['dataset_dir'])
       """

**Docstring sections:**

- **Summary** (one line): what the function does
- **Extended summary** (optional): how it behaves
- **Parameters**: each parameter with type and description
- **Returns**: the return value, with the structure of a dict or tuple
- **Raises**: each exception and its condition
- **Examples**: typical usage

Naming conventions
^^^^^^^^^^^^^^^^^^

**Classes: PascalCase**
   ``ImageNetDownloader``, ``DatasetInfo``, ``DownloadConfig``

   Classes are nouns for things or concepts. Choose a name that says
   what the class represents or does.

**Functions and methods: snake_case**
   ``download_file_with_progress``, ``verify_integrity``, ``get_dataset_dir``

   Functions are usually verbs or verb phrases. A method name should
   tell you what the method does without reading the implementation.

**Constants: UPPER_SNAKE_CASE**
   ``IMAGENET_URLS``, ``DEFAULT_CACHE_DIR``, ``MAX_RETRIES``

   Constants are values that never change. Define them at module level,
   group related constants together and add a comment when a purpose is
   not obvious.

**Private methods: _leading_underscore**
   ``_organize_files``, ``_validate_checksum``, ``_collect_metadata``

   Private methods are internal implementation details, not meant for
   external use. They are left out of the auto-generated API
   documentation, and the underscore tells users not to call them
   directly.

**Module-level private variables: _leading_underscore**
   ``_VALID_SPLITS``, ``_DEFAULT_CONFIG``

   Like private methods, these are internal to the module and not part
   of the public API.

**Example:**

.. code-block:: python

   # Constants (module level)
   IMAGENET_NUM_CLASSES = 1000
   SUPPORTED_FORMATS = ['jpg', 'png', 'jpeg']
   
   # Private module variable
   _DOWNLOAD_URLS = {
       'train': 'https://example.com/train.zip',
       'val': 'https://example.com/val.zip',
   }
   
   class ImageNetDownloader(BaseDatasetDownloader):  # PascalCase class
       """Downloader for ImageNet-1K."""
       
       def download_split(self, split: str) -> Path:  # snake_case method
           """Download a specific split."""
           return self._extract_archive(split)  # Private method call
       
       def _extract_archive(self, split: str) -> Path:  # Private method
           """Extract downloaded archive (internal use only)."""
           pass

Testing
-------

Test layout
^^^^^^^^^^^

Tests live in ``tests/``, one file per module or behavior, for example:

.. code-block:: text

   tests/
   ├── conftest.py                    # Shared fixtures
   ├── test_base.py                   # Base classes and configuration
   ├── test_naming.py                 # Directory naming
   ├── test_bids.py                   # Layout and metadata files
   ├── test_registry.py               # Dataset registry and the shipped datasets
   ├── test_audition_esc50.py         # A dataset's own tests
   ├── test_integration_food101.py    # Tests that download
   └── test_data_loaders.py           # Loading constructed sets

**Naming convention:** Name test files ``test_<module>.py`` or
``test_<behavior>.py``.

**Test organization:** Write tests as functions, not classes. Take
objects that several tests share from pytest fixtures.

Test guidelines
^^^^^^^^^^^^^^^

Each test:

- **Focuses** on one behavior
- **Stands alone**: no reliance on other tests or external state
- **Repeats**: the same result every time
- **Runs fast** where it does not download
- **Checks behavior**: what a function returns or raises

The tests for a downloader can look like this:

.. code-block:: python

   from pathlib import Path

   import pytest

   from dnndatasets.api import MyDatasetDownloader, get_mydataset_config


   @pytest.fixture
   def downloader():
       """A downloader with the default configuration."""
       return MyDatasetDownloader()


   def test_info_returns_correct_metadata(downloader):
       """The info property carries the dataset's metadata."""
       info = downloader.info

       assert info.name == 'mydataset'
       assert info.num_samples == 100000
       assert info.num_classes == 1000
       assert 'train' in info.available_splits


   def test_dataset_dir_follows_bids_naming(downloader):
       """The directory name starts with the dataset entity."""
       assert downloader.get_dataset_dir().name.startswith("ds-mydataset")


   def test_config_helper_creates_valid_config():
       """The helper carries the selection to the subset config."""
       config = get_mydataset_config(
           categories=['cat', 'dog'], split='train', sample_fraction=0.5
       )

       assert config.subset_config.categories == ['cat', 'dog']
       assert config.subset_config.split == 'train'
       assert config.subset_config.sample_fraction == 0.5


   def test_invalid_split_raises():
       """A split the dataset does not publish raises."""
       with pytest.raises(ValueError, match="split"):
           get_mydataset_config(split='invalid_split')


   @pytest.mark.integration
   def test_actual_download_small_subset(tmp_path):
       """A small download writes the layout and its stimuli."""
       config = get_mydataset_config(
           categories=['cat'], split='train', data_dir=tmp_path
       )
       result = MyDatasetDownloader(config=config).download()

       dataset_dir = Path(result['dataset_dir'])
       assert (dataset_dir / 'dataset_description.json').exists()
       assert (dataset_dir / 'events_train.tsv').exists()
       assert result['num_stimuli'] > 0

**Testing practices:**

1. **Test the interface**: what functions return and how they behave.
2. **Descriptive test names**: ``test_download_with_invalid_category_raises_error``, not ``test_error``.
3. **One concept per test**: several assertions are fine when they check the same concept.
4. **Fixtures for common setup**.
5. **Edge cases**: empty lists, None values, negative numbers.
6. **Error conditions**: invalid input raises with a message naming the cause.

Running tests
^^^^^^^^^^^^^

These are the ``pytest`` commands you will use most often:

.. code-block:: bash

   # Run all tests
   uv run pytest

   # Run tests in a specific file
   uv run pytest tests/test_mydataset.py

   # Run a specific test
   uv run pytest tests/test_mydataset.py::test_info_returns_correct_metadata

   # Run with coverage report (writes htmlcov/index.html)
   uv run pytest --cov=dnndatasets --cov-report=html

   # Skip the tests that download
   uv run pytest -m "not integration"

   # Run only the tests that download
   uv run pytest -m integration

   # Stop at the first failure
   uv run pytest -x

   # Show print output for passing tests
   uv run pytest -s

   # Rerun the tests that failed in the last run
   uv run pytest --lf

Test markers
^^^^^^^^^^^^

``pyproject.toml`` registers three markers:

**@pytest.mark.integration**
   Tests that need internet access and download data. They download
   small subsets into ``tmp_path``. CI deselects them with
   ``-m "not integration"``.

**@pytest.mark.slow**
   Tests that take long to run; deselect them with ``-m "not slow"``.

**@pytest.mark.serial**
   Tests that run sequentially, not in parallel.

Documentation
-------------

Documentation layout
^^^^^^^^^^^^^^^^^^^^

The documentation sources live in ``docs/source/``:

.. code-block:: text

   docs/source/
   ├── index.rst                 # Main documentation page
   ├── installation.rst          # Installation instructions
   ├── usage.rst                 # Usage guide, linking the pages below
   ├── usage/                    # One page per topic of the usage guide
   ├── architecture.rst          # Architecture and new downloaders
   ├── api_ref.rst               # API reference
   ├── datasets/
   │   ├── overview.rst          # Queryable table of every dataset
   │   ├── vision.rst            # Vision datasets
   │   ├── audition.rst          # Audition datasets
   │   ├── video.rst             # Video datasets
   │   └── vision/
   │       ├── digiface1m72.rst
   │       └── mydataset.rst     # Your dataset docs
   └── auto_examples/            # Sphinx-Gallery examples, generated

Documentation build
^^^^^^^^^^^^^^^^^^^

Build the HTML documentation and open it in your browser:

.. code-block:: bash

   uv run make -C docs clean html
   
   # View in browser
   open docs/build/html/index.html  # macOS
   xdg-open docs/build/html/index.html  # Linux

Documentation format
^^^^^^^^^^^^^^^^^^^^

Write documentation in **reStructuredText** (.rst):

.. code-block:: rst

   Section Title
   =============
   
   Subsection
   ----------
   
   Code example:
   
   .. code-block:: python
   
      from dnndatasets.api import MyDatasetDownloader
      
      downloader = MyDatasetDownloader()
      result = downloader.download()
   
   Important note:
   
   .. note::
      This is an important note.
   
   Warning:
   
   .. warning::
      This operation requires 50GB of disk space.
   
   Links:
   
   - External: `PyTorch <https://pytorch.org>`_
   - Internal: :doc:`usage`
   - Function: :func:`dnndatasets.api.verify_manifest`
   - Class: :class:`dnndatasets.api.ImageNet1KDownloader`

Pull request process
--------------------

Branch
^^^^^^

Create a branch for your change:

.. code-block:: bash

   git checkout -b feature/add-mydataset
   # or
   git checkout -b fix/issue-123

Name your branch after the kind of change:

- ``feature/description`` - New features
- ``fix/description`` - Bug fixes
- ``docs/description`` - Documentation
- ``refactor/description`` - Code refactoring

Changes
^^^^^^^

On your branch:

- Write code following style guide
- Add tests
- Update documentation
- Commit with clear messages

Commit messages
^^^^^^^^^^^^^^^

Use the **conventional commits** format:

.. code-block:: text

   <type>(<scope>): <subject>
   
   <body>
   
   <footer>

Types:

- ``feat``: New feature
- ``fix``: Bug fix
- ``docs``: Documentation
- ``style``: Code style (formatting)
- ``refactor``: Code refactoring
- ``test``: Adding tests
- ``chore``: Maintenance

Examples:

.. code-block:: bash

   git commit -m "feat(vision): add MyDataset downloader"
   git commit -m "fix(registry): handle missing dataset info"
   git commit -m "docs(usage): add example for subset downloads"

Push and pull request
^^^^^^^^^^^^^^^^^^^^^

Push your branch to your fork:

.. code-block:: bash

   git push origin feature/add-mydataset

Then go to GitHub and open a pull request with:

**Title**: Clear, concise description

.. code-block:: text

   Add MyDataset downloader with category support

**Description**: Use the template

.. code-block:: markdown

   ## Description
   Adds downloader for MyDataset with support for categorical subsets.
   
   ## Type of Change
   - [ ] Bug fix
   - [x] New feature
   - [ ] Documentation update
   - [ ] Other (please describe)
   
   ## Checklist
   - [x] Code follows style guide
   - [x] Tests added and passing
   - [x] Documentation updated
   - [x] CHANGES.rst updated
   - [x] All tests pass locally
   
   ## Related Issues
   Closes #123
   
   ## Testing
   Tested with:
   - Full dataset download
   - Subset by category
   - Multiple splits

Code review
^^^^^^^^^^^

During review:

- Address reviewer feedback
- Make requested changes
- Push updates to your branch
- We merge the PR once it is approved

Help
----

If you get stuck, we are happy to help.

Resources
^^^^^^^^^

- **Documentation**: https://VCCN-lab.github.io/dnndatasets
- **Issues**: https://github.com/VCCN-lab/dnndatasets/issues

Questions
^^^^^^^^^

When you ask a question, please:

1. **Search existing issues** first
2. **Provide context**: What are you trying to do?
3. **Include code**: Minimal reproducible example
4. **Show what you tried**: What have you already attempted?
5. **Include errors**: Full error messages and tracebacks

**Example question**:

.. code-block:: markdown

   ## Problem
   I'm trying to add a new dataset downloader for XYZ dataset, but I'm not sure
   how to handle the non-standard file structure.
   
   ## What I've tried
   I've implemented the basic download() method following the ImageNet example,
   but the dataset has a nested directory structure that doesn't match BIDS.
   
   ## Code
   ```python
   def _organize_dataset(self, dataset_dir):
       # How to handle this structure?
       # dataset/
       #   category1/
       #     subcategory1/
       #       images/
   ```
   
   ## Question
   What's the best way to flatten this into the BIDS stimuli/ structure?

Community guidelines
^^^^^^^^^^^^^^^^^^^^

We ask everyone in the project to:

- Be respectful and constructive
- Welcome newcomers
- Assume good intentions
- Focus on the code, not the person
- Give credit where due

License
-------

By contributing, you agree that your contributions will be licensed under the same license as the project (check LICENSE file).