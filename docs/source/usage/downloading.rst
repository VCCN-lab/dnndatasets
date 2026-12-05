Download behavior
=================

This page covers the ``DownloadConfig`` settings that control a
download once you have fixed your selection: the directories for sets
and fetched archives, the handling of an existing set, integrity
checks, printed output, and streaming or bulk retrieval. For each
setting it explains when to change it and the files it writes.

Data directory
--------------

``data_dir`` is the directory sets are written under, by default
``./dnndatasets`` in the current working directory. Each set is a
subdirectory named after its selection (see :doc:`layout`), so one
data directory holds many sets side by side. Set your own data
directory for a shared storage volume that several projects read, a
fast local disk for training, or a large external volume for a dataset
such as ImageNet-1K:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, create_dataset_downloader
   from dnndatasets.builtin import register_builtin_datasets

   register_builtin_datasets()

   config = DownloadConfig(data_dir='/data/datasets')
   downloader = create_dataset_downloader('food101', config=config)
   result = downloader.download()

   print(result['dataset_dir'])  # /data/datasets/ds-food101_...

To see the directory a download will write before anything is
fetched, call ``downloader.get_dataset_dir()``.

Cache directory
---------------

A source published as archives, such as DigiFace-1M, FSD50K or
Natural-Sounds-165, is fetched whole before the selected files are
extracted. ``cache_dir`` names the directory those archives are kept
in. If you leave it unset, each dataset uses a location of its own:
the DigiFace sets use ``_cache`` under the data directory, and FSD50K
and Natural-Sounds-165 use ``./dnndatasets/cache/<dataset>`` in the
current working directory. Every set built with the same cache
directory reads the archives from there, and a second subset of one
archive fetches nothing.

The example below builds two DigiFace-1M72 subsets from one cached
archive:

.. code-block:: python

   from dnndatasets.api import DigiFace1M72SubsetConfig, DownloadConfig
   from dnndatasets.api import create_dataset_downloader

   # First download: fetches archive 1 and caches it
   config1 = DownloadConfig(
       cache_dir='/cache',
       data_dir='/data',
       subset_config=DigiFace1M72SubsetConfig(
           digiface72_subsets=[1], num_identities=500,
       ),
   )
   create_dataset_downloader('digiface1m72', config=config1).download()

   # Second download: a different subset of the same archive
   config2 = DownloadConfig(
       cache_dir='/cache',  # Same cache directory
       data_dir='/data',
       subset_config=DigiFace1M72SubsetConfig(
           digiface72_subsets=[1], num_identities=1000,
       ),
   )
   create_dataset_downloader('digiface1m72', config=config2).download()  # Reads archive 1 from the cache

A source read from the Hugging Face Hub, such as ImageNet-1K or
Food-101, is fetched through the Hugging Face ``datasets`` library. A
streamed read, ImageNet-1K's default, fetches no archive and leaves
nothing in the cache to reuse.

In the gallery, the four DigiFace examples, starting with
:ref:`sphx_glr_auto_examples_vision_plot_digiface_basic.py`, share one
cache directory: the first fetches the archive and the others read it
from the cache.
:ref:`sphx_glr_auto_examples_audition_plot_fsd50k_multilabel.py` and
:ref:`sphx_glr_auto_examples_audition_plot_natural_sounds_165.py` do
the same for their archives.

Existing sets
-------------

A download refuses to write into a directory that already holds a
set. ``force_download`` sets how an existing set is handled:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - Behavior when the set's directory already holds a set
   * - ``False`` (default)
     - Raises ``FileExistsError``, naming the directory and saying if the
       set in it is complete.
   * - ``True``
     - Downloads again into the directory without asking, overwriting
       the files already there.
   * - ``None``
     - Asks on the terminal, ``Continue anyway? [y/N/q]``: ``y``
       downloads again, ``n`` or an empty answer skips the download,
       and ``q`` stops with ``KeyboardInterrupt``.

Use ``force_download=True`` for a set whose files were damaged or
whose download was interrupted. A set with a different selection does
not need it: its directory name differs, and it is written beside the
existing set.

.. code-block:: python

   config = DownloadConfig(force_download=True)
   downloader = create_dataset_downloader('food101', config=config)
   result = downloader.download()  # Overwrites an existing set

Integrity verification
----------------------

Where a source publishes checksums for its files, as FSD50K does with
MD5 sums on its Zenodo record, each fetched file's hash is compared
with the published one. A mismatch raises an error naming the file and
the published hash. ``verify_integrity=False`` turns the comparison
off. The comparison runs in four steps:

1. The file is downloaded.
2. Its hash is computed, with MD5 unless the source names another
   algorithm.
3. The hash is compared with the published one.
4. A mismatch raises an error; a match lets the extraction proceed.

Integrity checks are on by default, shown here for FSD50K:

.. code-block:: python

   config = DownloadConfig(verify_integrity=True)  # Default
   downloader = create_dataset_downloader('fsd50k', config=config)
   result = downloader.download()

Whatever the source, every set also records the SHA-256 of each file
it holds in ``checksums.tsv``. You can check the set against it later
with ``verify_manifest`` (see :ref:`checksums-manifest`).

The gallery example
:ref:`sphx_glr_auto_examples_audition_plot_fsd50k_multilabel.py`
checks the FSD50K ground truth and audio archives against the
published MD5 sums.

Progress output
---------------

``show_progress`` controls the progress bars drawn while files are
fetched, and ``verbose`` the status messages printed along the way.
You set them independently. For scripts, batch jobs and CI pipelines
whose output goes to a log file, turn the bars off; for a fully quiet
run, turn off both:

.. code-block:: python

   # Status messages without progress bars, for a log file
   config = DownloadConfig(show_progress=False, verbose=True)

   # No output at all
   config = DownloadConfig(show_progress=False, verbose=False)

The gallery examples set ``show_progress=False``, and the streamed
ImageNet-1K examples also ``verbose=False``. Their pages then show
only the output each example prints itself.

Streaming and bulk retrieval
----------------------------

A source is read in one of two ways. **Bulk** retrieval fetches a split
or an archive whole and selects from it. **Stream** retrieval reads
items one at a time and stops once your selection is complete. A
Hugging Face mirror can serve either. The archive-published datasets
must be fetched whole, as must the published indexes of AudioSet and
VGGSound. Each dataset declares the modes it supports, and you choose
one with ``mode``:

.. code-block:: python

   config = DownloadConfig(data_dir="./data", mode="stream")

Stream when you want a small selection from a large split, such as a
few validation images per class from ImageNet-1K: only the items read
are transferred. Fetch in bulk for a large selection, or for one drawn
at random from a whole split. A mode the source does not support is
refused before anything is written, and the error names the modes it
does support. If you leave ``mode`` unset, the dataset's first declared
mode is used. A streamed set carries ``stream`` in its directory name.

The modes each dataset supports, the default first:

=================== ==================
Dataset             Retrieval
=================== ==================
imagenet1k          stream, bulk
food101             bulk, stream
vggsound            bulk
audioset            bulk
esc50               bulk
fsd50k              bulk
natural-sounds-165  bulk
ecoset              bulk
things              bulk
digiface1m5         bulk
digiface1m72        bulk
hmdb51              bulk
ucf101              bulk
=================== ==================

ecoset, THINGS, HMDB51 and UCF101 are bulk sources read selectively.
Each is one zip archive: its directory is read first, and then only the
selected entries are fetched by HTTP byte range.

In the gallery,
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_basic.py` and
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_multisplit.py`
stream from ImageNet-1K, the Food-101 examples read their split in
bulk, and :ref:`sphx_glr_auto_examples_video_plot_ucf101_classes.py`
reads four UCF101 classes from a 7 GB archive by byte range.
