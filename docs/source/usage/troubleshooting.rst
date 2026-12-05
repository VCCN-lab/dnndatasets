Troubleshooting
===============

This page helps you fix the errors you are most likely to meet, check
a download before it runs, and keep your sets rebuildable. The errors
a download raises name their cause and, where there is one, the
setting that fixes it.

Common issues
-------------

**Download fails with a network error**

Raise the number of retries and the timeout of each request:

.. code-block:: python

   from dnndatasets.api import DownloadConfig

   config = DownloadConfig(
       max_retries=5,
       timeout=600,  # 10 minutes
   )

**Dataset already exists**

A download raises ``FileExistsError`` when its directory already holds
a set (see :doc:`downloading`). You can fix it in three ways:

.. code-block:: python

   from dnndatasets.api import DigiFace1M72SubsetConfig, DownloadConfig

   # Download again into the same directory
   config = DownloadConfig(force_download=True)

   # Write to another data directory
   config = DownloadConfig(data_dir='./datasets_v2')

   # Change the selection, which changes the directory name
   config = DownloadConfig(
       subset_config=DigiFace1M72SubsetConfig(num_identities=3000),
   )

A set that differs from an existing one only in its seed or its
``sample_fraction`` has the same directory name. Give it a
``data_dir`` of its own.

**Insufficient disk space**

Build a smaller set first, with fewer categories, fewer files per
category and one split:

.. code-block:: python

   from dnndatasets.api import get_imagenet1k_config

   config = get_imagenet1k_config(
       categories=['n01440764', 'n01443537'],  # 2 categories
       files_per_category=100,                 # 100 images each
       splits=['train'],
   )

**Hash verification fails**

A fetched file does not match the checksum its source publishes. Fetch
it again, with verification still on:

.. code-block:: python

   config = DownloadConfig(verify_integrity=True, force_download=True)

**A gated source refuses the download**

ecoset and the full THINGS edition need a password, passed as
``DownloadConfig(password=...)``. Without it, a download raises
``DatasetAccessError`` before any request, naming the page where you
accept the terms. The gallery example
:ref:`sphx_glr_auto_examples_vision_plot_ecoset_gated.py` shows the
refusal. ImageNet-1K needs a Hugging Face token once you have accepted
its terms, passed as ``DownloadConfig(auth_token=...)`` or
``--auth-token``, or set in ``HF_TOKEN``.

Download status
---------------

Before anything is fetched, a downloader can tell you the directory it
will write and report a set already there:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, create_dataset_downloader
   from dnndatasets.builtin import register_builtin_datasets

   register_builtin_datasets()

   config = DownloadConfig(data_dir='./datasets')
   downloader = create_dataset_downloader('food101', config=config)

   print(f"Will download to: {downloader.get_dataset_dir()}")
   if downloader.is_downloaded():
       print("A set is already there")
   else:
       result = downloader.download()

``verify_manifest`` checks a finished set against the checksums it was
written with (see :ref:`checksums-manifest`).

Best practices
--------------

We recommend the following:

1. **Start small.** Build a set of a few categories and a few files
   per category, check it, then build the full one.
2. **Use the configuration helpers.** ``get_imagenet1k_config``,
   ``get_food101_config`` and ``get_digiface1m72_config`` fill in the
   dataset's defaults and check the arguments.
3. **Share one cache.** With one ``cache_dir`` for every set built from
   an archive-published source, each archive is fetched once.
4. **Set a seed.** ``random_seed`` makes a random selection repeat,
   and is recorded in the set's ``SubsetInfo``.
5. **Keep integrity checks on.** Keep ``verify_integrity=True``, and
   check a copy of a set against its ``checksums.tsv`` before you use
   it.

Help
----

If your problem is not covered here:

1. Search the `GitHub issues <https://github.com/VCCN-lab/dnndatasets/issues>`_.
2. Run the download with ``verbose=True`` and ``show_progress=True``
   to print each step it takes.
3. Open an issue with your configuration, the full error message and
   the output of ``dnndatasets --version``.
