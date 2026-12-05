This page shows you how a set records the way it was built, and how to
use that record to describe the set in a paper or rebuild it. A list
of classes alone leaves out the selection method, the seed and the
source splits the items came from. Every set therefore records the
specification it was built from. ``dataset_description.json`` carries
two sections for this, ``SubsetInfo`` and ``GeneratedBy``, and a set
read from the Hugging Face Hub a third, ``SourceVersion``. You can also
put a finished set under version control to record later changes to
it.

The gallery example
:ref:`sphx_glr_auto_examples_records_plot_provenance_version_control.py`
builds a Food-101 set, prints its ``SubsetInfo`` and ``GeneratedBy``,
and places it under DataLad version control.

Subset information
------------------

``SubsetInfo`` records your request: the selection mode and seed, the
number of categories and files per category, the splits and any split
ratios, the hierarchy query or semantic groups where you used one,
anything excluded, and the categories the selection resolved to. Here
is the record of
``ds-imagenet1k_split-train+validation_cat-3_fpc-3_stream``, the set
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_multisplit.py`
writes:

.. code-block:: json

   "SubsetInfo": {
     "SelectionMode": "sequential",
     "RandomSeed": 42,
     "FilesPerCategory": 3,
     "Splits": ["train", "validation"],
     "Categories": ["n01440764", "n01443537", "n01484850"],
     "Streaming": true,
     "SplitOrigin": {"train": "source:train",
                     "validation": "source:validation"},
     "ItemSelection": "source-order",
     "CategoryIds": [0, 1, 2]
   }

``Categories`` is the request, and ``CategoryIds`` the classes it
resolved to. ``ItemSelection`` records how the items of each class
were chosen: ``seeded`` where they were drawn under ``random_seed``,
and ``source-order`` where they are the first the source yielded, as
in a streamed read. The two give different sets, and neither rebuilds
the other. ``load_dataset_info(dataset_dir).subset_info`` returns the
section as a dictionary.

Split origin
^^^^^^^^^^^^

``SplitOrigin`` names the origin of each requested split. A requested
split is read from the source split of the same name, so
``source:validation`` is the publisher's own validation split. A split
cut here from the source's own pool is ``constructed:ratio``, or
``constructed`` where no ratios were given (see
:ref:`ratio-partitioning`). The code that read or cut a split writes
its entry. A split that was neither published nor cut gets no entry,
and a source that accepts ``splits`` without acting on them records
nothing.

For a source that publishes splits, ``SplitRatios`` distributes
``FilesPerCategory`` across the source's own splits. For example, 4
items per class at 0.75/0.25 takes 3 from the source's train split and
1 from its test split, as the provenance gallery example records. The
two are disjoint because the source's splits are.

Generator record
----------------

``GeneratedBy`` names the software and keeps the configuration under
the Python parameter names you gave it. You can pass the values back
as keyword arguments to rebuild the set. The entry below is shortened;
the written ``Configuration`` holds every field of the subset
configuration.

.. code-block:: json

   "GeneratedBy": [{
     "Name": "DNNDatasets",
     "Version": "0.1.dev423+ge08765767.d20261204",
     "CodeURL": "https://github.com/VCCN-lab/dnndatasets",
     "ConfigurationClass": "ImageNet1KSubsetConfig",
     "Configuration": {"categories": ["n01440764", "n01443537", "n01484850"],
                       "files_per_category": 3,
                       "splits": ["train", "validation"],
                       "streaming": true,
                       "random_seed": 42}
   }]

``Version`` is the version of the installed package that wrote the
set.

Source revision
---------------

A dataset on the Hugging Face Hub is a git repository: its identifier
names a place, not a version. For those sources the record carries the
commit the download read:

.. code-block:: json

   "SourceVersion": {
     "RepoId": "ILSVRC/imagenet-1k",
     "Revision": "49e2ee26f3810fb5a7536bbf732a7b07389a47b5",
     "RepoType": "dataset",
     "Host": "https://huggingface.co"
   }

The revision is resolved once per download and used for every split.
To rebuild a set as it was, pass the revision its record names:

.. code-block:: python

   from dnndatasets.api import DownloadConfig, ImageNet1KDownloader

   config = DownloadConfig(
       data_dir='./datasets',
       revision='49e2ee26f3810fb5a7536bbf732a7b07389a47b5',
   )
   ImageNet1KDownloader(config=config).download()

If you name a revision behind the current one, you get a warning that
the rebuild reads an older state of the source. Five sources are read
from the Hub: ImageNet-1K, Food-101, ESC-50, HMDB51 and UCF101. The
other eight are fetched from their publishers. They are not
repositories, declare no ``RepoId``, and record no ``SourceVersion``.

Version control
---------------

Set ``version_control=True`` to put the finished set under DataLad
version control and record later changes to it. Use it for a set you
edit after building it, for example by removing stimuli that fail a
quality check, or for a set several people share and need to know the
state an analysis read.

.. note::

   Version control needs the ``version-control`` extra and the
   ``git-annex`` binary, which pip cannot install.

.. warning::

   A set below ``/tmp``, ``/var/tmp``, ``/dev/shm`` or ``/scratch`` is
   refused. DataLad looks for an enclosing repository above a dataset
   and initializes what it finds. Versioning a set in a directory
   shared with other accounts can therefore turn that shared directory
   into a git repository for everyone on the machine. Nesting the set
   deeper does not help, because the search continues upwards. Put the
   set under a directory of your own.

Turn it on in the download configuration:

.. code-block:: python

   config = DownloadConfig(data_dir="./data", version_control=True)

The layout, events files and description go into git, where you can
read their history. The stimulus files go into git-annex, which
records a checksum for each without committing its bytes. The commit
message carries the generating configuration. No source URL is
registered in the annex.
