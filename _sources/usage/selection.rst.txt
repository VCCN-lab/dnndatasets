Item selection
==============

A subset configuration sets how many categories and items a set
holds. This page covers the items themselves: the reference that ties
each one to its source, keeping the items or classes of an earlier set
out of a new one, the seed's role within a class, choosing ImageNet-1K
classes from the WordNet hierarchy, and cutting a source without
published splits into splits.

Item references
---------------

Every events row carries ``source_ref``, the item's place in the
source. It lets you trace an item after it has been renamed and copied
into a set, and it is the value an exclusion matches against. The form
of the reference follows the way the source publishes its items, and
each dataset declares its form as ``source_ref_form``:

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Form
     - Example
     - Datasets
   * - ``split-position``
     - ``train:4193``
     - ImageNet-1K, Food-101
   * - ``archive-path``
     - ``train/0001_man/bing_man_0275.jpg``
     - ecoset, THINGS, HMDB51, UCF101
   * - ``published-filename``
     - ``1-137-A-32.wav``
     - ESC-50, FSD50K, Natural-Sounds-165
   * - ``segment-reference``
     - ``--4gqARaEJE@0.0-10.0``
     - AudioSet, VGGSound
   * - ``identity-path``
     - ``000001/00.jpg``
     - DigiFace-1M5, DigiFace-1M72

A position is only meaningful against the revision it was read at.
The sources that use positions therefore record ``SourceVersion`` (see
:doc:`provenance`). A filename does not depend on a revision, and the
publisher-fetched datasets need none to make their references
readable.

Item exclusion
--------------

Two sets drawn from one source overlap by chance. A training set and
an evaluation set, or two stimulus sets you want to compare, usually
must not share items. ``exclude_items_from`` reads the items an
earlier set holds from its events files and leaves them out of the new
set:

.. code-block:: python

   from dnndatasets.api import ImageNet1KSubsetConfig

   second = ImageNet1KSubsetConfig(
       num_categories=10,
       files_per_category=20,
       exclude_items_from='./datasets/ds-imagenet1k_split-train_cat-10_fpc-20_stream',
   )

To name references directly, pass them to ``exclude_items`` in the
``source_ref`` form above. Items are dropped before the per-class
quota is drawn, so a request for twenty still yields twenty wherever
the class has enough left.

Seven datasets support item exclusion: ImageNet-1K, Food-101, ecoset,
AudioSet, VGGSound, HMDB51 and UCF101. They settle their candidate
list before reading anything. The other six (ESC-50, FSD50K,
Natural-Sounds-165, THINGS and both DigiFace sets) choose items inside
the loop that extracts them, with no list to filter. They raise an
error on such a request, naming ``exclude_existing_dataset``.

If the earlier set recorded a different source revision from the one
this download reads, you get a warning: the same position may name a
different item.

Excluding classes and identities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To keep out an earlier set's *categories* or *identities*, use
``exclude_existing_dataset``. It reads the classes an existing set
holds and draws the new set from the others. An open-set evaluation
needs exactly this: test identities the model never saw in training.
Different seeds alone do not guarantee different classes.

The example below draws a DigiFace-1M72 test set whose identities do
not appear in an earlier training set:

.. code-block:: python

   from dnndatasets.api import get_digiface1m72_config

   test_config = get_digiface1m72_config(
       subsets=[1], n_ids=2, files_per_identity=3, random_seed=100,
       exclude_existing_dataset='./data/train/ds-digiface1m72_subset-1_ids-3_fpc-5',
   )

In the gallery,
:ref:`sphx_glr_auto_examples_vision_plot_digiface_verification.py`
builds a test set whose identities are disjoint from the training
set's, and
:ref:`sphx_glr_auto_examples_vision_plot_digiface_imbalanced.py` builds
the two parts of a skewed pool from different identities.
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_heldout.py` and
:ref:`sphx_glr_auto_examples_vision_plot_food101_heldout.py` build
held-out pools from disjoint category lists.

Item selection within a class
-----------------------------

For the two Hub-backed vision datasets read in bulk, ``random_seed``
picks the *items* taken from each class as well as the classes. The
positions are drawn per class from the labels of the split, before any
image is read. Two runs with one seed take the same items, and two
seeds take different ones. A configuration without a seed draws under
the key ``None`` and also takes the same items on every run. A
streamed split, ImageNet-1K's default, is read in the source's order
whatever the seed.

ecoset, HMDB51 and UCF101 read their archive's index before fetching
anything. They too hold each class's members as a list and draw from
it with the seed.

The AudioSet and VGGSound indexes are taken in published order up to
each class's quota, not drawn at random. For VGGSound the seed picks
the categories kept when ``num_categories`` is set, not the segments.
The remaining datasets take items in the order they are read.

The gallery example
:ref:`sphx_glr_auto_examples_vision_plot_digiface_fewshot.py` builds
1-, 3- and 5-shot sets of the same identities; DigiFace takes images
in archive order, so each smaller set is contained in the larger ones.

WordNet class selection
-----------------------

You can choose ImageNet-1K categories by their place in the WordNet
hierarchy: every class below a node such as ``vehicle`` or ``dog``.
You can limit the query by depth, exclude categories, and spread the
draw across branches. The example below draws 37 classes below
``vehicle`` at most four levels down:

.. code-block:: python

   from dnndatasets.api import get_imagenet1k_wordnet_config

   config = get_imagenet1k_wordnet_config(
       parent_category="vehicle",
       max_depth=4,
       num_classes=37,
       selection_mode="random",
       random_seed=42,
   )

The hierarchy is derived at download time from the hypernym paths of
the 1000 ImageNet synsets in ``nltk``'s WordNet corpus. The corpus is
fetched once per machine where it is missing, and the derived table is
cached under the cache directory. Each class is recorded under one
canonical path, its longest. A class reachable only through a
secondary path does not count towards the ancestors on that path:
``vehicle`` has 66 classes beneath it, of which 5 lie within two
levels. Asking for more classes than a parent holds raises an error.
The parent appears in the directory name as ``node-vehicle``, and the
set carries the table its classes were drawn from under
``sourcedata/wordnet/``.

ImageNet-1K and Food-101 also define named semantic groups, which
``semantic_categories`` expands into the classes they hold: for
ImageNet-1K groups such as ``fish``, ``tools`` or ``vehicles``, and
for Food-101 groups such as ``seafood``, ``desserts`` or ``asian``. A
set selected by group carries ``group-`` in its directory name.

The gallery example
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_semantic.py` lists
the ImageNet-1K groups, streams the ``fish`` and ``tools`` groups, and
compares the two sets.

.. _ratio-partitioning:

Ratio partitioning
------------------

A source without published splits yields one pool. Name ``splits`` to
have that pool cut, as in this DigiFace-1M72 example:

.. code-block:: python

   from dnndatasets.api import DigiFace1M72SubsetConfig

   subset = DigiFace1M72SubsetConfig(
       num_identities=100,
       files_per_category=20,
       splits=["train", "validation"],
       split_ratios={"train": 0.8, "validation": 0.2},
       random_seed=42,
   )

Each identity is cut separately, and every identity appears in both
splits. Every item goes to exactly one split, so the cut discards none
of the items retrieved. The seed makes the cut reproducible. The
events files are written per split, and ``SplitOrigin`` records each
as ``constructed:ratio`` (see :doc:`provenance`).

If you name no splits, the pool stays uncut, with ``n/a`` in the
``split`` column and no ``SplitOrigin`` entry. Asking for more than one
split without ratios raises an error.
