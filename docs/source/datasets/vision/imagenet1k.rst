ImageNet-1K
===========

ImageNet-1K is the ILSVRC-2012 benchmark of 1,000 object categories,
each a WordNet synset. You can use it to train and evaluate
object-recognition networks, or to build object stimulus sets grouped
by meaning.

The release holds 1,281,167 training, 50,000 validation and 100,000
test images. The categories cover animals, plants, artifacts, food and
natural formations. Their place in the WordNet hierarchy lets you
select them by semantic group or by WordNet node.

:Source: `image-net.org <https://image-net.org/>`_
:Retrieved from: ``ILSVRC/imagenet-1k`` on the Hugging Face Hub, at a
   recorded revision
:License: ImageNet Terms of Access, non-commercial research only
   (`terms <https://www.image-net.org/download.php>`_)
:Size: ~150 GB
:Samples: 1,431,167
:Classes: 1,000
:Splits: ``train``, ``validation``, ``test``; the test labels are
   withheld

Access
------

.. note::

   The mirror is gated. Before your first download, log in to Hugging
   Face, accept the terms on
   `ILSVRC/imagenet-1k <https://huggingface.co/datasets/ILSVRC/imagenet-1k>`_
   and create an access token.

Pass the token as ``DownloadConfig(auth_token=...)``, or set it in the
``HF_TOKEN`` environment variable, which is read when ``auth_token``
is unset. On the command line, ``--auth-token`` sets
``DownloadConfig.auth_token``; without it, ``HF_TOKEN`` is read. The
configured token is sent with each ``load_dataset`` call and with the
Hub request that resolves the source revision. Every other dataset
refuses ``--auth-token``.

.. warning::

   A token given to ``--auth-token`` appears in the shell history and
   the process list. A token set in ``HF_TOKEN``, for example by a
   profile your shell reads, stays out of both. The command never
   prints the token.

You can read a split in one of two retrieval modes:

- Streaming is the default, and the dataset's first declared mode. It
  reads the split row by row from the mirror, writes only the images
  you selected, and stops once every selected category has its images.
- Bulk retrieval (``streaming=False`` or ``DownloadConfig(mode="bulk")``)
  materializes the whole split in a cache first: ``HF_DATASETS_CACHE``
  when it is set, otherwise ``DownloadConfig.cache_dir``, otherwise
  ``_cache`` inside the set's directory.

The training split holds most of the 150 GB. Bulk retrieval suits
large selections and repeated draws from one cached split.
:doc:`../../usage/downloading` describes both modes.

Every split of a download is read at one revision of the mirror. The
revision is resolved when the download starts and recorded as
``SourceVersion`` in ``dataset_description.json``. To read an earlier
revision, pass ``DownloadConfig(revision=...)`` (see
:doc:`../../usage/provenance`).

Download
--------

To stream three categories named by WordNet synset, with three
validation images each, list the synsets in ``categories``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from dnndatasets.api import (
             DownloadConfig, ImageNet1KDownloader, ImageNet1KSubsetConfig,
         )

         config = DownloadConfig(data_dir="./data", auth_token="<your token>")
         config.subset_config = ImageNet1KSubsetConfig(
             categories=["n01440764", "n01443537", "n02085620"],
             files_per_category=3,
             splits=["validation"],
         )
         result = ImageNet1KDownloader(config=config).download()
         print(result["num_images"], result["categories"])

      The result holds ``dataset_dir``, ``num_images``,
      ``skipped_entries`` (rows the mirror could not yield as a JPEG),
      ``num_categories``, ``categories`` (the published class names
      taken), ``splits`` and ``num_stimuli``.

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         # HF_TOKEN holds the token
         dnndatasets download imagenet1k \
             --categories n01440764,n01443537,n02085620 \
             --n-per-category 3 --splits validation

      ``--auth-token`` passes the token on the command line; without
      it, ``HF_TOKEN`` is read. ``--categories`` takes synsets, and
      ``--n-categories`` counts categories from label 0 upwards.
      ``--n-per-category`` sets the images per category and split,
      and ``--splits`` defaults to ``train``. The command streams.
      Without ``--categories``, an unset count takes the defaults of
      ``get_imagenet1k_config``: 30 categories at 72 images each.

With no selection, the downloader streams the first 30 categories
(labels 0 to 29) of the ``train`` split, with every image they hold,
and writes them to ``ds-imagenet1k_split-train_cat-30_stream``.

Selection parameters
--------------------

You choose categories and images with the fields of
``ImageNet1KSubsetConfig``. When you give more than one way of naming
categories, the first of these wins: ``category_ids``,
``category_names``, ``categories``, ``semantic_categories``,
``parent_category``, and otherwise a count.

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - Parameter
     - Default
     - Meaning
   * - ``splits``
     - ``None``
     - Splits to read, from ``train``, ``validation`` and ``test``.
       Unset, the splits ``split_ratios`` names are read, and with
       neither, ``train``. Any other name, ``val`` among them, raises
       ``ValueError``. A single ``split`` is read as ``splits``.
   * - ``categories``
     - ``None``
     - Categories as WordNet synsets (``n01440764``), published class
       names or indices, mixed.
   * - ``category_ids``
     - ``None``
     - Category indices, 0 to 999.
   * - ``category_names``
     - ``None``
     - Class names written exactly as ImageNet-1K publishes them
       (``"tabby, tabby cat"``).
   * - ``semantic_categories``
     - ``None``
     - Semantic groups whose categories are taken (see
       `Semantic groups`_).
   * - ``num_categories``
     - ``None``
     - Number of categories, 1 to 1,000, when none are listed; 30
       when unset. Given beside a list, it must equal the number
       listed.
   * - ``category_selection_mode``
     - ``"sequential"``
     - How a count is filled: ``"sequential"`` takes the lowest
       labels, ``"random"`` a draw under ``random_seed``. Beneath a
       WordNet node, ``"depth_first"`` and ``"breadth_first"`` are
       accepted too.
   * - ``random_seed``
     - ``None``
     - Seeds the ``"random"`` category draw and, in bulk mode, the
       draw of images within each category. The categories are drawn
       with a generator of their own, so Python's global ``random``
       state is left as it was.
   * - ``files_per_category``
     - ``None``
     - Images taken from each category in each split; every image when
       unset.
   * - ``split_ratios``
     - ``None``
     - Each split's share of ``files_per_category``
       (see `Multiple splits`_).
   * - ``total_files``
     - ``None``
     - Cap on the images written across all splits together.
   * - ``streaming``
     - ``None``
     - ``True`` streams, ``False`` reads in bulk; unset, the split is
       streamed.
   * - ``parent_category``
     - ``None``
     - WordNet node whose classes are the candidates (see
       `WordNet node selection`_).
   * - ``max_depth``
     - ``None``
     - Deepest level beneath ``parent_category`` a class may sit at.
   * - ``exclude_categories``
     - ``None``
     - WordNet nodes whose classes are not candidates.
   * - ``exclude_content_types``
     - ``None``
     - Class names or WordNet nodes whose classes are removed from the
       selection, matched whole.
   * - ``minimize_overlap``
     - ``None``
     - With ``"random"``, draws branch by branch beneath the node.
   * - ``exclude_existing_dataset``
     - ``None``
     - An earlier ImageNet-1K set whose categories are left out of a
       counted selection, with or without a WordNet node. A listed
       category the set holds raises ``ValueError`` (see
       `Held-out categories`_).
   * - ``exclude_items``
     - ``None``
     - Images to leave out, as ``<split>:<position>`` (``train:4193``).
   * - ``exclude_items_from``
     - ``None``
     - One or more earlier sets whose images are left out, read from
       their events files.

A category name, synset or index that ImageNet-1K does not publish
raises ``ValueError``. Names must match a published class name whole.
``ImageNet1KDownloader().get_category_names()`` returns the published
names in label order. Resolving a name reads them from the mirror; a
selection given only as synsets or indices resolves without contacting
it.

``sample_fraction`` is refused: a stream chooses its images while
reading and never holds a category's size. Excluded images are dropped
before a category's images are counted, in either mode. See
:doc:`../../usage/selection` for item references and exclusion across
all datasets, and :doc:`../../usage/configuration` for the
``DownloadConfig`` fields.

Configuration helpers
^^^^^^^^^^^^^^^^^^^^^

``get_imagenet1k_config`` builds a ``DownloadConfig`` for you. It takes
``data_dir`` and the category, split, seed and retrieval fields above.
It does not take ``total_files``, the WordNet fields or the
exclusions. Its defaults differ from those of the subset
configuration:

.. list-table::
   :header-rows: 1
   :widths: 28 26 46

   * - Parameter
     - Default
     - Meaning
   * - ``data_dir``
     - ``"./dnndatasets"``
     - Where the set is written.
   * - ``splits``
     - ``["train", "validation"]``
     - Splits to read.
   * - ``streaming``
     - ``True``
     - Streams each split.
   * - ``num_categories``
     - ``30``
     - Applied when no categories are listed.
   * - ``files_per_category``
     - ``72``
     - Applied when no categories are listed; listed categories take
       every image unless a number is given.

The helper takes no token. Set ``config.auth_token`` on the
configuration it returns, or set ``HF_TOKEN``. To take three
categories by their published names, 100 training images each, pass
``category_names``:

.. code-block:: python

   from dnndatasets.api import ImageNet1KDownloader, get_imagenet1k_config

   config = get_imagenet1k_config(
       category_names=[
           "goldfish, Carassius auratus",
           "tabby, tabby cat",
           "cheeseburger",
       ],
       files_per_category=100,
       splits=["train"],
   )
   config.auth_token = "<your token>"
   ImageNet1KDownloader(config=config).download()

``get_imagenet1k_wordnet_config`` is described under
`WordNet node selection`_.

Semantic groups
^^^^^^^^^^^^^^^

``semantic_categories`` takes every category in one or more named
groups. A category belongs to a group when the group's WordNet synset
is one of its ancestors; ``inanimate`` is every category outside
``animate``. A name that is not a group raises ``ValueError``.
``ImageNet1KDownloader().get_available_semantic_categories()`` lists
the groups with their descriptions.

.. list-table::
   :header-rows: 1
   :widths: 18 42 20 20

   * - Group
     - Members
     - WordNet synset
     - Categories
   * - ``animate``
     - Organisms: animals, plants, fungi and people
     - ``organism.n.01``
     - 410
   * - ``inanimate``
     - Every category outside ``animate``
     - outside ``organism.n.01``
     - 590
   * - ``animals``
     - Animals
     - ``animal.n.01``
     - 398
   * - ``mammals``
     - Mammals
     - ``mammal.n.01``
     - 218
   * - ``birds``
     - Birds
     - ``bird.n.01``
     - 59
   * - ``fish``
     - Fish
     - ``fish.n.01``
     - 16
   * - ``insects``
     - Insects
     - ``insect.n.01``
     - 27
   * - ``plants``
     - Plants; fungi are not plants here
     - ``plant.n.02``
     - 2
   * - ``objects``
     - Artifacts, things that were made
     - ``artifact.n.01``
     - 522
   * - ``tools``
     - Tools
     - ``tool.n.01``
     - 14
   * - ``vehicles``
     - Vehicles
     - ``vehicle.n.01``
     - 67
   * - ``furniture``
     - Furniture
     - ``furniture.n.01``
     - 22
   * - ``scenes``
     - Geological formations
     - ``geological_formation.n.01``
     - 10
   * - ``buildings``
     - Buildings
     - ``building.n.01``
     - 14
   * - ``food``
     - Food, including prepared dishes
     - ``food.n.01``, ``food.n.02``
     - 48

To take every category of two groups, name them in
``semantic_categories``:

.. code-block:: python

   # Every vehicle and every piece of furniture, two validation images each
   config.subset_config = ImageNet1KSubsetConfig(
       semantic_categories=["vehicles", "furniture"],
       files_per_category=2,
       splits=["validation"],
   )

WordNet node selection
^^^^^^^^^^^^^^^^^^^^^^

``get_imagenet1k_wordnet_config`` chooses classes beneath a node of
the WordNet hierarchy, such as ``artifact``, ``living_thing``,
``animal`` or ``dog``. It returns a ``DownloadConfig`` whose subset
configuration carries the chosen ``category_ids`` together with the
query that chose them. Its defaults:

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Parameter
     - Default
     - Meaning
   * - ``parent_category``
     - required
     - The node. A name the hierarchy does not hold raises
       ``ValueError``.
   * - ``num_classes``
     - ``30``
     - Classes to choose. More than the node holds, after depth and
       exclusions, raises ``ValueError``.
   * - ``files_per_category``
     - ``50``
     - Images per class and split.
   * - ``selection_mode``
     - ``"random"``
     - ``"random"``; ``"sequential"``, the lowest labels;
       ``"depth_first"``, the deepest classes first;
       ``"breadth_first"``, the classes nearest the node first.
   * - ``max_depth``
     - ``None``
     - Deepest level beneath the node. A node whose classes all lie
       deeper raises ``ValueError``; the classes beneath
       ``living_thing`` lie three or more levels down.
   * - ``exclude_categories``
     - ``None``
     - Nodes whose classes are not candidates. A name the hierarchy
       does not hold raises ``ValueError``.
   * - ``exclude_content_types``
     - ``None``
     - Class names or nodes on a class's path (``animal``,
       ``person``, ``plant``, ``food``) whose classes are removed;
       the shortfall is filled from the remaining candidates. A name
       under which no class lies raises ``ValueError``.
   * - ``exclude_existing_dataset``
     - ``None``
     - An earlier ImageNet-1K set whose categories are not candidates.
   * - ``minimize_overlap``
     - ``True``
     - With ``"random"``, each draw picks a branch beneath the node at
       random and then a class from it, so the classes spread across
       branches.
   * - ``splits``, ``split_ratios``, ``streaming``
     - ``None``, ``None``, ``True``
     - As in the subset configuration.
   * - ``random_seed``
     - ``None``
     - Seeds the ``"random"`` draw and, in bulk mode, the image draw.

.. note::

   The first node query on a machine downloads the WordNet corpus,
   about 11 MB, and needs network access.

To draw classes from one branch, set ``parent_category`` and, to stay
near the node, ``max_depth``:

.. code-block:: python

   from dnndatasets.api import ImageNet1KDownloader, get_imagenet1k_wordnet_config

   # 20 classes at most two levels beneath 'dog', drawn under a seed
   config = get_imagenet1k_wordnet_config(
       parent_category="dog",
       num_classes=20,
       max_depth=2,
       files_per_category=10,
       splits=["validation"],
       random_seed=42,
   )
   config.auth_token = "<your token>"
   ImageNet1KDownloader(config=config).download()

The package does not ship the hypernym path of each of the 1,000
categories. The paths are derived the first time you query a node,
from the synsets recorded in ``dnndatasets.vision.imagenet1k_classes``
and from WordNet 3.0 through ``nltk``, and kept in the dataset's cache
directory. Where a synset has several equally long hypernym paths, the
one whose node names sort last is taken. WordNet singles none of them
out, and the choice decides which ancestors a category counts towards.
A set selected by node carries the table under ``sourcedata/wordnet/``,
with WordNet's license and a record of how it was built.
:doc:`../../usage/selection` covers WordNet class selection in more
detail.

Held-out categories
^^^^^^^^^^^^^^^^^^^

``exclude_existing_dataset`` leaves out the categories an earlier
ImageNet-1K set holds. They are read from the ``class_NNNN``
directories under its ``stimuli/``, in every split.

- A count is drawn from the categories the earlier set does not hold:
  beneath a WordNet node or, without one, from all 1,000 under
  ``category_selection_mode``. Where fewer candidates remain than the
  count asks for, the selection raises ``ValueError``.
- A listed selection (``categories``, ``category_ids``,
  ``category_names`` or ``semantic_categories``) is taken as listed
  and never padded. A listed category the earlier set holds raises
  ``ValueError`` naming it.

The parameter takes one directory. To avoid two earlier sets, build
the new set from a category list, such as ``category_ids`` naming the
categories neither holds.

To draw held-out classes for a second set, pass the first set's
``dataset_dir`` as ``exclude_existing_dataset``:

.. code-block:: python

   train = get_imagenet1k_wordnet_config(
       parent_category="animal", num_classes=50,
       files_per_category=20, splits=["train"], random_seed=42,
   )
   train.auth_token = "<your token>"
   train_result = ImageNet1KDownloader(config=train).download()

   heldout = get_imagenet1k_wordnet_config(
       parent_category="animal", num_classes=20,
       exclude_existing_dataset=train_result["dataset_dir"],
       files_per_category=10, splits=["validation"], random_seed=42,
   )

Disjoint categories do not rule out a shared image.
``exclude_items_from`` leaves out the images of an earlier set, and
:doc:`../../usage/comparison` describes the check for near-duplicates.

Multiple splits
^^^^^^^^^^^^^^^

``files_per_category`` applies to each split. With ``split_ratios``,
it becomes one budget per category, divided between the splits. Each
named split takes its share, truncated, and splits the ratios do not
name divide what remains. With ``splits`` unset, the ratios name the
splits read. A ratio naming a split that is not read, or a share below
one image, raises ``ValueError``.

.. note::

   The ``test`` split carries no labels, so a selection by category
   takes nothing from it.

To divide a budget of 100 images per category between training and
validation, give ``split_ratios``:

.. code-block:: python

   # 80 training and 20 validation images per category
   config.subset_config = ImageNet1KSubsetConfig(
       categories=["n01443537", "n01484850", "n02085620"],
       files_per_category=100,
       split_ratios={"train": 0.8, "validation": 0.2},
   )

Streaming and bulk
^^^^^^^^^^^^^^^^^^

The two retrieval modes take images differently:

- A stream is read in the mirror's order. The seed changes which
  categories a ``"random"`` count draws, and nothing else. Each
  category takes the first images the stream reaches, and a category
  holding fewer images than ``files_per_category`` ends with what it
  holds.
- Bulk retrieval reads the split's labels first and draws the images
  of each category under ``random_seed``, so two seeds give two draws.
  A category holding fewer images than you asked for raises
  ``ValueError``.

``SubsetInfo`` records which of the two applied (see
:doc:`../../usage/provenance`). To let the seed draw the images as
well as the categories, read in bulk with ``streaming=False``:

.. code-block:: python

   # Bulk: the seed draws the categories and the images
   config.subset_config = ImageNet1KSubsetConfig(
       num_categories=5,
       category_selection_mode="random",
       files_per_category=100,
       splits=["train"],
       streaming=False,
       random_seed=42,
   )

Directory name
--------------

A set is written to ``ds-imagenet1k`` followed by the entities below,
in this order. The splits and the category count are always written. A
field you leave unset is named with the value the download uses for
it.

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - Entity
     - Written when
     - Example
   * - ``split-``
     - Always; the splits read, joined with ``+`` in the order
       requested.
     - ``split-train+validation``
   * - ``node-``
     - The categories were chosen beneath a WordNet node; written
       without non-alphanumerics.
     - ``node-livingthing``
   * - ``group-``
     - ``semantic_categories`` is given; sorted and joined with ``+``.
     - ``group-birds+fish``
   * - ``cat-``
     - Always; the number of categories taken.
     - ``cat-30``
   * - ``fpc-``
     - ``files_per_category`` is given.
     - ``fpc-3``
   * - ``files-``
     - ``total_files`` is given and ``files_per_category`` is not.
     - ``files-500``
   * - ``stream``
     - The set was streamed.
     - ``stream``

.. note::

   ``random_seed`` and ``category_selection_mode`` are not written
   into the name. Give sets that differ only in them a ``data_dir``
   each.

:doc:`../../usage/layout` lists the entities of every dataset.

Events columns
--------------

Images are written under ``stimuli/<split>/class_<label>/``. Each is
named by its seven-digit position in the published split
(``0000123.jpg``). Every split gets one events file,
``events_<split>.tsv``, with its sidecar ``events_<split>.json``. Rows
are sorted by class and position.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - ``identity_folder``
     - The category directory, ``class_`` and the four-digit label
       (``class_0001``).
   * - ``label``
     - The category's index among the 1,000, 0 to 999.
   * - ``synset_id``
     - The category's WordNet synset (``n01443537``).
   * - ``category``
     - The class name ImageNet-1K publishes
       (``goldfish, Carassius auratus``); the sidecar's
       ``OriginalName`` is ``label``, what ImageNet-1K on Hugging Face
       calls it.
   * - ``split``
     - The split the image was read from.
   * - ``identifier``
     - The image's position in the published split, counted from zero.
   * - ``image``
     - The image's filename within ``identity_folder``.
   * - ``database``
     - ``ImageNet1K``.
   * - ``stim_file``
     - Path to the image, relative to the set's root
       (``stimuli/validation/class_0001/0000123.jpg``).
   * - ``source_ref``
     - The split and position the image was read from
       (``validation:123``).

``label`` and ``identity_folder`` keep ImageNet-1K's own numbering, so
a category carries the same label in every set. To read a set back
with pandas, PyTorch or TensorFlow, see :doc:`../../usage/loading`.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_basic.py` selects
  three categories by synset, streams three validation images of each
  and reads the events file back.
- :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_multisplit.py`
  streams three categories from ``train`` and ``validation`` and reads
  both events files with one loader.
- :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_heldout.py`
  builds two sets of disjoint dog-family categories and compares them
  image by image for near-duplicates.
- :ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_semantic.py`
  lists the semantic groups, streams the fish and tools groups and
  compares the two sets on basic image features.

Citation and license
--------------------

Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S.,
Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A. C., &
Fei-Fei, L. (2015). ImageNet Large Scale Visual Recognition Challenge.
*International Journal of Computer Vision*, 115(3), 211-252.

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L.
(2009). ImageNet: A large-scale hierarchical image database. *CVPR
2009*, 248-255.

The images are released under the ImageNet Terms of Access, for
non-commercial research and educational use only. You accept the
mirror's terms on its Hugging Face page. Each download writes the
citation in plain text, LaTeX and BibTeX under
``sourcedata/citation/``, together with the selection the set was
built from (see :doc:`../../usage/citation`). A set selected by
WordNet node also carries WordNet's license under
``sourcedata/wordnet/``.

See also
--------

- :doc:`food101`: fine-grained food categories from the same Hugging
  Face retrieval
- :doc:`ecoset`: basic-level object categories
- :doc:`../vision`: all vision datasets
- :doc:`../overview`: every dataset, with licenses
- :doc:`../../usage/troubleshooting`: common download problems
