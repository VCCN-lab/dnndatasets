This page shows you how to read a finished set back and hand its
stimuli to PyTorch, TensorFlow, or code that uses neither. The
``data_loaders`` module reads the set's metadata and events files.
These functions read only the files inside the set, so they work on
any set the package wrote, on any machine you copied it to.

The examples below read a DigiFace-1M72 set built without splits,
``ds-digiface1m72_subset-1_ids-2000``. It holds one events file,
``events.tsv``, which the loaders read as split ``'all'``. A set with
splits is read one split at a time, by name.

Quick start
-----------

Create one ``DNNDatasetLoader`` per set; it reads everything else from
the set's directory:

.. code-block:: python

   from dnndatasets.api import DNNDatasetLoader

   loader = DNNDatasetLoader('./dnndatasets/ds-digiface1m72_subset-1_ids-2000')

   # Dataset information
   print(loader.info)
   print(f"Available splits: {loader.info.available_splits}")

   # Events of one split
   events = loader.load_events('all')
   print(f"Total images: {len(events)}")

Dataset information
-------------------

``load_dataset_info`` reads ``dataset_description.json`` and lists
the set's splits, one per events file. Use it for a quick look at a
set's description, the selection that built it, and its splits,
without reading any stimuli:

.. code-block:: python

   from dnndatasets.api import load_dataset_info

   info = load_dataset_info('./dnndatasets/ds-digiface1m72_subset-1_ids-2000')
   print(f"Dataset: {info.name}")
   print(f"Description: {info.description}")
   print(f"Available splits: {info.available_splits}")
   print(f"Selection: {info.subset_info}")   # The SubsetInfo section

   # The whole of dataset_description.json
   print(info.metadata)

``available_splits`` names a split for every events file:
``events_train.tsv`` is ``train``, ``events_fold-1.tsv`` is
``fold-1``, and ``events.tsv`` or ``events_all.tsv`` is ``all``.

Events data
-----------

The events files list every stimulus with its class and file (see
:doc:`layout`). ``load_events`` reads one as a ``pandas`` DataFrame on
every call. A ``DNNDatasetLoader`` keeps each split it has read, and
its ``load_events`` reads a split from disk only once. Use
``load_events`` for a single look at a set, and a loader when you read
the same split repeatedly:

.. code-block:: python

   from dnndatasets.api import DNNDatasetLoader, load_events

   # One read
   events = load_events('./dnndatasets/ds-digiface1m72_subset-1_ids-2000', split='all')

   print(f"Total images: {len(events)}")
   print(f"Unique identities: {events['identifier'].nunique()}")
   print(f"Columns: {events.columns.tolist()}")

   # A loader keeps what it has read
   loader = DNNDatasetLoader('./dnndatasets/ds-digiface1m72_subset-1_ids-2000')
   events = loader.load_events('all')        # read from disk
   events_again = loader.load_events('all')  # the copy the loader holds

Every gallery example reads the set it wrote with
``load_events``, ``DNNDatasetLoader`` or ``load_dataset_info``, for
instance :ref:`sphx_glr_auto_examples_vision_plot_food101_multisplit.py`,
which reads each split ``load_dataset_info`` lists, and
:ref:`sphx_glr_auto_examples_records_plot_diagnostics_comparison.py`,
which hands two loaders to ``run_diagnostics``.

PyTorch integration
-------------------

.. note::

   The two PyTorch loaders need the ``torch`` extra:
   ``uv sync --extra torch``. Calling them without it raises an
   ``ImportError`` naming the extra.

``create_pytorch_dataloader`` returns a ``DataLoader`` over one split
in a single call:

.. code-block:: python

   from dnndatasets.api import create_pytorch_dataloader
   from torchvision import transforms

   transform = transforms.Compose([
       transforms.Resize(256),
       transforms.CenterCrop(224),
       transforms.ToTensor(),
       transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
   ])

   train_loader = create_pytorch_dataloader(
       './dnndatasets/ds-digiface1m72_subset-1_ids-2000',
       split='all',
       batch_size=32,
       shuffle=True,
       num_workers=4,
       transform=transform,
       pin_memory=True,  # For GPU training
   )

   for images, labels in train_loader:
       # images: torch.Tensor of shape (batch_size, 3, 224, 224)
       # labels: torch.Tensor of shape (batch_size,)
       outputs = model(images)
       loss = criterion(outputs, labels)

If you want to configure the ``DataLoader`` yourself,
``DNNDatasetLoader.get_pytorch_dataset`` returns the ``Dataset``:

.. code-block:: python

   from dnndatasets.api import DNNDatasetLoader
   from torch.utils.data import DataLoader
   from torchvision import transforms

   loader = DNNDatasetLoader('./dnndatasets/ds-digiface1m72_subset-1_ids-2000')

   transform = transforms.Compose([
       transforms.Resize(224),
       transforms.ToTensor(),
   ])

   train_dataset = loader.get_pytorch_dataset(
       split='all',
       transform=transform,
       return_path=False,  # True also returns each image's path
   )

   train_loader = DataLoader(
       train_dataset,
       batch_size=64,
       shuffle=True,
       num_workers=4,
       pin_memory=True,
       persistent_workers=True,  # Keep workers alive between epochs
   )

   print(f"Dataset size: {len(train_dataset)}")
   print(f"Number of classes: {len(loader.get_label_mapping('all'))}")

TensorFlow integration
----------------------

.. note::

   The TensorFlow loaders need the ``tensorflow`` extra.

``create_tensorflow_dataset`` returns a ``tf.data.Dataset`` that reads,
resizes and batches the images of one split:

.. code-block:: python

   from dnndatasets.api import create_tensorflow_dataset

   train_dataset = create_tensorflow_dataset(
       './dnndatasets/ds-digiface1m72_subset-1_ids-2000',
       split='all',
       batch_size=32,
       shuffle=True,
       image_size=(224, 224),
       normalize=True,  # Scale to [0, 1]
   )

   model.fit(train_dataset, epochs=10)

``DNNDatasetLoader.get_tensorflow_dataset`` takes the same settings
per split. ``augment=True`` augments the ``train`` split only, as in
this two-split ImageNet-1K set:

.. code-block:: python

   from dnndatasets.api import DNNDatasetLoader

   loader = DNNDatasetLoader(
       './dnndatasets/ds-imagenet1k_split-train+validation_cat-10_fpc-72_stream'
   )

   train_dataset = loader.get_tensorflow_dataset(
       split='train',
       batch_size=32,
       shuffle=True,
       image_size=(256, 256),
       normalize=True,
       augment=True,
   )

   val_dataset = loader.get_tensorflow_dataset(
       split='validation',
       batch_size=64,
       shuffle=False,
       image_size=(256, 256),
       normalize=True,
   )

   model.fit(train_dataset, validation_data=val_dataset, epochs=10)

Framework-agnostic loading
--------------------------

A loader also returns the stimulus paths and labels of a split as
plain Python and ``pandas`` objects. Use these in code that needs
neither framework, such as a feature extractor or a stimulus
presentation script:

.. code-block:: python

   from dnndatasets.api import DNNDatasetLoader

   loader = DNNDatasetLoader('./dnndatasets/ds-digiface1m72_subset-1_ids-2000')

   image_paths = loader.get_image_paths('all')    # Absolute paths
   labels = loader.get_labels('all')              # A pandas Series
   label_mapping = loader.get_label_mapping('all')  # Label to index

   print(f"Total images: {len(image_paths)}")
   print(f"Unique labels: {labels.nunique()}")
   print(f"Number of classes: {len(label_mapping)}")

``get_labels`` reads the first class column the events file holds, in
the order ``label``, ``target``, ``category``, ``class_name``,
``class``, ``labels``, ``supercategory``. It works for the audio sets
as well as the image sets. Every dataset writes its category to
``category``; ``class_name``, ``labels`` and ``supercategory`` are read
in sets written by earlier versions. ``set_categories`` lists the
categories of a set with their directories and stimulus counts; for
VGGSound and AudioSet, which hold segment references, it counts the
segments of each category.

Multi-split sets
----------------

Read a set with several splits one split at a time, by the names
``available_splits`` lists:

.. code-block:: python

   from dnndatasets.api import DNNDatasetLoader, create_pytorch_dataloader
   from torchvision import transforms

   set_dir = './dnndatasets/ds-imagenet1k_split-train+validation_cat-10_fpc-72_stream'
   loader = DNNDatasetLoader(set_dir)

   print(f"Available splits: {loader.info.available_splits}")

   train_events = loader.load_events('train')
   val_events = loader.load_events('validation')
   print(f"Train samples: {len(train_events)}")
   print(f"Validation samples: {len(val_events)}")

   transform = transforms.Compose([
       transforms.Resize(224),
       transforms.ToTensor(),
   ])
   train_loader = create_pytorch_dataloader(
       set_dir, split='train', batch_size=32, transform=transform,
   )
   val_loader = create_pytorch_dataloader(
       set_dir, split='validation', batch_size=64, shuffle=False,
       transform=transform,
   )
