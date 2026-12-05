Examples gallery
================

This gallery shows you how to build stimulus sets with dnndatasets,
one dataset at a time. Each example downloads a small part of its
source, builds a set from it and prints the files it wrote. The ecoset
example stops at the password the ecoset license asks for.

The examples are grouped by modality. The last group reads the record
each set keeps of how it was built, and compares two sets.

Download location
-----------------

By default the examples write to ``~/.cache/dnndatasets``. To write
the downloads somewhere else, set the ``DNNDATASETS_EXAMPLE_DIR``
environment variable to that directory:

.. code-block:: console

   export DNNDATASETS_EXAMPLE_DIR=/path/with/space

Each run writes its set to a new directory and keeps it, so you can
open the files after the example has finished.

Access tokens and caches
------------------------

.. note::

   The ImageNet-1K examples read a gated mirror on Hugging Face.
   Accept the conditions on
   https://huggingface.co/datasets/ILSVRC/imagenet-1k and put your
   token in the ``HF_TOKEN`` environment variable before you run them.
   In your own code you can also pass the token as
   ``DownloadConfig(auth_token=...)``.

DigiFace-1M and FSD50K are published as archives of several gigabytes
each. Their examples keep the archives in ``digiface-cache``,
``digiface5-cache`` and ``fsd50k-cache`` inside the download
directory. Each archive is fetched once, and later runs read it from
there.
