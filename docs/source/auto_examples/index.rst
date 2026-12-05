:orphan:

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


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>

Vision
------

Image datasets: ImageNet-1K, Food-101, ecoset, THINGS and the two
DigiFace-1M releases. These examples show you how to pick categories
by name or by semantic group, hold out classes or images for testing,
spread a set over several splits, and build balanced and imbalanced
pools. ImageNet-1K streams from a gated Hugging Face mirror, THINGS
reads only the images you select from its archive on OSF, and
DigiFace reads its archives from a shared cache. The ecoset example
stops at the password its license requires.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads five images each of three DigiFace-1M identities and reads the set back.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_digiface_basic_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_digiface_basic`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">DigiFace-1M: identity subset</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds three DigiFace-1M support sets from the same five identities, with one, three and five images per identity.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_digiface_fewshot_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_digiface_fewshot`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">DigiFace-1M: 1-, 3- and 5-shot support sets</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds a balanced DigiFace-1M pool and a skewed one, and measures the skew from their events files.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_digiface_imbalanced_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_digiface_imbalanced`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">DigiFace-1M: balanced and imbalanced identity pools</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds a DigiFace-1M training set and a test set that shares none of its identities.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_digiface_verification_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_digiface_verification`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">DigiFace-1M: non-overlapping train and test identities</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example draws four identities from the first DigiFace-1M5 archive and reads the set back. Use it for identity recognition across a large population, with many identities and few images each.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_digiface5_identities_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_digiface5_identities`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">DigiFace-1M5: identities drawn from one archive</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads five images each of three Food-101 categories and reads the set back. If you are new to dnndatasets, start here.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_food101_basic_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_food101_basic`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Food-101: category subset</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads Food-101&#x27;s train and test splits in one call and reads both back with one DNNDatasetLoader.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_food101_multisplit_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_food101_multisplit`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Food-101: both published splits in one download</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds a skewed pool of Food-101 categories and a balanced control, and measures the skew of each. You can use the pair to test how a classifier copes with uneven class counts.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_food101_imbalanced_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_food101_imbalanced`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Food-101: imbalanced and balanced category pools</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds a training pool of Western dishes and a test pool of Asian dishes, and checks that the two share no category. You can use such a pair to test a food classifier on a cuisine it never saw in training.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_food101_heldout_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_food101_heldout`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Food-101: held-out cuisines</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example streams three validation images each of three ImageNet-1K categories, chosen by WordNet synset ID, and reads the set back. Use it when you need a few specific categories, not the full 150 GB benchmark of 1,000 categories.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_imagenet1k_basic_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_imagenet1k_basic`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">ImageNet-1K: categories by WordNet ID</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example streams three ImageNet-1K categories from the train and the validation split and reads both events files back with one DNNDatasetLoader. Use it when you train on one split and check early stopping on the other.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_imagenet1k_multisplit_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_imagenet1k_multisplit`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">ImageNet-1K: train and validation by streaming</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example streams two ImageNet-1K sets with disjoint categories and checks that they share neither a category nor an image. Use it for zero-shot and transfer evaluations, where the test categories must not appear in training.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_imagenet1k_heldout_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_imagenet1k_heldout`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">ImageNet-1K: held-out categories</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example selects ImageNet-1K categories by semantic group, streams the fish and the tools group, and compares their images on basic features. Use it when your experiment needs &quot;all fish&quot; or &quot;every tool&quot; without a list of synset IDs.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_imagenet1k_semantic_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_imagenet1k_semantic`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">ImageNet-1K: semantic groups</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example shows the credential ecoset needs, the error a download raises without it, and a subset you can download once you have the password. It downloads nothing, since a download needs the password.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_ecoset_gated_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_ecoset_gated`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">ecoset: license-gated access</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example compares the two THINGS image editions, then downloads four concepts of the CC0 edition and reads the set back. Use it to probe a model on THINGS images and set the result beside human data.">

.. only:: html

  .. image:: /auto_examples/vision/images/thumb/sphx_glr_plot_things_concepts_thumb.png
    :alt:

  :doc:`/auto_examples/vision/plot_things_concepts`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">THINGS: concepts from the CC0 edition</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Audition
--------

Sound datasets: ESC-50, FSD50K, Natural-Sounds-165, AudioSet and
VGGSound. They range from single-label environmental sounds and
multi-label sound events to Natural-Sounds-165, a stimulus set from
auditory fMRI. AudioSet and VGGSound are published as lists of labeled
YouTube segments without audio. Their examples build sets that list
the segments with their labels.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads clips of three FSD50K categories from the evaluation split and counts the labels the clips carry.">

.. only:: html

  .. image:: /auto_examples/audition/images/thumb/sphx_glr_plot_fsd50k_multilabel_thumb.png
    :alt:

  :doc:`/auto_examples/audition/plot_fsd50k_multilabel`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">FSD50K: multi-label clips</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads the AudioSet eval index and lists three segments for each of three classes. The set holds labels, not audio; you obtain the audio from YouTube yourself, under YouTube&#x27;s terms.">

.. only:: html

  .. image:: /auto_examples/audition/images/thumb/sphx_glr_plot_audioset_index_thumb.png
    :alt:

  :doc:`/auto_examples/audition/plot_audioset_index`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">AudioSet: labeled segments without audio</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds ESC-50 sets from its published folds and compares two of them on basic audio features.">

.. only:: html

  .. image:: /auto_examples/audition/images/thumb/sphx_glr_plot_esc50_folds_thumb.png
    :alt:

  :doc:`/auto_examples/audition/plot_esc50_folds`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">ESC-50: cross-validation folds</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example lists the published categories of Natural-Sounds-165, downloads two of them and reads the clips back.">

.. only:: html

  .. image:: /auto_examples/audition/images/thumb/sphx_glr_plot_natural_sounds_165_thumb.png
    :alt:

  :doc:`/auto_examples/audition/plot_natural_sounds_165`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Natural-Sounds-165: published categories</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads a small selection of the VGGSound test split and reads the set back. The set lists YouTube segments with their labels; you fetch the audio yourself.">

.. only:: html

  .. image:: /auto_examples/audition/images/thumb/sphx_glr_plot_vggsound_subset_thumb.png
    :alt:

  :doc:`/auto_examples/audition/plot_vggsound_subset`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">VGGSound: index rows</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Video
-----

Video datasets: HMDB51 and UCF101. Each is published as one large zip
archive. dnndatasets reads only the clips you select from it, so a set
of a few classes downloads only those clips.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads two small HMDB51 sets with different actions and compares them on basic features read from the video containers. Use it to check that two video sets differ in content, not in format.">

.. only:: html

  .. image:: /auto_examples/video/images/thumb/sphx_glr_plot_video_comparison_thumb.png
    :alt:

  :doc:`/auto_examples/video/plot_video_comparison`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Video: stimulus set comparison</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads two clips each of three HMDB51 classes and measures the transfer. It then builds a second set of the same classes that shares no clip with the first.">

.. only:: html

  .. image:: /auto_examples/video/images/thumb/sphx_glr_plot_hmdb51_classes_thumb.png
    :alt:

  :doc:`/auto_examples/video/plot_hmdb51_classes`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">HMDB51: class subset by byte range</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example downloads two clips each of four UCF101 classes and measures the transfer.">

.. only:: html

  .. image:: /auto_examples/video/images/thumb/sphx_glr_plot_ucf101_classes_thumb.png
    :alt:

  :doc:`/auto_examples/video/plot_ucf101_classes`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">UCF101: class subset by byte range</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Records and comparison
----------------------

Every set keeps a record of how it was built. These examples show you
how to read that record, place a set under version control with
DataLad, and compare two sets on basic stimulus features before you
trust a difference between them.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example compares two small Food-101 sets, savory dishes and desserts, on their image properties and class counts.">

.. only:: html

  .. image:: /auto_examples/records/images/thumb/sphx_glr_plot_diagnostics_comparison_thumb.png
    :alt:

  :doc:`/auto_examples/records/plot_diagnostics_comparison`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Diagnostics: two-dataset comparison</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example builds a small Food-101 set, reads the record it keeps of its own construction, and places it under DataLad version control.">

.. only:: html

  .. image:: /auto_examples/records/images/thumb/sphx_glr_plot_provenance_version_control_thumb.png
    :alt:

  :doc:`/auto_examples/records/plot_provenance_version_control`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Provenance and version control</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /auto_examples/vision/index.rst
   /auto_examples/audition/index.rst
   /auto_examples/video/index.rst
   /auto_examples/records/index.rst


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: auto_examples_python.zip </auto_examples/auto_examples_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: auto_examples_jupyter.zip </auto_examples/auto_examples_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
