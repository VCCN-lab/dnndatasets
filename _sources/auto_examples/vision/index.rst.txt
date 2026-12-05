

.. _sphx_glr_auto_examples_vision:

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


.. toctree::
   :hidden:

   /auto_examples/vision/plot_digiface_basic
   /auto_examples/vision/plot_digiface_fewshot
   /auto_examples/vision/plot_digiface_imbalanced
   /auto_examples/vision/plot_digiface_verification
   /auto_examples/vision/plot_digiface5_identities
   /auto_examples/vision/plot_food101_basic
   /auto_examples/vision/plot_food101_multisplit
   /auto_examples/vision/plot_food101_imbalanced
   /auto_examples/vision/plot_food101_heldout
   /auto_examples/vision/plot_imagenet1k_basic
   /auto_examples/vision/plot_imagenet1k_multisplit
   /auto_examples/vision/plot_imagenet1k_heldout
   /auto_examples/vision/plot_imagenet1k_semantic
   /auto_examples/vision/plot_ecoset_gated
   /auto_examples/vision/plot_things_concepts

