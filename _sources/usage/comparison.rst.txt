Stimulus set comparison
=======================

This page helps you check two sets against each other before you trust
a difference between them. Two sets built for the same experiment can
differ in ways that change a result without changing a label: images
of different resolution or luminance, clips of different length or
level. Two sets meant to be disjoint can also share a picture under
two different references. The functions below measure both. They read
the stimuli listed in each set's events files and write nothing.

Stimulus features
-----------------

``compare_stimulus_sets`` reads the stimuli each set's events files
name, detects their modality, and summarizes basic features per set:

.. code-block:: python

   from dnndatasets.api import compare_stimulus_sets

   result = compare_stimulus_sets("./data/ds-a", "./data/ds-b")
   print(result["modality"])                # image, audio or video
   print(result["n_stimuli"])               # {'a': ..., 'b': ...}
   print(result["sets"]["a"]["width"])      # mean, sd, min, max
   print(result["difference"]["width"])     # mean of a minus mean of b

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Modality
     - Features
   * - Image
     - ``width``, ``height``, ``aspect_ratio``, ``mean_luminance``,
       ``rms_contrast``
   * - Audio
     - ``sample_rate``, ``duration_s``, ``channels``, ``rms``,
       ``peak_amplitude``, ``spectral_centroid_hz``
   * - Video
     - ``width``, ``height``, ``aspect_ratio``, ``frame_rate``,
       ``n_frames``, ``duration_s``, read from the container without
       decoding frames

Comparing sets of different modalities is refused. Video needs the
``video`` extra, which installs PyAV. The features describe the
stimuli themselves, not a model's response to them.

``plot_stimulus_comparison`` draws the same features as rainclouds,
one panel per feature: a half violin for the shape of each set's
distribution, a box for its quartiles, and one point per stimulus. The
plot shows the number of stimuli behind each mean and the number of
modes in each distribution, which a mean alone hides:

.. code-block:: python

   from dnndatasets.api import plot_stimulus_comparison

   fig = plot_stimulus_comparison(
       "./data/ds-a", "./data/ds-b", labels=("set A", "set B"),
   )

In the gallery,
:ref:`sphx_glr_auto_examples_audition_plot_esc50_folds.py` compares
two ESC-50 folds,
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_semantic.py` two
ImageNet-1K semantic groups, and
:ref:`sphx_glr_auto_examples_video_plot_video_comparison.py` two
HMDB51 sets.

Shared items
------------

An exclusion keeps two sets from holding the same reference, a
position or a filename in the source (see :doc:`selection`). A source
can hold one photograph under two references, or in two splits, so
two sets that share no reference can still share a picture.
``find_near_duplicates`` reports such pairs:

.. code-block:: python

   from dnndatasets.api import find_near_duplicates

   table = find_near_duplicates("./data/ds-train", "./data/ds-test")
   print(table)    # first, second, distance, identical

Identical bytes are found from the SHA-256 in each set's
``checksums.tsv``. The same picture at another quality, size or
encoding is found by perceptual hash (pHash). Two stimuli count as the
same picture when their 64-bit hashes differ in at most
``max_distance`` bits, 4 by default, and every pair is listed with its
distance. Nothing is removed from either set.

The perceptual hash needs the ``duplicates`` extra::

   uv sync --extra duplicates

The gallery example
:ref:`sphx_glr_auto_examples_vision_plot_imagenet1k_heldout.py`
searches a training pool and a held-out pool for shared images.

Image diagnostics
-----------------

For image sets, ``run_diagnostics`` measures every image of one split
(resolution, file size, per-channel intensity and sharpness) and the
number of images per class, and returns a ``DatasetDiagnostics``. To
draw several of them side by side, wrap them in a
``DatasetComparison`` and pass it to ``plot_comparison``. The
diagnostics of one set also feed the filters:

- ``filter_images_by_quality`` keeps the images above a resolution,
  file size or sharpness threshold.
- ``filter_classes_by_population`` keeps the classes holding at least
  a given number of images.
- ``match_datasets_by_property`` matches two sets on the distribution
  of one per-image property, such as resolution or sharpness.

Each filter returns a ``FilterResult`` with the images kept and a
count of the images dropped for each reason. Nothing is removed from
the set on disk.

The example below measures a Food-101 set and filters it by
resolution and sharpness:

.. code-block:: python

   from dnndatasets.api import (
       DNNDatasetLoader,
       filter_images_by_quality,
       run_diagnostics,
   )

   diagnostics = run_diagnostics(
       DNNDatasetLoader("./data/ds-food101_split-train_cat-3_fpc-5"),
       name="food", split="train",
   )
   print(diagnostics.summary())

   kept = filter_images_by_quality(
       diagnostics, min_resolution=(96, 96), min_sharpness_percentile=25.0,
   )
   print(kept.dropped_summary)

The gallery example
:ref:`sphx_glr_auto_examples_records_plot_diagnostics_comparison.py`
runs the diagnostics on two Food-101 sets, draws the comparison
figure, and filters one set by quality.
