"""
ImageNet-1K: semantic groups
============================

This example selects ImageNet-1K categories by semantic group, such as
fish or tools, streams two groups, and compares their images on basic
features. Use it when your experiment needs "all fish" or "every tool"
and you do not want to write out every synset ID by hand.

ImageNet's 1 000 categories sit in a WordNet hierarchy: mammals, birds,
fish, vehicles, food. ``semantic_categories`` expands a group the
package defines into its categories. Two groups can differ in
resolution or luminance as well as in content.
:func:`~dnndatasets.compare_stimulus_sets` and
:func:`~dnndatasets.plot_stimulus_comparison` show how large those
differences are before you compare a model on the two groups.

.. note::

   The mirror is gated. Accept its conditions on
   https://huggingface.co/datasets/ILSVRC/imagenet-1k and make a token
   available, for example as the ``HF_TOKEN`` environment variable.
"""

# %%
# Imports
# -------
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

from dnndatasets.api import (
    compare_stimulus_sets,
    load_events,
    plot_stimulus_comparison,
)
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.imagenet1k import (
    IMAGENET1K_SEMANTIC_CATEGORIES,
    ImageNet1KDownloader,
    ImageNet1KSubsetConfig,
)

# %%
# Available groups
# ----------------
# The groups the package defines, with the number of categories each
# one expands to.

print("Available semantic categories:")
for category_name, info in IMAGENET1K_SEMANTIC_CATEGORIES.items():
    num_classes = len(info["categories"])
    print(
        f"  {category_name:12s} - {info['description']:40s} "
        f"({num_classes} classes)"
    )

# %%
# Download two groups
# -------------------
# ``semantic_categories`` expands a group into every category it holds:
# 16 for fish, 14 for tools. Two validation images per category keep
# each set small. Each group is a stimulus set of its own, in a
# directory of its own.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

group_dirs = {}
for group in ("fish", "tools"):
    # verbose=False hides the stream's report of every hundred rows.
    config = DownloadConfig(
        data_dir=Path(
            tempfile.mkdtemp(
                prefix=f"imagenet1k-{group}-", dir=example_root
            )
        ),
        subset_config=ImageNet1KSubsetConfig(
            semantic_categories=[group],
            files_per_category=2,
            splits=["validation"],
            streaming=True,
            random_seed=42,
        ),
        show_progress=False,
        verbose=False,
    )
    result = ImageNet1KDownloader(config=config).download()
    group_dirs[group] = Path(result["dataset_dir"])

# %%
# Written groups
# --------------
# Each group's events file lists the categories it expanded to. The
# directory name carries the group as ``group-fish`` and the number of
# categories as ``cat-16``.

for group, dataset_dir in group_dirs.items():
    events = load_events(dataset_dir, split="validation")
    names = sorted(events["class_name"].unique())
    print(f"\n{group}: {dataset_dir.name}")
    print(f"  {len(events)} images across {len(names)} categories")
    print(f"  first categories: {names[:4]}")

# %%
# Compare the features
# --------------------
# :func:`~dnndatasets.compare_stimulus_sets` reads the stimuli each
# set's events files name, detects that both hold images, and
# summarizes resolution, aspect ratio, luminance and contrast per set.
# The table prints the mean of every feature per group and the
# difference, fish minus tools. Width and height are in pixels,
# luminance and contrast on the 0 to 255 gray scale.

comparison = compare_stimulus_sets(group_dirs["fish"], group_dirs["tools"])

print(f"modality: {comparison['modality']}")
print(
    f"stimuli: fish {comparison['n_stimuli']['a']}, "
    f"tools {comparison['n_stimuli']['b']}\n"
)
print(f"{'feature':14s} {'fish':>10s} {'tools':>10s} {'diff':>10s}")
for feature in sorted(comparison["sets"]["a"]):
    fish_mean = comparison["sets"]["a"][feature]["mean"]
    tools_mean = comparison["sets"]["b"][feature]["mean"]
    print(
        f"{feature:14s} {fish_mean:10.2f} {tools_mean:10.2f} "
        f"{comparison['difference'][feature]:10.2f}"
    )

# %%
# Plot the distributions
# ----------------------
# A difference of means hides how the values spread.
# :func:`~dnndatasets.plot_stimulus_comparison` draws each feature as a
# raincloud per group: a half violin for the distribution, a box for
# its quartiles, and one point per image. Overlapping clouds mean the
# groups differ little in that feature. Separated clouds mean a model
# comparison between the groups also compares that feature.

fig = plot_stimulus_comparison(
    group_dirs["fish"], group_dirs["tools"], labels=("fish", "tools")
)
plt.show()
