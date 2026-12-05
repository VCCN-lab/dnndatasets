"""
ESC-50: cross-validation folds
==============================

This example builds ESC-50 stimulus sets from its published folds and
compares two of them on basic audio features. Use it when you want
results you can compare with published ones on ESC-50.

ESC-50 ships 2,000 five-second clips in 50 balanced categories, already
divided into five folds. The folds keep results comparable between
papers. A split you draw yourself from the pool breaks that comparison,
even when the proportions match.

You see how folds enter a set's directory name, download the same
three categories from two folds, and read their events files with
:func:`~dnndatasets.load_events`. :func:`~dnndatasets.compare_stimulus_sets`
and :func:`~dnndatasets.plot_stimulus_comparison` then show how far the
recordings in the two folds differ.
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
from dnndatasets.audition.esc50 import Esc50Downloader, Esc50SubsetConfig
from dnndatasets.base import DownloadConfig

# %%
# Four training folds and one test fold
# -------------------------------------
# The usual protocol trains on four folds and tests on the fifth. The
# folds a set holds appear in its directory name. ``to_suffix`` prints
# the part of the name a configuration writes, before anything is
# downloaded: the folds run together after ``fold-``.

train_config = Esc50SubsetConfig(folds=[1, 2, 3, 4])
test_config = Esc50SubsetConfig(folds=[5])

for name, config in (("train", train_config), ("test", test_config)):
    print(f"{name:6s} folds={config.folds} -> suffix {config.to_suffix()}")

# %%
# Download two folds
# ------------------
# Two small sets, one from fold 1 and one from fold 5.
# ``num_categories`` draws three of the 50 categories under the seed.
# Both sets use the same seed, so they hold the same three.
# ``files_per_category`` is the number of clips taken from each
# category in each fold.
#
# .. note::
#
#    ESC-50 holds eight clips of every category per fold. Asking for
#    more than a fold holds raises an error.
#
# The Hugging Face mirror is read whole, about 0.6 GB, and cached by
# the Hugging Face library. The second set reads it from that cache.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

run_dir = Path(tempfile.mkdtemp(prefix="esc50-folds-", dir=example_root))

fold_dirs = {}
for fold in (1, 5):
    config = DownloadConfig(
        data_dir=run_dir / f"fold-{fold}",
        subset_config=Esc50SubsetConfig(
            folds=[fold],
            num_categories=3,
            files_per_category=4,
            random_seed=42,
        ),
        show_progress=False,
    )
    result = Esc50Downloader(config=config).download()
    print(f"fold {fold}: {result['num_samples']} clips")
    fold_dirs[fold] = Path(result["dataset_dir"])

# %%
# Written sets
# ------------
# Each set has one events file per fold it holds, named
# ``events_fold-<n>.tsv``. It lists every clip with its category,
# ESC-50's class index (``target``), duration and sample rate.
# :func:`~dnndatasets.load_events` reads it by the split name
# ``fold-<n>``. Both sets hold the same three categories, four clips
# each.

for fold, dataset_dir in fold_dirs.items():
    events = load_events(dataset_dir, split=f"fold-{fold}")
    print(f"\n{dataset_dir.name}")
    print(f"  columns: {list(events.columns)}")
    for category, count in (
        events["category"].value_counts().sort_index().items()
    ):
        print(f"  {category}: {count} clips")

# %%
# Compare the features
# --------------------
# :func:`~dnndatasets.compare_stimulus_sets` reads the clips each set's
# events files name, detects that both hold audio, and summarizes
# sample rate, duration, channels, level and spectral centroid per set.
# The same categories drawn from two folds should differ little in
# format. A difference in level or spectrum is a difference in the
# recordings the folds hold. The table prints each feature's mean in
# both sets and the difference, fold 1 minus fold 5.

comparison = compare_stimulus_sets(fold_dirs[1], fold_dirs[5])

print(f"modality: {comparison['modality']}")
print(
    f"stimuli: fold 1 {comparison['n_stimuli']['a']}, "
    f"fold 5 {comparison['n_stimuli']['b']}\n"
)
print(f"{'feature':22s} {'fold 1':>10s} {'fold 5':>10s} {'diff':>10s}")
for feature in sorted(comparison["sets"]["a"]):
    first = comparison["sets"]["a"][feature]["mean"]
    second = comparison["sets"]["b"][feature]["mean"]
    print(
        f"{feature:22s} {first:10.3f} {second:10.3f} "
        f"{comparison['difference'][feature]:10.3f}"
    )

# %%
# Plot the distributions
# ----------------------
# :func:`~dnndatasets.plot_stimulus_comparison` draws every feature as a
# raincloud per set: a half violin for the distribution, a box for its
# quartiles, and one point per clip. A feature that takes one value in
# both sets, such as a format every ESC-50 clip shares, is marked
# ``constant at`` that value. The panels that vary, such as level and
# spectral centroid, show how far the two folds overlap.

fig = plot_stimulus_comparison(
    fold_dirs[1], fold_dirs[5], labels=("fold 1", "fold 5")
)
plt.show()
