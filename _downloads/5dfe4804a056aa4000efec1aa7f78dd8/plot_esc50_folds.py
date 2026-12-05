"""
ESC-50: cross-validation folds
==============================

This example builds ESC-50 sets from its published folds and compares
two of them on basic audio features.

ESC-50 has 2,000 five-second clips in 50 balanced categories, divided
into five folds. Keep to these folds if you want results you can
compare with published ones; a split you draw yourself breaks that
comparison, even with the same proportions. You choose folds and
categories with :class:`~dnndatasets.api.Esc50SubsetConfig`, read the
events files with :func:`~dnndatasets.api.load_events`, and compare the
folds with :func:`~dnndatasets.api.compare_stimulus_sets` and
:func:`~dnndatasets.api.plot_stimulus_comparison`.
"""

import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

from dnndatasets.api import (
    DownloadConfig,
    Esc50Downloader,
    Esc50SubsetConfig,
    compare_stimulus_sets,
    load_events,
    plot_stimulus_comparison,
)

# %%
# Folds in the directory name
# ---------------------------
# The usual protocol trains on four folds and tests on the fifth. The
# folds a set holds appear in its directory name, run together after
# ``fold-``. ``to_suffix`` prints that part of the name before anything
# is downloaded.

train_config = Esc50SubsetConfig(folds=[1, 2, 3, 4])
test_config = Esc50SubsetConfig(folds=[5])

for name, config in (("train", train_config), ("test", test_config)):
    print(f"{name:6s} folds={config.folds} -> suffix {config.to_suffix()}")

# %%
# Download
# --------
# You download one small set from fold 1 and one from fold 5.
# ``num_categories`` draws three of the 50 categories under the seed,
# and with the same seed both sets hold the same three.
# ``files_per_category`` sets the number of clips from each category in
# each fold.
#
# .. note::
#
#    ESC-50 holds eight clips of every category per fold. Asking for
#    more than a fold holds raises an error.
#
# The clips come from a copy of ESC-50 on the Hugging Face Hub. It is
# read whole, about 0.6 GB, and cached by the Hugging Face library; the
# second set reads it from that cache.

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
# Events files
# ------------
# Each set has one events file per fold, ``events_fold-<n>.tsv``. It
# lists every clip with its category, ESC-50's class index
# (``target``), duration and sample rate.
# :func:`~dnndatasets.api.load_events` reads it by the split name
# ``fold-<n>``.

for fold, dataset_dir in fold_dirs.items():
    events = load_events(dataset_dir, split=f"fold-{fold}")
    print(f"\n{dataset_dir.name}")
    print(f"  columns: {list(events.columns)}")
    for category, count in (
        events["category"].value_counts().sort_index().items()
    ):
        print(f"  {category}: {count} clips")

# %%
# Feature comparison
# ------------------
# :func:`~dnndatasets.api.compare_stimulus_sets` reads the clips listed in
# each set's events files, detects that both hold audio, and summarizes
# sample rate, duration, channels, level and spectral centroid per set.
# The table prints each feature's mean in both sets and the difference,
# fold 1 minus fold 5. The same categories from two folds should differ
# little in format, so a difference in level or spectrum comes from the
# recordings themselves.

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
# Feature distributions
# ---------------------
# :func:`~dnndatasets.api.plot_stimulus_comparison` draws each feature as a
# raincloud per set: a half violin for the distribution, a box for its
# quartiles and one point per clip. A feature with one value in both
# sets, such as a format every ESC-50 clip shares, is marked
# ``constant at`` that value. Panels that vary, such as level and
# spectral centroid, show how far the two folds overlap.

fig = plot_stimulus_comparison(
    fold_dirs[1], fold_dirs[5], labels=("fold 1", "fold 5")
)
plt.show()
