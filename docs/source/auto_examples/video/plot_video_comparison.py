"""
Video: stimulus set comparison
==============================

This example downloads two small HMDB51 sets with different actions
and compares them on basic features read from the video containers.
Use it to check that two video sets differ in content, not in format.

A difference in resolution, frame rate or clip length is easy to
mistake for an effect of your manipulation.
:func:`~dnndatasets.api.compare_stimulus_sets` reports the mean and spread
of every feature in each set, and
:func:`~dnndatasets.api.plot_stimulus_comparison` draws their
distributions. Only the selected clips of the 2.1 GB HMDB51 archive
are downloaded.
"""

import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

from dnndatasets.api import (
    DownloadConfig,
    Hmdb51Downloader,
    Hmdb51SubsetConfig,
    compare_stimulus_sets,
    plot_stimulus_comparison,
)

# %%
# Two sets
# --------
# Each set holds two actions with two clips each, and ``random_seed``
# fixes which clips you get. Set A holds gestures made in place and set
# B holds riding.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))
example_root.mkdir(parents=True, exist_ok=True)

set_dirs = []
for classes in (["wave", "clap"], ["ride_horse", "ride_bike"]):
    config = DownloadConfig(
        data_dir=Path(
            tempfile.mkdtemp(prefix="hmdb51-", dir=example_root)
        ),
        subset_config=Hmdb51SubsetConfig(
            classes=classes, clips_per_class=2, random_seed=42
        ),
        show_progress=False,
    )
    result = Hmdb51Downloader(config=config).download()
    print(f"{classes}: {result['num_clips']} clips")
    set_dirs.append(Path(result["dataset_dir"]))

first, second = set_dirs

# %%
# Comparison
# ----------
# The comparison reads each set's events files and takes the features
# from the container metadata, without decoding any frames.
#
# .. note::
#
#    Reading video features needs the ``video`` extra, which installs
#    PyAV.

result = compare_stimulus_sets(first, second)

print(f"\nModality: {result['modality']}")
print(f"Clips: {result['n_stimuli']}")

# %%
# Feature differences
# -------------------
# The table lists each feature's mean in both sets and the difference
# of the means. HMDB51 clips are height-normalized but not
# width-normalized, so width and duration vary between any two
# selections while height does not.

header = f"{'feature':12s} {'set A':>12s} {'set B':>12s} {'A - B':>12s}"
print(f"\n{header}")
print("-" * len(header))
for feature in sorted(result["sets"]["a"]):
    a = result["sets"]["a"][feature]["mean"]
    b = result["sets"]["b"][feature]["mean"]
    print(
        f"{feature:12s} {a:12.2f} {b:12.2f} "
        f"{result['difference'][feature]:12.2f}"
    )

# %%
# Spread
# ------
# This table lists each feature's standard deviation within each set,
# followed by the range of the clip durations.

header = f"{'feature':12s} {'sd A':>12s} {'sd B':>12s}"
print(f"\n{header}")
print("-" * len(header))
for feature in sorted(result["sets"]["a"]):
    sd_a = result["sets"]["a"][feature]["sd"]
    sd_b = result["sets"]["b"][feature]["sd"]
    print(f"{feature:12s} {sd_a:12.2f} {sd_b:12.2f}")

for name in ("a", "b"):
    spread = result["sets"][name]["duration_s"]
    print(
        f"set {name.upper()} duration: mean {spread['mean']:.2f}s "
        f"(sd {spread['sd']:.2f}, {spread['min']:.2f}-{spread['max']:.2f})"
    )

# %%
# Distributions
# -------------
# :func:`~dnndatasets.api.plot_stimulus_comparison` draws every feature as a
# raincloud per set: a half violin for the distribution, a box for its
# quartiles, and one point per clip. With two clips per action the
# violins are narrow, and the points show each clip.

fig = plot_stimulus_comparison(first, second, labels=("set A", "set B"))
plt.show()
