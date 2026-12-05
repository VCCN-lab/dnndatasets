"""Matplotlib composers for :class:`DatasetComparison` figures.

Colour palette is the Okabe-Ito colorblind-safe set (Wong 2011).  A
single figure-level legend is used for the whole comparison; per-axis
legends are omitted.  Top and right spines are hidden on each panel.
"""

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image

from dnndatasets.diagnostics.compare import (
    FEATURES_BY_MODALITY,
    detect_modality,
    stimulus_files,
)
from dnndatasets.diagnostics.image_stats import laplacian_variance
from dnndatasets.diagnostics.types import (
    DatasetComparison,
    DatasetDiagnostics,
)

DEFAULT_PANELS: Tuple[str, ...] = (
    "resolution",
    "file_size",
    "channel_means",
    "sharpness",
)

OKABE_ITO: Tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#F0E442",  # yellow
    "#D55E00",  # vermilion
    "#56B4E9",  # sky blue
    "#000000",  # black
)

_ALPHA = 0.65


def _series_color(idx: int) -> str:
    """Return the Okabe-Ito colour for series ``idx``, cycling."""
    return OKABE_ITO[idx % len(OKABE_ITO)]


def _colours_for(
    count: int, colors: Optional[Sequence[str]] = None
) -> List[str]:
    """Return one colour per set.

    Parameters
    ----------
    count : int
        How many sets are drawn.
    colors : sequence of str, optional
        Colours to use, in order. Defaults to the Okabe-Ito series.

    Returns
    -------
    list of str

    Raises
    ------
    ValueError
        If fewer colours than sets were given.
    """
    if colors is None:
        return [_series_color(index) for index in range(count)]
    if len(colors) < count:
        raise ValueError(
            f"colors names {len(colors)} colours for {count} sets. "
            f"Pass one colour per set."
        )
    return list(colors[:count])


def _despine(ax: Axes) -> None:
    """Hide the top and right spines of ``ax``."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_resolution_panel(
    diagnostics: Iterable[DatasetDiagnostics],
    ax: Axes,
) -> Axes:
    """Overlay width × height scatter, one series per dataset."""
    for i, diag in enumerate(diagnostics):
        ax.scatter(
            diag.resolutions_w,
            diag.resolutions_h,
            s=45,
            alpha=_ALPHA,
            color=_series_color(i),
            edgecolor="none",
            label=diag.name,
        )
    ax.set_xlabel("width (px)")
    ax.set_ylabel("height (px)")
    ax.set_title("Resolution")
    _despine(ax)
    return ax


def plot_file_size_panel(
    diagnostics: Iterable[DatasetDiagnostics],
    ax: Axes,
) -> Axes:
    """Overlay file-size histograms."""
    for i, diag in enumerate(diagnostics):
        ax.hist(
            diag.file_sizes_kb,
            bins=25,
            alpha=_ALPHA,
            color=_series_color(i),
            label=diag.name,
            edgecolor="none",
        )
    ax.set_xlabel("file size (KB)")
    ax.set_ylabel("count")
    ax.set_title("File size")
    _despine(ax)
    return ax


def plot_channel_means_panel(
    diagnostics: Iterable[DatasetDiagnostics],
    ax: Axes,
) -> Axes:
    """Per-channel intensity distributions as grouped box plots
    with per-image data points overlaid."""
    diag_list = list(diagnostics)
    channels = ("R", "G", "B")
    n_series = max(len(diag_list), 1)
    slot_width = 0.8 / n_series
    positions = []
    values = []
    face_colors = []
    for ch_idx in range(3):
        for i, diag in enumerate(diag_list):
            positions.append(ch_idx + (i - (n_series - 1) / 2.0) * slot_width)
            values.append(diag.channel_means[:, ch_idx])
            face_colors.append(_series_color(i))
    box = ax.boxplot(
        values,
        positions=positions,
        widths=slot_width * 0.75,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(linewidth=0.8),
        whiskerprops=dict(linewidth=0.8, color="#444"),
        capprops=dict(linewidth=0.8, color="#444"),
        medianprops=dict(linewidth=1.0, color="#222"),
        flierprops=dict(marker="."),
        label=[diag.name for diag in diag_list] * 3,
    )
    for patch, color in zip(box["boxes"], face_colors):
        patch.set_facecolor(color)
        patch.set_alpha(_ALPHA)
        patch.set_edgecolor("#444")
    # Overlay per-image data points with deterministic jitter.
    jitter_rng = np.random.default_rng(42)
    for pos, vals, color in zip(positions, values, face_colors):
        jitter = jitter_rng.uniform(
            -slot_width * 0.18,
            slot_width * 0.18,
            size=len(vals),
        )
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=14,
            alpha=0.85,
            color=color,
            edgecolor="#222",
            linewidth=0.4,
            zorder=3,
        )
    ax.set_xticks(range(3))
    ax.set_xticklabels(channels)
    ax.set_ylabel("channel-mean intensity")
    ax.set_title("Channel means")
    _despine(ax)
    return ax


def plot_sharpness_panel(
    diagnostics: Iterable[DatasetDiagnostics],
    ax: Axes,
) -> Axes:
    """Overlay sharpness (Laplacian variance) histograms."""
    for i, diag in enumerate(diagnostics):
        ax.hist(
            diag.sharpness,
            bins=25,
            alpha=_ALPHA,
            color=_series_color(i),
            label=diag.name,
            edgecolor="none",
        )
    ax.set_xlabel("Laplacian variance")
    ax.set_ylabel("count")
    ax.set_title("Sharpness")
    _despine(ax)
    return ax


def plot_class_population_panel(
    diagnostics: Iterable[DatasetDiagnostics],
    ax: Axes,
) -> Axes:
    """Overlay per-class-population histograms."""
    for i, diag in enumerate(diagnostics):
        ax.hist(
            diag.class_populations,
            bins=15,
            alpha=_ALPHA,
            color=_series_color(i),
            label=diag.name,
            edgecolor="none",
        )
    ax.set_xlabel("images / class")
    ax.set_ylabel("count of classes")
    ax.set_title("Class populations")
    _despine(ax)
    return ax


_PANEL_DISPATCH = {
    "resolution": plot_resolution_panel,
    "file_size": plot_file_size_panel,
    "channel_means": plot_channel_means_panel,
    "sharpness": plot_sharpness_panel,
    "class_population": plot_class_population_panel,
}


def _figure_legend(
    fig: Figure,
    diagnostics: Sequence[DatasetDiagnostics],
) -> None:
    """Attach a single figure-level colour legend."""
    handles = [
        Patch(
            facecolor=_series_color(i),
            alpha=_ALPHA,
            edgecolor="none",
            label=diag.name,
        )
        for i, diag in enumerate(diagnostics)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=len(handles),
        frameon=False,
        fontsize=10,
    )


def plot_comparison(
    comparison: DatasetComparison,
    *,
    panels: Sequence[str] = DEFAULT_PANELS,
    ax_grid: Tuple[int, int] = (2, 2),
    figsize: Tuple[float, float] = (11, 9),
) -> Figure:
    """Compose a multi-panel comparison figure.

    Parameters
    ----------
    comparison : DatasetComparison
    panels : sequence of str
        Panel keys to render (in order).  Valid keys:
        ``{"resolution", "file_size", "channel_means", "sharpness",
        "class_population"}``.
    ax_grid : (int, int), default ``(3, 2)``
        Rows × columns of the subplot grid.  Axes beyond ``len(panels)``
        are hidden.
    figsize : (float, float), default ``(12, 12)``

    Returns
    -------
    matplotlib.figure.Figure
        A single figure-level colour legend is attached at the bottom;
        no per-axis legends are drawn.  Top and right spines on each
        panel are hidden.
    """
    unknown = [p for p in panels if p not in _PANEL_DISPATCH]
    if unknown:
        raise ValueError(
            f"unknown panel {unknown[0]!r}; expected one of "
            f"{sorted(_PANEL_DISPATCH)}"
        )
    rows, cols = ax_grid
    fig, axes_arr = plt.subplots(rows, cols, figsize=figsize)
    axes_flat = np.asarray(axes_arr).ravel()
    if len(panels) > axes_flat.size:
        raise ValueError(
            f"grid {ax_grid} has {axes_flat.size} axes, "
            f"which is fewer than {len(panels)} requested panels"
        )
    diagnostics = list(comparison.diagnostics.values())
    for panel_key, ax in zip(panels, axes_flat):
        _PANEL_DISPATCH[panel_key](diagnostics, ax)
    for extra_ax in axes_flat[len(panels) :]:
        extra_ax.set_visible(False)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _figure_legend(fig, diagnostics)
    return fig


def _image_extras(path: Path) -> Dict[str, float]:
    """Return the sharpness and file size of one image.

    ``image_features`` reports resolution and luminance; this adds
    sharpness and file size, so one figure carries all four.
    """
    with Image.open(path) as image:
        grey = np.asarray(image.convert("L"), dtype=np.float32)
    return {
        "sharpness": float(laplacian_variance(grey)),
        "file_size_kb": path.stat().st_size / 1024.0,
    }


def stimulus_features(dataset_dir: Any) -> Tuple[str, Dict[str, List]]:
    """Return a set's modality and its features, per stimulus.

    Parameters
    ----------
    dataset_dir : path-like
        A stimulus set, holding events files.

    Returns
    -------
    (str, dict)
        The modality, and each feature mapped to one value per
        stimulus in the order the events files list them.
    """
    paths = stimulus_files(dataset_dir)
    modality = detect_modality(paths)
    rows = []
    for path in paths:
        row = dict(FEATURES_BY_MODALITY[modality](path))
        if modality == "image":
            row.update(_image_extras(Path(path)))
        rows.append(row)
    return modality, {name: [row[name] for row in rows] for name in rows[0]}


def _half_violin(
    ax: Axes, values: Sequence[float], position: float, colour: str
) -> None:
    """The cloud: a density, drawn to the right of ``position``."""
    if len(set(values)) < 2:
        # A feature that never varies has no density to estimate.
        return
    parts = ax.violinplot(
        [values],
        positions=[position],
        widths=0.9,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body in parts["bodies"]:
        vertices = body.get_paths()[0].vertices
        # Keep the right half, so the rain has room on the left.
        vertices[:, 0] = np.clip(vertices[:, 0], position, np.inf)
        body.set_facecolor(colour)
        body.set_alpha(0.35)
        body.set_edgecolor("none")


def _note_constant(
    ax: Axes, values_per_set: Sequence[Sequence[float]]
) -> None:
    """Give a feature that never varies a readable axis, and say so.

    Matplotlib expands a zero-range axis by a few parts in a hundred,
    so a set of mono recordings came out on an axis from 0.96 to 1.04,
    which reads as variation that is not there.
    """
    flat = [value for values in values_per_set for value in values]
    low, high = min(flat), max(flat)
    if low != high:
        return
    pad = max(abs(low) * 0.1, 0.5)
    ax.set_ylim(low - pad, high + pad)
    ax.text(
        0.5,
        0.88,
        f"constant at {low:g}",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="0.35",
    )


def plot_raincloud_panel(
    ax: Axes,
    values_per_set: Sequence[Sequence[float]],
    labels: Sequence[str],
    feature: str,
    colors: Optional[Sequence[str]] = None,
) -> Axes:
    """Draw cloud, box and rain for one feature, one column per set.

    ``colors`` names the colour of each set, in order, and defaults to
    the Okabe-Ito series.
    """
    rng = np.random.default_rng(0)
    drawn = _colours_for(len(values_per_set), colors)
    for index, values in enumerate(values_per_set):
        colour = drawn[index]
        _half_violin(ax, values, index, colour)
        # The median line and the mean marker are drawn wider than the
        # box, and stay visible when the box collapses: a feature
        # constant within a set, or one whose quartiles are narrow
        # against an axis the other set stretches.
        ax.boxplot(
            [values],
            positions=[index - 0.12],
            widths=0.12,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.8},
            whiskerprops={"color": "0.3"},
            capprops={"color": "0.3"},
            showmeans=True,
            meanprops={
                "marker": "D",
                "markersize": 4.5,
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markeredgewidth": 0.9,
            },
        )
        # The rain: one point per stimulus, jittered so that
        # overlapping values stay countable.
        jitter = rng.normal(0, 0.035, len(values))
        ax.scatter(
            np.full(len(values), index - 0.30) + jitter,
            values,
            s=12,
            alpha=_ALPHA,
            color=colour,
            edgecolor="none",
            zorder=3,
        )

    _note_constant(ax, values_per_set)
    ax.set_xticks(range(len(values_per_set)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(values_per_set) - 0.3)
    ax.set_title(feature.replace("_", " "))
    _despine(ax)
    return ax


def plot_stimulus_comparison(
    path_a: Any,
    path_b: Any,
    *,
    labels: Sequence[str] = ("a", "b"),
    colors: Optional[Sequence[str]] = None,
    features: Optional[Sequence[str]] = None,
    ncols: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """Draw two stimulus sets' shared features as rainclouds.

    Each panel shows the same values three ways: a half violin for the
    distribution's shape, a box for its quartiles, and one point per
    stimulus. The summaries :func:`compare_stimulus_sets` reports
    cannot show how many stimuli lie behind a mean, nor whether a
    distribution has one mode or two.

    Parameters
    ----------
    path_a, path_b : path-like
        The two stimulus sets, each holding events files.
    labels : sequence of str
        What to call each set, on the axes and in the legend.
    colors : sequence of str, optional
        The colour of each set, in order. Defaults to the Okabe-Ito
        series.
    features : sequence of str, optional
        Which features to draw, in order. Defaults to every feature
        the two sets share, sorted.
    ncols : int, optional
        Columns in the panel grid. Chosen from the feature count by
        default.
    figsize : (float, float), optional
        Scaled to the grid by default.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If the two sets are of different modalities, or if fewer
        colours than sets were given.
    """
    drawn = _colours_for(len(labels), colors)
    modality_a, table_a, table_b = _same_modality_features(path_a, path_b)

    shared = list(features or sorted(set(table_a) & set(table_b)))
    fig, axes_flat = _panel_grid(len(shared), ncols, figsize)
    _draw_raincloud_panels(
        axes_flat, shared, (table_a, table_b), labels, drawn
    )

    fig.suptitle(f"{modality_a} stimulus features", y=1.0)
    fig.tight_layout(rect=[0, 0.05, 1, 0.98])
    _stimulus_set_legend(fig, drawn, labels)
    return fig


def _same_modality_features(
    path_a: Any, path_b: Any
) -> Tuple[str, Dict[str, List], Dict[str, List]]:
    """Read both sets' stimulus features, checking their modality.

    Returns
    -------
    tuple
        The shared modality and the feature table of each set.

    Raises
    ------
    ValueError
        If the two sets are of different modalities.
    """
    modality_a, table_a = stimulus_features(path_a)
    modality_b, table_b = stimulus_features(path_b)
    if modality_a != modality_b:
        raise ValueError(
            f"a {modality_a} set cannot be compared with a "
            f"{modality_b} set"
        )
    return modality_a, table_a, table_b


def _panel_grid(
    n_panels: int,
    ncols: Optional[int],
    figsize: Optional[Tuple[float, float]],
) -> Tuple[Figure, np.ndarray]:
    """Create the panel grid of a stimulus comparison.

    Returns
    -------
    tuple
        The figure and its axes, flattened in row order.
    """
    # Four panels read better as two rows of two than as a row of
    # three and a stranded fourth.
    ncols = ncols or (2 if n_panels <= 4 else 3)
    rows = math.ceil(n_panels / ncols)
    figsize = figsize or (3.7 * ncols, 3.3 * rows)
    fig, axes = plt.subplots(rows, ncols, figsize=figsize, squeeze=False)
    return fig, axes.ravel()


def _draw_raincloud_panels(
    axes_flat: np.ndarray,
    features: Sequence[str],
    tables: Tuple[Dict[str, List], Dict[str, List]],
    labels: Sequence[str],
    drawn: Sequence[str],
) -> None:
    """Draw one raincloud panel per feature and hide the unused axes."""
    table_a, table_b = tables
    for feature, ax in zip(features, axes_flat):
        plot_raincloud_panel(
            ax,
            [table_a[feature], table_b[feature]],
            labels,
            feature,
            colors=drawn,
        )
    for extra_ax in axes_flat[len(features) :]:
        extra_ax.set_visible(False)


def _stimulus_set_legend(
    fig: Figure, drawn: Sequence[str], labels: Sequence[str]
) -> None:
    """Add a legend naming each set in its colour below the panels."""
    fig.legend(
        handles=[
            Patch(
                facecolor=drawn[index],
                alpha=_ALPHA,
                edgecolor="none",
                label=label,
            )
            for index, label in enumerate(labels)
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=len(labels),
        frameon=False,
        fontsize=10,
    )
