"""Tests for :mod:`dnndatasets.diagnostics`.

These cover the result types, image statistics, class populations, the
runner, the filters and the plotting functions.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def real_image_dataset(mock_digiface_dataset):
    """Overwrite the mock ``.jpg`` stub files with real PIL images.

    The existing ``mock_digiface_dataset`` fixture writes ``.jpg`` files
    whose contents are plain text ("mock image ...").  The diagnostics
    code decodes actual pixel data, so we replace each stub with a small
    synthetic RGB image while keeping the directory structure.  The
    ``mock_digiface_dataset`` fixture's ``temp_dir`` teardown still
    cleans everything up.

    Two identities get a distinct constant colour so channel-mean
    aggregation is non-trivial; the rest get a fixed low-noise pattern
    so sharpness variance is measurable.
    """
    stimuli_dir = mock_digiface_dataset / "stimuli"
    rng = np.random.default_rng(0)
    for identity_dir in sorted(stimuli_dir.iterdir()):
        for img_idx, img_path in enumerate(sorted(identity_dir.glob("*.jpg"))):
            if identity_dir.name == "id_000000":
                arr = np.full((32, 32, 3), fill_value=200, dtype=np.uint8)
            elif identity_dir.name == "id_000001":
                arr = np.full((32, 32, 3), fill_value=50, dtype=np.uint8)
            else:
                arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
    return mock_digiface_dataset


@pytest.fixture
def real_image_paths(real_image_dataset):
    """Flat list of all ``.jpg`` paths from ``real_image_dataset``."""
    return sorted((real_image_dataset / "stimuli").rglob("*.jpg"))


@pytest.fixture
def real_image_labels(real_image_dataset):
    """Per-image class-index labels matching ``real_image_paths``."""
    stim = real_image_dataset / "stimuli"
    class_dirs = sorted(p for p in stim.iterdir() if p.is_dir())
    class_to_idx = {p.name: idx for idx, p in enumerate(class_dirs)}
    labels = []
    for img in sorted(stim.rglob("*.jpg")):
        labels.append(class_to_idx[img.parent.name])
    return np.asarray(labels)


# ---------------------------------------------------------------------------
# types.py
# ---------------------------------------------------------------------------


def test_dataset_diagnostics_summary_returns_json_safe_dict():
    """A diagnostics summary is a dict that serialises to JSON."""
    from dnndatasets.diagnostics.types import DatasetDiagnostics

    diag = DatasetDiagnostics(
        name="mock",
        n_images=4,
        n_classes=2,
        paths=[Path(f"/a/{i}.jpg") for i in range(4)],
        resolutions_w=np.array([32, 32, 64, 64]),
        resolutions_h=np.array([32, 32, 64, 64]),
        file_sizes_kb=np.array([1.0, 1.0, 2.0, 2.0]),
        channel_means=np.array([[100, 100, 100]] * 2 + [[200, 200, 200]] * 2),
        sharpness=np.array([1.0, 2.0, 3.0, 4.0]),
        class_labels=np.array([0, 0, 1, 1]),
        class_populations=np.array([2, 2]),
    )
    out = diag.summary()
    assert isinstance(out, dict)
    assert out["name"] == "mock"
    assert out["n_images"] == 4
    assert out["n_classes"] == 2
    # Serialisation round-trip proves JSON-safety.
    json.dumps(out)


def test_dataset_comparison_summary_and_to_json(tmp_path):
    """A comparison summarises and writes JSON keyed by dataset name."""
    from dnndatasets.diagnostics.types import (
        DatasetComparison,
        DatasetDiagnostics,
    )

    def _build(name):
        """Build a two-image diagnostics record with the given name."""
        return DatasetDiagnostics(
            name=name,
            n_images=2,
            n_classes=1,
            paths=[Path(f"/{name}/0.jpg"), Path(f"/{name}/1.jpg")],
            resolutions_w=np.array([32, 32]),
            resolutions_h=np.array([32, 32]),
            file_sizes_kb=np.array([1.0, 1.0]),
            channel_means=np.zeros((2, 3)),
            sharpness=np.array([1.0, 1.0]),
            class_labels=np.array([0, 0]),
            class_populations=np.array([2]),
        )

    comp = DatasetComparison(diagnostics={"a": _build("a"), "b": _build("b")})
    summary = comp.summary()
    assert set(summary.keys()) == {"a", "b"}
    out_path = tmp_path / "comparison.json"
    comp.to_json(out_path)
    assert out_path.is_file()
    round_trip = json.loads(out_path.read_text())
    assert set(round_trip.keys()) == {"a", "b"}


# ---------------------------------------------------------------------------
# image_stats.py
# ---------------------------------------------------------------------------


def test_compute_image_stats_full_arrays_have_matching_length(
    real_image_paths,
):
    """Each statistic holds one entry per image, and channel means lie
    in the 0 to 255 pixel range."""
    from dnndatasets.diagnostics.image_stats import compute_image_stats

    n = len(real_image_paths)
    stats = compute_image_stats(real_image_paths)
    assert stats["resolutions_w"].shape == (n,)
    assert stats["resolutions_h"].shape == (n,)
    assert stats["file_sizes_kb"].shape == (n,)
    assert stats["channel_means"].shape == (n, 3)
    assert stats["sharpness"].shape == (n,)
    means = stats["channel_means"]
    assert means.min() >= 0.0
    assert means.max() <= 255.0
    # The two constant-colour identities produce channel means near
    # their fill values (200 and 50).
    assert (means >= 190).any()
    assert (means <= 60).any()


def test_compute_image_stats_sample_size_is_deterministic_under_seed(
    real_image_paths,
):
    """A seeded sample yields the same statistics on every call."""
    from dnndatasets.diagnostics.image_stats import compute_image_stats

    n = len(real_image_paths)
    stats_a = compute_image_stats(
        real_image_paths, sample_size=n // 2, seed=42
    )
    stats_b = compute_image_stats(
        real_image_paths, sample_size=n // 2, seed=42
    )
    assert stats_a["resolutions_w"].shape == (n // 2,)
    np.testing.assert_array_equal(
        stats_a["resolutions_w"], stats_b["resolutions_w"]
    )
    np.testing.assert_array_equal(
        stats_a["file_sizes_kb"], stats_b["file_sizes_kb"]
    )


def test_laplacian_variance_is_lower_for_uniform_image():
    """Laplacian variance of a noisy image is a positive float, and a
    uniform image is less sharp than a noisy one."""
    from dnndatasets.diagnostics.image_stats import laplacian_variance

    uniform = np.full((64, 64), fill_value=128, dtype=np.uint8)
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
    value = laplacian_variance(noisy)
    assert isinstance(value, float)
    assert value > 0.0
    assert laplacian_variance(uniform) < value


# ---------------------------------------------------------------------------
# class_population.py
# ---------------------------------------------------------------------------


def test_compute_class_populations_covers_missing_classes():
    """A class with no images is counted as zero."""
    from dnndatasets.diagnostics.class_population import (
        compute_class_populations,
    )

    # Class 1 has no members; should still appear as 0.
    labels = np.array([0, 0, 2, 2, 2])
    populations = compute_class_populations(labels)
    assert populations.tolist() == [2, 0, 3]


def test_compute_pool_populations_walks_class_subdirs(real_image_dataset):
    """Pool populations count the images in each class directory."""
    from dnndatasets.diagnostics.class_population import (
        compute_pool_populations,
    )

    stim = real_image_dataset / "stimuli"
    class_names = sorted(p.name for p in stim.iterdir() if p.is_dir())
    populations = compute_pool_populations(stim, class_names)
    assert populations.shape == (len(class_names),)
    # ``mock_digiface_dataset`` puts 5 images per identity subdir.
    assert populations.tolist() == [5] * len(class_names)


def test_compute_pool_populations_respects_image_exts(tmp_path):
    """Pool populations count only files with the given extensions."""
    from dnndatasets.diagnostics.class_population import (
        compute_pool_populations,
    )

    root = tmp_path / "pool"
    root.mkdir()
    for cls in ("cls_a", "cls_b"):
        (root / cls).mkdir()
        (root / cls / "keep.png").write_bytes(b"")
        (root / cls / "ignore.txt").write_text("not an image")
    populations = compute_pool_populations(
        root, ["cls_a", "cls_b"], image_exts={".png"}
    )
    assert populations.tolist() == [1, 1]


# ---------------------------------------------------------------------------
# runner.py
# ---------------------------------------------------------------------------


def test_run_diagnostics_from_paths_labels_tuple(
    real_image_paths,
    real_image_labels,
):
    """Diagnostics run on a tuple of paths and labels."""
    from dnndatasets.diagnostics.runner import run_diagnostics
    from dnndatasets.diagnostics.types import DatasetDiagnostics

    diag = run_diagnostics((real_image_paths, real_image_labels), name="mock")
    assert isinstance(diag, DatasetDiagnostics)
    assert diag.name == "mock"
    assert diag.n_images == len(real_image_paths)
    assert diag.n_classes == int(np.unique(real_image_labels).size)
    assert diag.resolutions_w.shape == (diag.n_images,)
    assert diag.channel_means.shape == (diag.n_images, 3)
    assert diag.class_populations.shape == (diag.n_classes,)
    # class_populations from mock_digiface_dataset: 5 imgs / identity
    assert diag.class_populations.tolist() == [5] * diag.n_classes


def test_run_diagnostics_from_path_walks_class_subdirs(real_image_dataset):
    """Diagnostics run on a directory of class subdirectories, and
    without a name they are named after the source directory."""
    from dnndatasets.diagnostics.runner import run_diagnostics

    stim = real_image_dataset / "stimuli"
    diag = run_diagnostics(stim)
    # mock fixture: 10 identity subdirs × 5 imgs each
    assert diag.name == "stimuli"
    assert diag.n_images == 50
    assert diag.n_classes == 10
    # class_labels should be integer indices in [0, n_classes)
    assert diag.class_labels.min() == 0
    assert diag.class_labels.max() == 9


def test_run_diagnostics_from_dnn_dataset_loader(real_image_dataset):
    """Diagnostics run on a split of a DNNDatasetLoader."""
    from dnndatasets.data_loaders import DNNDatasetLoader
    from dnndatasets.diagnostics.runner import run_diagnostics

    loader = DNNDatasetLoader(real_image_dataset)
    diag = run_diagnostics(loader, split="train", name="digiface")
    assert diag.n_images == 50
    assert diag.n_classes == 10
    assert diag.class_populations.tolist() == [5] * 10


def test_run_diagnostics_sample_size_is_deterministic_under_seed(
    real_image_paths,
    real_image_labels,
):
    """A seeded sample gives the same diagnostics on every run."""
    from dnndatasets.diagnostics.runner import run_diagnostics

    a = run_diagnostics(
        (real_image_paths, real_image_labels),
        name="mock",
        sample_size=25,
        seed=42,
    )
    b = run_diagnostics(
        (real_image_paths, real_image_labels),
        name="mock",
        sample_size=25,
        seed=42,
    )
    assert a.n_images == 25
    np.testing.assert_array_equal(a.resolutions_w, b.resolutions_w)
    np.testing.assert_array_equal(a.class_labels, b.class_labels)


def test_compare_datasets_returns_dataset_comparison(
    real_image_paths,
    real_image_labels,
):
    """Comparing named sources gives one diagnostics record per name."""
    from dnndatasets.diagnostics.runner import compare_datasets
    from dnndatasets.diagnostics.types import (
        DatasetComparison,
        DatasetDiagnostics,
    )

    # Split the mock into two "halves" so we can assemble two named sources
    # from the same pool without needing a second on-disk fixture.
    half = len(real_image_paths) // 2
    a_src = (real_image_paths[:half], real_image_labels[:half])
    b_src = (real_image_paths[half:], real_image_labels[half:])
    comp = compare_datasets({"a": a_src, "b": b_src})
    assert isinstance(comp, DatasetComparison)
    assert set(comp.diagnostics.keys()) == {"a", "b"}
    for name in ("a", "b"):
        assert isinstance(comp.diagnostics[name], DatasetDiagnostics)
        assert comp.diagnostics[name].name == name


# ---------------------------------------------------------------------------
# filters.py
# ---------------------------------------------------------------------------


def _make_diag(
    name="mock",
    n_per_class=None,
    res_wh=None,
    sizes=None,
    sharps=None,
    paths=None,
):
    """Build a synthetic ``DatasetDiagnostics`` for filter tests.

    ``n_per_class`` gives per-class image counts (e.g. ``[3, 5, 2]`` →
    class 0 has 3 images, class 1 has 5, class 2 has 2).
    """
    from dnndatasets.diagnostics.types import DatasetDiagnostics

    if n_per_class is None:
        n_per_class = [3, 3, 3]
    labels = np.concatenate(
        [
            np.full(count, i, dtype=np.int64)
            for i, count in enumerate(n_per_class)
        ]
    )
    n = int(labels.size)
    if res_wh is None:
        res_wh = np.full((n, 2), 64, dtype=np.int64)
    res_wh = np.asarray(res_wh)
    if sizes is None:
        sizes = np.full(n, 10.0)
    if sharps is None:
        sharps = np.arange(n, dtype=np.float64) + 1.0
    if paths is None:
        paths = [Path(f"/mock/{i}.jpg") for i in range(n)]
    class_populations = np.asarray(n_per_class, dtype=np.int64)
    return DatasetDiagnostics(
        name=name,
        n_images=n,
        n_classes=int(class_populations.size),
        paths=paths,
        resolutions_w=res_wh[:, 0],
        resolutions_h=res_wh[:, 1],
        file_sizes_kb=np.asarray(sizes, dtype=np.float64),
        channel_means=np.zeros((n, 3)),
        sharpness=np.asarray(sharps, dtype=np.float64),
        class_labels=labels,
        class_populations=class_populations,
    )


def test_filter_classes_by_population_drops_small_classes():
    """Classes below the minimum image count are dropped, and a minimum
    of one image keeps every class."""
    from dnndatasets.diagnostics.filters import (
        filter_classes_by_population,
    )
    from dnndatasets.diagnostics.types import FilterResult

    diag = _make_diag(n_per_class=[5, 2, 8, 1])
    result = filter_classes_by_population(diag, min_images=3)
    everything = filter_classes_by_population(diag, min_images=1)
    assert isinstance(result, FilterResult)
    # Classes 0 and 2 survive (5 and 8 members respectively).
    assert result.kept_mask.sum() == 5 + 8
    assert set(result.labels.tolist()) == {0, 2}
    assert len(result.paths) == result.kept_mask.sum()
    assert result.dropped_summary["classes_below_min"] == 2
    assert result.dropped_summary["images_dropped"] == 2 + 1
    assert everything.kept_mask.all()
    assert everything.dropped_summary["classes_below_min"] == 0


def test_filter_images_by_quality_sharpness_percentile():
    """Images below the sharpness percentile are dropped."""
    from dnndatasets.diagnostics.filters import filter_images_by_quality

    # sharps = [1, 2, ..., 10]. p50 = 5.5 → keep values >= 5.5.
    diag = _make_diag(
        n_per_class=[10],
        sharps=np.arange(1.0, 11.0),
    )
    result = filter_images_by_quality(diag, min_sharpness_percentile=50.0)
    assert result.kept_mask.sum() == 5
    assert result.dropped_summary["below_sharpness_percentile"] == 5


def test_filter_images_by_quality_composes_multiple_thresholds():
    """Images below the minimum resolution, in either dimension, and
    below the minimum file size are dropped and counted per threshold;
    an image is kept only when it passes every threshold."""
    from dnndatasets.diagnostics.filters import filter_images_by_quality

    res_wh = np.array([[128, 128], [128, 128], [32, 32], [200, 40]])
    sizes = np.array([50.0, 5.0, 100.0, 200.0])
    diag = _make_diag(n_per_class=[4], res_wh=res_wh, sizes=sizes)
    result = filter_images_by_quality(
        diag, min_resolution=(64, 64), min_file_size_kb=10.0
    )
    # Only image 0 passes both.
    assert result.kept_mask.tolist() == [True, False, False, False]
    assert result.dropped_summary["below_min_resolution"] == 2
    assert result.dropped_summary["below_min_file_size"] == 1


def test_match_datasets_by_property_downsample_larger():
    """Downsampling matches the larger dataset to the smaller's size."""
    from dnndatasets.diagnostics.filters import match_datasets_by_property

    a = _make_diag(name="a", n_per_class=[10])
    b = _make_diag(name="b", n_per_class=[4])
    out = match_datasets_by_property(
        a,
        b,
        property="sharpness",
        method="downsample_larger",
        seed=42,
    )
    assert set(out.keys()) == {"a", "b"}
    # Smaller keeps everything; larger downsampled to smaller's N.
    assert out["b"].kept_mask.all()
    assert out["a"].kept_mask.sum() == 4


def test_match_datasets_by_property_match_bins():
    """Bin matching keeps equal counts from partially overlapping sets."""
    from dnndatasets.diagnostics.filters import match_datasets_by_property

    # Two datasets whose sharpness distributions overlap only partially.
    a = _make_diag(
        name="a",
        n_per_class=[20],
        sharps=np.linspace(0.0, 10.0, 20),
    )
    b = _make_diag(
        name="b",
        n_per_class=[20],
        sharps=np.linspace(5.0, 15.0, 20),
    )
    out = match_datasets_by_property(
        a,
        b,
        property="sharpness",
        method="match_bins",
        seed=42,
    )
    # Both come out with the same count post-matching (mode invariant).
    assert out["a"].kept_mask.sum() == out["b"].kept_mask.sum()
    # And at least one image was dropped from each side (distributions
    # don't fully overlap).
    assert out["a"].kept_mask.sum() < a.n_images
    assert out["b"].kept_mask.sum() < b.n_images


def test_match_datasets_by_property_rejects_unknown_property():
    """Matching on an unknown property raises ValueError."""
    from dnndatasets.diagnostics.filters import match_datasets_by_property

    a = _make_diag(name="a")
    b = _make_diag(name="b")
    with pytest.raises(ValueError, match="property"):
        match_datasets_by_property(
            a,
            b,
            property="not_a_field",
        )


# ---------------------------------------------------------------------------
# plotting.py
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="module")
def _matplotlib_agg_backend():
    """Force a headless matplotlib backend for all plotting tests."""
    import matplotlib

    matplotlib.use("Agg", force=True)


def test_plot_comparison_returns_figure():
    """Plotting a comparison returns a matplotlib Figure, and axes
    beyond the drawn panels are hidden."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from dnndatasets.diagnostics.plotting import plot_comparison
    from dnndatasets.diagnostics.types import DatasetComparison

    a = _make_diag(name="a", n_per_class=[5, 5])
    b = _make_diag(name="b", n_per_class=[3, 7])
    comp = DatasetComparison(diagnostics={"a": a, "b": b})
    # 3×2 grid with default 4 panels → 2 extra axes hidden.
    fig = plot_comparison(comp, ax_grid=(3, 2))
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 6
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 4
    plt.close(fig)


def test_plot_comparison_rejects_unknown_panel():
    """An unknown panel name raises ValueError."""
    from dnndatasets.diagnostics.plotting import plot_comparison
    from dnndatasets.diagnostics.types import DatasetComparison

    a = _make_diag(name="a")
    comp = DatasetComparison(diagnostics={"a": a})
    with pytest.raises(ValueError, match="unknown panel"):
        plot_comparison(comp, panels=("bogus",), ax_grid=(1, 1))


def test_channel_means_panel_draws_boxes_per_dataset_and_channel():
    """The channel-means panel draws one box per dataset and channel."""
    import matplotlib.pyplot as plt

    from dnndatasets.diagnostics.plotting import (
        plot_channel_means_panel,
    )

    a = _make_diag(name="a")
    b = _make_diag(name="b")
    fig, ax = plt.subplots()
    plot_channel_means_panel([a, b], ax)
    # Three channels × two datasets = 6 box patches (patch_artist=True).
    assert len(ax.patches) == 6
    # No per-axis legend is drawn; the composer attaches one at the
    # figure level.
    assert ax.get_legend() is None
    plt.close(fig)
