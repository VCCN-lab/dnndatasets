"""Tests for the raincloud figure that compares two stimulus sets.

``compare_stimulus_sets`` reports a mean, a standard deviation and a
range per feature. Those summaries cannot show how many stimuli lie
behind them, nor whether a distribution has one mode or two: UCF101's
frame rate reads as a mean of 26 when the clips are in fact mostly 25
with a few at 30.

So each feature is drawn three ways at once: a half violin for the
shape, a box for the quartiles, and one point per stimulus.

For images the figure also carries sharpness and file size.
"""

import matplotlib
import numpy as np
import pytest
import soundfile as sf
from PIL import Image


@pytest.fixture(autouse=True)
def _matplotlib_agg_backend():
    """Force a headless matplotlib backend for all plotting tests."""
    import matplotlib

    matplotlib.use("Agg", force=True)


def _image_set(root, sizes, luminance):
    """Write an image stimulus set of uniform-luminance PNGs."""
    stimuli = root / "stimuli" / "train"
    stimuli.mkdir(parents=True)
    rows = ["identity_folder\tclass_name\tstim_file"]
    for index, (width, height) in enumerate(sizes):
        name = f"{index:04d}.png"
        array = np.full((height, width, 3), luminance, dtype=np.uint8)
        Image.fromarray(array).save(stimuli / name)
        rows.append(f"class_0000\tthing\tstimuli/train/{name}")
    (root / "events_train.tsv").write_text("\n".join(rows) + "\n")
    return root


def _audio_set(root, durations, sample_rate, amplitude):
    """Write an audio stimulus set of 440 Hz sine-tone WAVs."""
    stimuli = root / "stimuli" / "train"
    stimuli.mkdir(parents=True)
    rows = ["identity_folder\tclass_name\tstim_file"]
    for index, duration in enumerate(durations):
        name = f"{index:04d}.wav"
        time = np.arange(int(sample_rate * duration)) / sample_rate
        samples = (amplitude * np.sin(2 * np.pi * 440 * time)).astype(
            np.float32
        )
        sf.write(stimuli / name, samples, sample_rate)
        rows.append(f"class_0000\tsound\tstimuli/train/{name}")
    (root / "events_train.tsv").write_text("\n".join(rows) + "\n")
    return root


def _visible(figure):
    """Return the figure's visible axes."""
    return [ax for ax in figure.axes if ax.get_visible()]


def test_a_figure_is_returned_with_one_panel_per_feature(tmp_path):
    """The comparison returns a figure with one panel per feature, each
    labelling the two sets with the names given. The rain is one point
    per stimulus, not a summary of them.

    A zero-range axis is expanded by matplotlib into false variation:
    mono recordings came out on an axis from 0.96 to 1.04, which reads
    as a spread that is not there. A constant feature is drawn on a
    wide axis and said to be constant.
    """
    from matplotlib.figure import Figure

    from dnndatasets.diagnostics.compare import audio_features
    from dnndatasets.diagnostics.plotting import plot_stimulus_comparison

    a = _audio_set(tmp_path / "a", [1.0] * 5, 16000, amplitude=0.2)
    b = _audio_set(tmp_path / "b", [1.0] * 3, 16000, amplitude=0.8)
    expected = len(
        audio_features(next((a / "stimuli" / "train").glob("*.wav")))
    )

    figure = plot_stimulus_comparison(a, b, labels=("ESC-50", "VGGSound"))
    visible = _visible(figure)
    drawn = sum(
        collection.get_offsets().shape[0]
        for collection in visible[0].collections
        if collection.get_offsets() is not None
    )
    channels = {ax.get_title(): ax for ax in visible}["channels"]
    low, high = channels.get_ylim()

    assert isinstance(figure, Figure)
    assert len(visible) == expected
    assert drawn >= 8
    assert [text.get_text() for text in visible[0].get_xticklabels()] == [
        "ESC-50",
        "VGGSound",
    ]
    assert high - low >= 0.9
    assert any("constant" in text.get_text() for text in channels.texts)


def test_an_image_set_carries_the_image_only_features(tmp_path):
    """An image comparison carries sharpness, file size and mean
    luminance."""
    from dnndatasets.diagnostics.plotting import plot_stimulus_comparison

    a = _image_set(tmp_path / "a", [(32, 32), (48, 32)], luminance=40)
    b = _image_set(tmp_path / "b", [(32, 32), (64, 32)], luminance=200)

    figure = plot_stimulus_comparison(a, b)
    titles = {ax.get_title() for ax in _visible(figure)}

    assert {"sharpness", "file size kb"} <= titles
    assert "mean luminance" in titles


def test_two_modalities_cannot_be_compared(tmp_path):
    """Comparing an image set with an audio set raises."""
    from dnndatasets.diagnostics.plotting import plot_stimulus_comparison

    images = _image_set(tmp_path / "a", [(32, 32)], luminance=40)
    sounds = _audio_set(tmp_path / "b", [1.0], 16000, amplitude=0.2)

    with pytest.raises(ValueError, match="image.*audio|audio.*image"):
        plot_stimulus_comparison(images, sounds)


def test_a_chosen_subset_of_features_is_drawn(tmp_path):
    """Only the features asked for are drawn."""
    from dnndatasets.diagnostics.plotting import plot_stimulus_comparison

    a = _audio_set(tmp_path / "a", [1.0], 16000, amplitude=0.2)
    b = _audio_set(tmp_path / "b", [1.0], 16000, amplitude=0.8)

    figure = plot_stimulus_comparison(a, b, features=["rms", "duration_s"])

    assert [ax.get_title() for ax in _visible(figure)] == ["rms", "duration s"]


@pytest.mark.parametrize(
    "colors, expected",
    [
        pytest.param(
            ("#3c3c5f", "#e58a77"), {"#3c3c5f", "#e58a77"}, id="chosen"
        ),
        pytest.param(None, {"#0072b2", "#e69f00"}, id="okabe-ito-default"),
    ],
)
def test_the_series_colours_can_be_chosen(tmp_path, colors, expected):
    """A figure drawn beside others has to carry their palette, and
    the scatter is where a set's colour is visible. Okabe-Ito is what
    a caller naming no colours gets."""
    from dnndatasets.diagnostics.plotting import plot_stimulus_comparison

    a = _image_set(tmp_path / "a", [(8, 8), (10, 10)], 40)
    b = _image_set(tmp_path / "b", [(8, 8), (12, 12)], 200)

    figure = plot_stimulus_comparison(a, b, labels=("a", "b"), colors=colors)

    drawn = {
        matplotlib.colors.to_hex(collection.get_facecolor()[0]).lower()
        for axis in _visible(figure)
        for collection in axis.collections
        if len(collection.get_facecolor())
    }
    assert expected <= drawn


def test_too_few_colours_for_the_sets_is_refused(tmp_path):
    """One colour for two sets would draw them alike and say
    nothing."""
    from dnndatasets.diagnostics.plotting import plot_stimulus_comparison

    a = _image_set(tmp_path / "a", [(8, 8)], 40)
    b = _image_set(tmp_path / "b", [(8, 8)], 200)

    with pytest.raises(ValueError, match="colors"):
        plot_stimulus_comparison(a, b, labels=("a", "b"), colors=("#3c3c5f",))
