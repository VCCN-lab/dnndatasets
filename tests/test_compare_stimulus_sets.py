"""Tests for comparing two stimulus sets on basic stimulus features.

Two sets built for the same experiment can differ in ways that change
a result without changing a label: images of different resolution or
luminance, clips of different duration or level. A brief comparison of
basic features is enough to see such a difference before it is
mistaken for an effect.

The comparison reads each set's events files, so it works on what a
download produced.
"""

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from dnndatasets.diagnostics.compare import compare_stimulus_sets


def _image_set(root, sizes, luminance):
    """Write a minimal stimulus set of images and its events file."""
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
    """Write a minimal stimulus set of audio clips and its events file."""
    stimuli = root / "stimuli" / "train"
    stimuli.mkdir(parents=True)
    rows = ["identity_folder\tclass_name\tstim_file"]
    for index, duration in enumerate(durations):
        name = f"{index:04d}.wav"
        samples = np.full(
            int(sample_rate * duration), amplitude, dtype=np.float32
        )
        sf.write(stimuli / name, samples, sample_rate)
        rows.append(f"class_0000\tsound\tstimuli/train/{name}")
    (root / "events_train.tsv").write_text("\n".join(rows) + "\n")
    return root


def test_image_sets_are_compared_on_their_pixels(tmp_path):
    """Image sets are compared on their size and luminance. Each
    feature reports its mean, spread, minimum and maximum, and the
    difference between the two sets' means is reported per feature."""
    a = _image_set(tmp_path / "a", [(48, 48), (80, 80)], luminance=40)
    b = _image_set(tmp_path / "b", [(32, 32), (32, 32)], luminance=200)

    result = compare_stimulus_sets(a, b)
    width = result["sets"]["a"]["width"]

    assert result["modality"] == "image"
    assert set(width) == {"mean", "sd", "min", "max"}
    assert (width["mean"], width["min"], width["max"]) == (64, 48, 80)
    assert result["sets"]["b"]["width"]["mean"] == 32
    assert result["difference"]["width"] == 32
    assert result["sets"]["a"]["mean_luminance"]["mean"] < (
        result["sets"]["b"]["mean_luminance"]["mean"]
    )


def test_audio_sets_are_compared_on_their_waveforms(tmp_path):
    """Audio sets are compared on duration, sample rate and level."""
    a = _audio_set(tmp_path / "a", [1.0, 1.0], 16000, amplitude=0.1)
    b = _audio_set(tmp_path / "b", [0.5, 0.5], 22050, amplitude=0.5)

    result = compare_stimulus_sets(a, b)

    assert result["modality"] == "audio"
    assert result["sets"]["a"]["duration_s"]["mean"] == pytest.approx(1.0)
    assert result["sets"]["b"]["sample_rate"]["mean"] == 22050
    assert result["sets"]["a"]["rms"]["mean"] < (
        result["sets"]["b"]["rms"]["mean"]
    )
    assert result["sets"]["a"]["channels"]["mean"] == 1


def test_comparing_different_modalities_is_reported(tmp_path):
    """Comparing an image set with an audio set raises."""
    a = _image_set(tmp_path / "a", [(8, 8)], luminance=10)
    b = _audio_set(tmp_path / "b", [0.1], 16000, amplitude=0.1)

    with pytest.raises(ValueError, match="image.*audio|audio.*image"):
        compare_stimulus_sets(a, b)


def test_a_set_with_no_events_file_is_reported(tmp_path):
    """A set without an events file raises and names the events file."""
    a = _image_set(tmp_path / "a", [(8, 8)], luminance=10)
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(FileNotFoundError, match="events"):
        compare_stimulus_sets(a, empty)


def _video_set(root, sizes, frames, rate):
    """Write a minimal stimulus set of video clips and its events file."""
    av = pytest.importorskip("av")
    stimuli = root / "stimuli" / "all"
    stimuli.mkdir(parents=True)
    rows = ["identity_folder\tclass_name\tstim_file"]
    for index, (width, height) in enumerate(sizes):
        name = f"{index:04d}.mp4"
        with av.open(str(stimuli / name), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=rate)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            for number in range(frames):
                array = np.full((height, width, 3), number * 8, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(array, format="rgb24")
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        rows.append(f"class_0000\taction\tstimuli/all/{name}")
    (root / "events_all.tsv").write_text("\n".join(rows) + "\n")
    return root


def test_video_sets_are_compared_on_their_containers(tmp_path):
    """Video sets are compared on frame size, frame count and duration."""
    a = _video_set(tmp_path / "a", [(64, 48), (64, 48)], frames=10, rate=10)
    b = _video_set(tmp_path / "b", [(32, 24), (32, 24)], frames=20, rate=20)

    result = compare_stimulus_sets(a, b)

    assert result["modality"] == "video"
    assert result["sets"]["a"]["width"]["mean"] == 64
    assert result["sets"]["b"]["width"]["mean"] == 32
    assert result["sets"]["a"]["frame_rate"]["mean"] == 10
    assert result["sets"]["b"]["n_frames"]["mean"] == 20
    assert result["sets"]["a"]["duration_s"]["mean"] == pytest.approx(
        1.0, abs=0.2
    )


def test_video_without_a_reader_is_reported(tmp_path, monkeypatch):
    """A missing reader must be named, not reported as no stimuli."""
    import sys

    a = _video_set(tmp_path / "a", [(32, 24)], frames=4, rate=8)
    b = _video_set(tmp_path / "b", [(32, 24)], frames=4, rate=8)
    monkeypatch.setitem(sys.modules, "av", None)

    with pytest.raises(ImportError, match="av"):
        compare_stimulus_sets(a, b)


def _tone_set(root, frequency, sample_rate=16000, amplitude=0.5, duration=1.0):
    """Write a stimulus set of pure tones at one frequency."""
    stimuli = root / "stimuli" / "train"
    stimuli.mkdir(parents=True)
    rows = ["identity_folder\tclass_name\tstim_file"]
    time = np.arange(int(sample_rate * duration)) / sample_rate
    samples = (amplitude * np.sin(2 * np.pi * frequency * time)).astype(
        np.float32
    )
    for index in range(2):
        name = f"{index:04d}.wav"
        sf.write(stimuli / name, samples, sample_rate)
        rows.append(f"class_0000\ttone\tstimuli/train/{name}")
    (root / "events_train.tsv").write_text("\n".join(rows) + "\n")
    return root


def test_the_spectral_centroid_follows_the_frequency(tmp_path):
    """Where the energy sits in frequency, as one number.

    Two sound sets can match on duration and level and still differ in
    brightness, which any frequency-tuned model or auditory region
    responds to. A pure tone puts all of its energy at one frequency,
    so the centroid of a set of them is that frequency.
    """
    from dnndatasets.diagnostics.compare import audio_features

    low = audio_features(
        next(
            (_tone_set(tmp_path / "low", 500) / "stimuli" / "train").glob(
                "*.wav"
            )
        )
    )
    high = audio_features(
        next(
            (_tone_set(tmp_path / "high", 4000) / "stimuli" / "train").glob(
                "*.wav"
            )
        )
    )

    assert low["spectral_centroid_hz"] == pytest.approx(500, rel=0.05)
    assert high["spectral_centroid_hz"] == pytest.approx(4000, rel=0.05)


def test_the_peak_amplitude_separates_level_from_dynamics(tmp_path):
    """RMS alone cannot tell a quiet clip from a clipped one.

    Two sets normalised differently, or one of them clipped, differ in
    peak while their RMS can agree.
    """
    from dnndatasets.diagnostics.compare import audio_features

    quiet = _audio_set(tmp_path / "quiet", [1.0], 16000, amplitude=0.2)
    full = _audio_set(tmp_path / "full", [1.0], 16000, amplitude=1.0)

    quiet_peak = audio_features(
        next((quiet / "stimuli" / "train").glob("*.wav"))
    )["peak_amplitude"]
    full_peak = audio_features(
        next((full / "stimuli" / "train").glob("*.wav"))
    )["peak_amplitude"]

    assert quiet_peak == pytest.approx(0.2, abs=1e-3)
    assert full_peak == pytest.approx(1.0, abs=1e-3)
