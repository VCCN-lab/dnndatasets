"""Comparison of two stimulus sets on basic stimulus features.

Two sets assembled for the same experiment can differ in ways that
change a result without changing a label: images of different
resolution or luminance, clips of different duration or level. These
summaries are enough to notice such a difference before it is taken for
an effect. They describe the stimuli, not the representations a model
builds from them.

The stimulus files are read from each set's events files, so the
comparison works on what a download produced.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

from dnndatasets.events import events_files

IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
)
AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff"})
VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})

SUFFIXES_BY_MODALITY = {
    "image": IMAGE_SUFFIXES,
    "audio": AUDIO_SUFFIXES,
    "video": VIDEO_SUFFIXES,
}


def stimulus_files(dataset_dir: Any) -> List[Path]:
    """Return the stimulus files a set's events files point at.

    Raises
    ------
    FileNotFoundError
        If the directory holds no events file.
    """
    root = Path(dataset_dir)
    events = events_files(root)
    if not events:
        raise FileNotFoundError(
            f"no events file in {root}; a stimulus set records its "
            f"stimuli in events_<split>.tsv or events.tsv"
        )

    paths: List[Path] = []
    for table_path in events:
        table = pd.read_csv(table_path, sep="\t")
        column = "stim_file" if "stim_file" in table.columns else "image"
        if column not in table.columns:
            raise ValueError(
                f"{table_path.name} names no stimulus files: expected a "
                f"stim_file column"
            )
        paths.extend(root / str(value) for value in table[column])
    return paths


def detect_modality(paths: Iterable[Path]) -> str:
    """Return the modality of a set of stimulus files.

    Raises
    ------
    ValueError
        If the files are of no known modality, or of several.
    """
    found = set()
    for path in paths:
        suffix = path.suffix.lower()
        for modality, suffixes in SUFFIXES_BY_MODALITY.items():
            if suffix in suffixes:
                found.add(modality)
                break
        else:
            raise ValueError(f"{path.name} is of no known modality")

    if len(found) != 1:
        raise ValueError(
            f"the stimuli are of several modalities: {sorted(found)}"
        )
    return found.pop()


def image_features(path: Path) -> Dict[str, float]:
    """Resolution, shape and luminance of one image."""
    with Image.open(path) as image:
        width, height = image.size
        grey = np.asarray(image.convert("L"), dtype=np.float64)

    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": width / height,
        "mean_luminance": float(grey.mean()),
        "rms_contrast": float(grey.std()),
    }


def spectral_centroid(samples: np.ndarray, sample_rate: int) -> float:
    """Return the energy-weighted mean frequency of a waveform, in Hz.

    Two sets can agree on duration and level and still differ in where
    their energy sits, which anything frequency-tuned responds to. A
    set resampled to 16 kHz carries nothing above 8 kHz, so its
    centroid is bounded below a 44.1 kHz set's whatever it contains.

    Silence has no centroid to report, and is given 0.
    """
    mono = samples.mean(axis=1) if samples.ndim > 1 else samples
    magnitude = np.abs(np.fft.rfft(mono))
    total = magnitude.sum()
    if total == 0:
        return 0.0
    frequencies = np.fft.rfftfreq(mono.size, d=1.0 / sample_rate)
    return float((frequencies * magnitude).sum() / total)


def audio_features(path: Path) -> Dict[str, float]:
    """Sample rate, duration, channels, level and spectrum of one clip."""
    samples, sample_rate = sf.read(path, always_2d=True)
    return {
        "sample_rate": float(sample_rate),
        "duration_s": samples.shape[0] / sample_rate,
        "channels": float(samples.shape[1]),
        "rms": float(np.sqrt(np.mean(np.square(samples)))),
        # Peak separates a quiet clip from a clipped one, which RMS
        # alone cannot: two sets normalised differently can agree on
        # RMS and differ here.
        "peak_amplitude": float(np.max(np.abs(samples))),
        "spectral_centroid_hz": spectral_centroid(samples, sample_rate),
    }


def _video_reader():
    """Return the PyAV module, reporting its absence.

    The check is skipped when the module is already loaded, since
    ``find_spec`` inspects an attribute a loaded module may not carry.
    """
    if (
        sys.modules.get("av") is None
        and importlib.util.find_spec("av") is None
    ):
        raise ImportError(
            "comparing video stimuli needs av, which is not installed. "
            "Install it with the video extra: `uv sync --extra video`."
        )

    import av

    return av


def video_features(path: Path) -> Dict[str, float]:
    """Resolution, rate, duration and length of one clip.

    Read from the container metadata, so no frames are decoded.
    """
    av = _video_reader()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        frames = stream.frames
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None and stream.time_base
            else (float(frames) / float(rate) if rate else 0.0)
        )
        return {
            "width": float(stream.codec_context.width),
            "height": float(stream.codec_context.height),
            "aspect_ratio": (
                stream.codec_context.width / stream.codec_context.height
            ),
            "frame_rate": float(rate) if rate else 0.0,
            "n_frames": float(frames),
            "duration_s": duration,
        }


FEATURES_BY_MODALITY = {
    "image": image_features,
    "audio": audio_features,
    "video": video_features,
}


def summarise(values: Sequence[float]) -> Dict[str, float]:
    """Describe a feature's distribution over one set."""
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def describe_stimulus_set(dataset_dir: Any) -> Dict[str, Any]:
    """Summarise one stimulus set's basic features by modality."""
    paths = stimulus_files(dataset_dir)
    modality = detect_modality(paths)

    rows = [FEATURES_BY_MODALITY[modality](path) for path in paths]
    return {
        "modality": modality,
        "n_stimuli": len(rows),
        "features": {
            name: summarise([row[name] for row in rows]) for name in rows[0]
        },
    }


def compare_stimulus_sets(path_a: Any, path_b: Any) -> Dict[str, Any]:
    """Compare two stimulus sets on their basic stimulus features.

    Parameters
    ----------
    path_a, path_b : path-like
        The two stimulus sets, each holding events files.

    Returns
    -------
    dict
        ``modality``, the per-set distribution of every feature under
        ``sets``, and the difference of their means under
        ``difference``.

    Raises
    ------
    ValueError
        If the two sets are of different modalities.
    """
    first = describe_stimulus_set(path_a)
    second = describe_stimulus_set(path_b)

    if first["modality"] != second["modality"]:
        raise ValueError(
            f"a {first['modality']} set cannot be compared with a "
            f"{second['modality']} set"
        )

    return {
        "modality": first["modality"],
        "sets": {
            "a": first["features"],
            "b": second["features"],
        },
        "n_stimuli": {"a": first["n_stimuli"], "b": second["n_stimuli"]},
        "difference": {
            name: first["features"][name]["mean"]
            - second["features"][name]["mean"]
            for name in first["features"]
        },
    }
