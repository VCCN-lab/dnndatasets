"""Per-image scalar statistics used by :mod:`dnndatasets.diagnostics`.

Depends on :mod:`PIL` and :mod:`numpy` only.  :mod:`torch` is not
imported at module load so callers that skip embedding do not pay for
it.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from PIL import Image


def laplacian_variance(image: np.ndarray) -> float:
    """Return the variance of the discrete Laplacian of ``image``.

    Higher values indicate more high-frequency content, i.e. sharper
    images.  Uses the standard 3×3 5-point Laplacian kernel
    (``[[0,1,0],[1,-4,1],[0,1,0]]``) applied via slicing over an
    edge-padded copy of the input.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Grayscale image, integer or float.

    Returns
    -------
    float
        Variance of the Laplacian response over all pixels.
    """
    img_f = image.astype(np.float32)
    padded = np.pad(img_f, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(lap.var())


def compute_image_stats(
    paths: Sequence[Path],
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Compute per-image scalar diagnostics for ``paths``.

    Parameters
    ----------
    paths : sequence of pathlib.Path
        Image paths (typically ``.jpg`` or ``.png``).
    sample_size : int, optional
        If given and smaller than ``len(paths)``, uniformly subsample
        this many paths (deterministic under ``seed``).
    seed : int, default 42
        Seed used when subsampling.

    Returns
    -------
    dict
        With entries ``resolutions_w``, ``resolutions_h``,
        ``file_sizes_kb``, ``channel_means`` (shape ``(N, 3)``), and
        ``sharpness``.
    """
    paths = [Path(p) for p in paths]
    if sample_size is not None and sample_size < len(paths):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=sample_size, replace=False)
        idx.sort()
        paths = [paths[i] for i in idx]
    n = len(paths)
    resolutions_w = np.zeros(n, dtype=np.int64)
    resolutions_h = np.zeros(n, dtype=np.int64)
    file_sizes_kb = np.zeros(n, dtype=np.float64)
    channel_means = np.zeros((n, 3), dtype=np.float64)
    sharpness = np.zeros(n, dtype=np.float64)
    for i, path in enumerate(paths):
        with Image.open(path) as pil_img:
            arr = np.asarray(pil_img.convert("RGB"))
        resolutions_w[i] = arr.shape[1]
        resolutions_h[i] = arr.shape[0]
        file_sizes_kb[i] = path.stat().st_size / 1024.0
        channel_means[i] = arr.reshape(-1, 3).mean(axis=0)
        sharpness[i] = laplacian_variance(arr.mean(axis=2))
    return {
        "resolutions_w": resolutions_w,
        "resolutions_h": resolutions_h,
        "file_sizes_kb": file_sizes_kb,
        "channel_means": channel_means,
        "sharpness": sharpness,
    }
