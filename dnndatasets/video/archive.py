"""Selection of video clips from an archive of class directories.

HMDB51 and UCF101 are each published as one zip archive holding AVI
clips in a directory per class. The archives are read by byte range, so
only the clips of the selected classes are transferred. The
only difference between the two is a leading directory; the selection
is shared and the dataset supplies the prefix.
"""

import random
from typing import Dict, Iterable, List, Optional, Sequence

from ..base import per_category_quota

CLIP_SUFFIX = ".avi"


def class_of(name: str, prefix: Optional[str]) -> Optional[str]:
    """Return the class a clip belongs to, or None if it is not a clip.

    The class is the directory holding the clip. Entries that are
    directories, are not clips, or do not sit one level below the
    prefix belong to no class.
    """
    if not name.endswith(CLIP_SUFFIX):
        return None

    parts = name.split("/")
    if prefix is not None:
        if len(parts) != 3 or parts[0] != prefix:
            return None
        return parts[1]

    if len(parts) != 2:
        return None
    return parts[0]


def clips_by_class(
    names: Sequence[str], prefix: Optional[str]
) -> Dict[str, List[str]]:
    """Group an archive's clips by the class directory holding them."""
    grouped: Dict[str, List[str]] = {}
    for name in names:
        label = class_of(name, prefix)
        if label is not None:
            grouped.setdefault(label, []).append(name)
    return {label: sorted(clips) for label, clips in sorted(grouped.items())}


def select_classes(
    available: Sequence[str],
    classes: Optional[Sequence[str]] = None,
    num_classes: Optional[int] = None,
    random_seed: Optional[int] = None,
) -> List[str]:
    """Choose which classes to take, by name or by count.

    Raises
    ------
    ValueError
        If a named class is not in the archive, or more classes are
        asked for than it holds.
    """
    if classes is not None:
        unknown = sorted(set(classes) - set(available))
        if unknown:
            raise ValueError(
                f"{unknown} are not classes of this archive; it holds "
                f"{len(available)}"
            )
        return sorted(classes)

    if num_classes is None:
        return list(available)

    if num_classes > len(available):
        raise ValueError(
            f"{num_classes} classes were requested, and the archive holds "
            f"{len(available)}. Request at most {len(available)} "
            f"classes."
        )

    chosen = list(available)
    random.Random(random_seed).shuffle(chosen)
    return sorted(chosen[:num_classes])


def select_clips(
    names: Sequence[str],
    prefix: Optional[str],
    classes: Optional[Sequence[str]] = None,
    num_classes: Optional[int] = None,
    clips_per_class: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    random_seed: Optional[int] = None,
    exclude: Iterable[str] = (),
) -> List[str]:
    """Return the archive entries to retrieve, in archive order.

    Parameters
    ----------
    names : sequence of str
        Every entry name in the archive.
    prefix : str or None
        The archive's leading directory, where it has one.
    classes : sequence of str, optional
        Classes to take, by name.
    num_classes : int, optional
        How many classes to take, where they are not named.
    clips_per_class : int, optional
        Cap on the clips taken from each class.
    sample_fraction : float, optional
        Share of each class's clips to take, as a fraction. The
        archive's central directory lists every clip, so the size of a
        class is known before anything is retrieved.
    random_seed : int, optional
        Seed for choosing classes and clips, so a selection repeats.
    exclude : iterable of str, optional
        Entry names to leave out, as an events row records them in
        ``source_ref``. They are dropped before the clips of a class
        are counted, so a class short of its quota by an excluded clip
        fills it from the ones that remain.
    """
    excluded = set(exclude)
    grouped = clips_by_class(
        [name for name in names if name not in excluded], prefix
    )
    chosen = select_classes(list(grouped), classes, num_classes, random_seed)

    selected: List[str] = []
    for label in chosen:
        clips = grouped[label]
        keep = per_category_quota(len(clips), clips_per_class, sample_fraction)
        if keep < len(clips):
            picked = list(clips)
            random.Random(random_seed).shuffle(picked)
            clips = sorted(picked[:keep])
        selected.extend(clips)
    return selected
