"""Which items of a class a download takes.

A materialised split answers for a whole column at once, so each
class's membership is known before anything is written and the items
can be drawn under a seed. A stream does not know a class's membership
until it has read the split, so a streamed download takes the items in
the order the source yields them; :mod:`dnndatasets.provenance` records
which of the two produced a set.

How many items to take is ``per_category_quota`` in
:mod:`dnndatasets.base` and ``split_file_limits`` in
:mod:`dnndatasets.quotas`. This module decides only which ones.
"""

import random
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

Quota = Optional[Union[int, Mapping[Any, int]]]


def source_positions(
    labels: Iterable[Any],
    selected: Sequence[Any],
) -> Dict[Any, List[int]]:
    """Where each selected class's items sit in the source's order.

    Parameters
    ----------
    labels : iterable
        The split's label column, in the order the source holds it.
    selected : sequence
        The classes the request asked for.

    Returns
    -------
    dict
        Each selected class the source yielded, mapped to the positions
        of its items. A class the source never yields has no entry.
    """
    wanted = set(selected)
    positions: Dict[Any, List[int]] = {}
    for position, label in enumerate(labels):
        if label in wanted:
            positions.setdefault(label, []).append(position)
    return positions


def _quota_for(quota: Quota, label: Any, held: int) -> int:
    """How many items this class contributes.

    No quota takes every item the class holds.

    Raises
    ------
    ValueError
        If the quota asks for more items than the class holds.
    """
    if quota is None:
        return held
    wanted = quota.get(label, 0) if isinstance(quota, Mapping) else quota
    if wanted > held:
        raise ValueError(
            f"class {label!r} holds {held} items to draw from; "
            f"{wanted} were asked for"
        )
    return wanted


def seeded_positions(
    positions: Mapping[Any, Sequence[int]],
    quota: Quota,
    seed: Any,
) -> Dict[Any, List[int]]:
    """Which of each class's positions to take, under one seed.

    Each class draws from a generator of its own, derived from the seed
    and the class, so which items a class contributes does not change
    when a different set of classes is asked for: two sets sharing a
    class can then be compared on it. A draw is sorted before it is
    returned, so what a download writes follows the source's order
    however the draw came out.

    Parameters
    ----------
    positions : mapping
        Each class mapped to the positions of its items, from
        :func:`source_positions`.
    quota : int or mapping or None
        How many items to take from each class, as one number or per
        class. None takes every item.
    seed : object
        The request's ``random_seed``.

    Returns
    -------
    dict
        Each class mapped to the positions to read, in the source's
        order.

    Raises
    ------
    ValueError
        If a class holds fewer items than its quota asks for.
    """
    drawn: Dict[Any, List[int]] = {}
    for label, places in positions.items():
        wanted = _quota_for(quota, label, len(places))
        if wanted == len(places):
            drawn[label] = list(places)
            continue
        generator = random.Random(f"{seed}-{label}")
        drawn[label] = sorted(generator.sample(list(places), wanted))
    return drawn


def positions_to_read(
    labels: Iterable[Any],
    selected: Sequence[Any],
    quota: Quota,
    seed: Any,
    exclude: Iterable[int] = (),
) -> set:
    """The positions a download should keep, as one set.

    The read loop tests each row's position against this, in place of
    counting entries as it passes them.

    ``exclude`` names positions another stimulus set already holds.
    They are dropped before the draw, so a request for ten items
    still yields ten where enough remain, and raises where fewer
    remain.
    """
    positions = source_positions(labels, selected)
    left_out = set(exclude)
    if left_out:
        kept = {
            label: [place for place in places if place not in left_out]
            for label, places in positions.items()
        }
        _reject_emptied(positions, kept)
        positions = kept
    drawn = seeded_positions(positions, quota, seed)
    return {place for places in drawn.values() for place in places}


def _reject_emptied(
    positions: Mapping[Any, Sequence[int]],
    kept: Mapping[Any, Sequence[int]],
) -> None:
    """Refuse an exclusion that left a class with nothing.

    A class the source never yielded is absent from both and passes.
    A class the exclusion emptied raises.

    Raises
    ------
    ValueError
        If any class the source held has nothing left.
    """
    emptied = sorted(
        str(label)
        for label, places in kept.items()
        if not places and positions[label]
    )
    if not emptied:
        return
    raise ValueError(
        f"the exclusion left {len(emptied)} of {len(kept)} classes "
        f"with no items to draw from, the first being "
        f"{emptied[0]!r}. The source holds nothing for them that the "
        f"excluded set does not already hold. Select other classes, "
        f"or exclude fewer items."
    )
