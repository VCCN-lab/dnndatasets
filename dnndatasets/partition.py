"""Cutting a source's items into splits by ratio and seed.

A source that publishes splits of its own is read split by split, and
``split_ratios`` then sets a ceiling on each (see
:mod:`dnndatasets.quotas`). A source that publishes none yields one
pool, and this cuts it: :func:`partition_items` assigns every item to
one requested split, in the proportions the ratios name.

Every item is assigned, including the remainder of an uneven cut.

Each stratum is cut on its own. The seed is combined with the
stratum's name, so a class's assignment does not depend on how many
classes came before it or in what order they were read.
"""

import random
from typing import Any, Dict, List, Optional, Sequence

#: Separates the seed from the stratum when the two are combined.
_SEED_SEPARATOR = ":"


def reject_missing_ratios(
    splits: Sequence[str], split_ratios: Optional[Dict[str, float]]
) -> None:
    """Refuse several splits with nothing saying how to divide them.

    Raises
    ------
    ValueError
        Naming ``split_ratios``, which the division is read from.
    """
    if len(splits) > 1 and not split_ratios:
        raise ValueError(
            f"cutting a pool into {list(splits)} needs split_ratios. "
            f"Pass split_ratios naming each split's share."
        )


def _shares(
    splits: Sequence[str], split_ratios: Dict[str, float]
) -> Dict[str, float]:
    """Each split's share of the pool.

    A split the ratios do not name takes an equal part of what the
    named ones leave, which is the rule :mod:`dnndatasets.quotas`
    applies to the per-category budget.

    Raises
    ------
    ValueError
        If the named shares sum past the whole pool, which states two
        different pools.
    """
    named = {
        split: float(split_ratios[split])
        for split in splits
        if split in split_ratios
    }
    asked = sum(named.values())
    if asked > 1.0:
        raise ValueError(
            f"split_ratios ask for more than the whole pool: {named} "
            f"sums to {asked}"
        )

    unnamed = [split for split in splits if split not in split_ratios]
    if unnamed:
        leftover = (1.0 - asked) / len(unnamed)
        named.update({split: leftover for split in unnamed})
    return {split: named[split] for split in splits}


def _boundaries(count: int, shares: Dict[str, float]) -> Dict[str, int]:
    """How many items each split takes of ``count``.

    Taken from cumulative boundaries, so the counts sum to ``count``
    and no item is left unassigned. The last split takes whatever the
    boundaries leave.
    """
    names = list(shares)
    sizes: Dict[str, int] = {}
    cumulative = 0.0
    taken = 0
    for name in names[:-1]:
        cumulative += shares[name]
        boundary = int(count * cumulative)
        sizes[name] = boundary - taken
        taken = boundary
    sizes[names[-1]] = count - taken
    return sizes


def _reject_empty(sizes: Dict[str, int], count: int) -> None:
    """Refuse a cut that leaves a split with nothing.

    Raises
    ------
    ValueError
        If a split's share of ``count`` items is below one item.
    """
    empty = sorted(split for split, size in sizes.items() if size < 1)
    if empty and count:
        raise ValueError(
            f"the splits {empty} take no items of this stratum: their "
            f"share of {count} items is below one whole item. Raise "
            f"their split_ratios or draw more items."
        )


def _order(
    items: Sequence[Any], seed: Optional[int], stratum: str
) -> List[Any]:
    """The items in the order the cut reads them.

    Shuffled, so a pool that arrived ordered by class, identity or
    capture time is not cut along that order. The stratum joins the
    seed, so each is cut independently of the rest.
    """
    ordered = list(items)
    if seed is None:
        random.shuffle(ordered)
        return ordered
    generator = random.Random(f"{seed}{_SEED_SEPARATOR}{stratum}")
    generator.shuffle(ordered)
    return ordered


def partition_items(
    items: Sequence[Any],
    splits: Sequence[str],
    split_ratios: Optional[Dict[str, float]] = None,
    seed: Optional[int] = None,
    stratum: str = "",
) -> Dict[str, List[Any]]:
    """Cut ``items`` into the requested splits.

    Parameters
    ----------
    items : sequence
        One stratum's items, as the source yielded them.
    splits : sequence of str
        The splits to cut into, in the order they were requested.
    split_ratios : dict of str to float, optional
        Each split's share of the pool. Splits the ratios do not name
        divide what the named ones leave. Needed for more than one
        split.
    seed : int, optional
        Makes the cut reproducible. Without one the cut is still a
        cut, but another run will not repeat it.
    stratum : str
        Which class, identity or category these items belong to. It
        joins the seed, so each stratum is cut independently of how
        many others there are and of the order they were read in.

    Returns
    -------
    dict of str to list
        The items of each split, in the order the splits were
        requested. Every item appears in exactly one split.

    Raises
    ------
    ValueError
        If more than one split is asked for without ratios, if the
        named ratios sum past the whole pool, or if a split receives
        no items.
    """
    requested = list(splits)
    if not requested:
        return {}
    reject_missing_ratios(requested, split_ratios)
    if len(requested) == 1:
        return {requested[0]: list(items)}

    shares = _shares(requested, split_ratios or {})
    ordered = _order(items, seed, stratum)
    sizes = _boundaries(len(ordered), shares)
    _reject_empty(sizes, len(ordered))

    assigned: Dict[str, List[Any]] = {}
    start = 0
    for name in requested:
        assigned[name] = ordered[start : start + sizes[name]]
        start += sizes[name]
    return assigned
