"""Tests when an ImageNet-1K split has collected enough of each category.

``download()`` decides this three times inside one loop, at three
different periodicities: every sample while streaming, every 500
samples, and every 50. Each decides whether to stop reading the stream,
so a disagreement between them is the difference between a complete
subset and a short one.

The predicate is the same in all three. What differs is where the
target comes from, which is left to the caller.
"""

from dnndatasets.vision.imagenet1k import _complete_categories


def test_every_category_with_enough_images_is_complete():
    """Every category that reached the target is complete, which is
    what all three callers ask of the selection."""
    selected = [0, 1, 2]
    counts = {category: 10 for category in selected}

    assert _complete_categories(selected, counts, 10) == selected


def test_a_category_short_of_the_target_is_not_complete():
    """A category below the target is left out of the complete list,
    and so is a selected category the stream has not reached yet,
    which has no key. The loop writes before it checks, so counts can
    overshoot, and a category over the target is still complete."""
    counts = {0: 11, 1: 9, 2: 10}

    assert _complete_categories([0, 1, 2, 3], counts, 10) == [0, 2]


def test_the_order_of_the_selection_is_kept():
    """Callers report "3/5 complete" and list which are behind."""
    counts = {5: 1, 3: 1, 1: 1}

    assert _complete_categories([5, 3, 1], counts, 1) == [5, 3, 1]
