"""Tests for the dataset directory names of dnndatasets.naming."""


def test_dataset_dir_naming():
    """A dataset with no subset is named ``ds-{dataset_name}``; a name
    with an identity count or with categories carries that
    information."""
    from dnndatasets.naming import create_dataset_name

    with_identities = create_dataset_name("imagenet", num_identities=1000)
    with_categories = create_dataset_name(
        "food101", categories=["pizza", "sushi"]
    )

    assert create_dataset_name("imagenet") == "ds-imagenet"
    assert "subset" in with_identities or "1000" in with_identities
    assert "cat" in with_categories or "pizza" in with_categories
