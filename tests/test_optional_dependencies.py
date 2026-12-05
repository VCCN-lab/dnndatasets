"""Tests how the package reaches for a dependency it may not have.

torch and TensorFlow are optional. Whether one is installed is
answered by ``importlib.util.find_spec``, and a loader that needs a
missing one raises ImportError naming what to install.
"""

import pytest


def test_the_pytorch_dataset_names_the_extra_when_torch_is_absent(
    monkeypatch,
):
    """Without torch, the PyTorch dataset raises naming the ``torch``
    extra."""
    from dnndatasets import data_loaders

    monkeypatch.setattr(
        data_loaders.importlib.util, "find_spec", lambda name: None
    )
    loader = data_loaders.DNNDatasetLoader.__new__(
        data_loaders.DNNDatasetLoader
    )

    with pytest.raises(ImportError, match="--extra torch"):
        data_loaders.DNNDatasetLoader.get_pytorch_dataset(loader)


def test_the_dataloader_helper_names_the_extra_when_torch_is_absent(
    monkeypatch,
):
    """The gate comes before the set is opened, so a caller without
    torch is told about torch first."""
    from dnndatasets import data_loaders

    monkeypatch.setattr(
        data_loaders.importlib.util, "find_spec", lambda name: None
    )

    with pytest.raises(ImportError, match="--extra torch"):
        data_loaders.create_pytorch_dataloader("/nonexistent")


def test_the_tensorflow_loader_names_the_extra_when_it_is_absent(
    monkeypatch,
):
    """Without TensorFlow, the TensorFlow dataset raises naming it and
    saying it is required."""
    from dnndatasets import data_loaders

    monkeypatch.setattr(
        data_loaders.importlib.util, "find_spec", lambda name: None
    )
    loader = data_loaders.DNNDatasetLoader.__new__(
        data_loaders.DNNDatasetLoader
    )

    with pytest.raises(ImportError, match="TensorFlow is required") as error:
        data_loaders.DNNDatasetLoader.get_tensorflow_dataset(loader)

    assert "tensorflow" in str(error.value)
