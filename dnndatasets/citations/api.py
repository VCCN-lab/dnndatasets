"""Flat public surface for dnndatasets.citations."""

from dnndatasets.citations.auto_save import (
    save_citation_boilerplate_on_download,
)
from dnndatasets.citations.dataset_boilerplate import (
    generate_boilerplate_from_download,
    generate_dataset_boilerplate,
)

__all__ = [
    "generate_boilerplate_from_download",
    "generate_dataset_boilerplate",
    "save_citation_boilerplate_on_download",
]
