# dnndatasets

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

dnndatasets downloads the images, sounds or videos you select from a
published dataset and writes them as a stimulus set, ready to train a
network on or to present in an experiment. It is made for researchers
working between deep learning and neuroscience who need stimulus sets
they can rebuild, compare and cite.

Every set you build comes with one events file per split listing each
stimulus, a record of how the set was built, a checksum for every file,
and a methods paragraph with a BibTeX entry for your paper.

The documentation lives at
[VCCN-lab.github.io/dnndatasets](https://VCCN-lab.github.io/dnndatasets).

## Installation

dnndatasets needs Python 3.11 or later. Clone the repository and run
`uv sync`, which creates `.venv` and installs the versions `uv.lock`
resolves:

```bash
git clone https://github.com/VCCN-lab/dnndatasets.git
cd dnndatasets
uv sync
uv run dnndatasets --help
```

Add optional dependency groups with `--extra`, for example
`uv sync --extra torch` for the PyTorch loaders. You then run your own
scripts with `uv run python my_script.py`.

You can also build a Docker or Apptainer image from the `Dockerfile`
and `Singularity.def` recipes in the repository. The
[installation guide](https://VCCN-lab.github.io/dnndatasets/installation.html)
walks through both, and lists the licenses of the third-party software
an image contains.

## Quick example

This example downloads five training images each of pizza, sushi and
ice cream from Food-101 and reads the set's events file back:

```python
from dnndatasets.api import (
    DownloadConfig,
    Food101Downloader,
    Food101SubsetConfig,
    load_events,
)

config = DownloadConfig(
    data_dir="./datasets",
    subset_config=Food101SubsetConfig(
        categories=["pizza", "sushi", "ice_cream"],
        files_per_category=5,
        split="train",
        random_seed=42,
    ),
)
result = Food101Downloader(config=config).download()

# One row per image, with its class and its file in the set
events = load_events(result["dataset_dir"], split="train")
print(events[["class_name", "stim_file"]])
```

The set is written to `./datasets/ds-food101_split-train_cat-3_fpc-5`.
Its name records the split, the number of categories and the files per
category, and every dataset uses the same layout:

```
ds-food101_split-train_cat-3_fpc-5/
├── sourcedata/
│   └── citation/                 # Methods-section text and BibTeX
├── stimuli/
│   └── train/
│       ├── 058_ice_cream/
│       ├── 076_pizza/
│       └── 095_sushi/
├── checksums.tsv                 # Size and SHA-256 of every file
├── dataset_description.json      # Metadata and construction record
├── events_train.json             # Column descriptions
├── events_train.tsv              # One row per stimulus
└── README                        # Dataset information
```

The same set from the command line:

```bash
uv run dnndatasets list
uv run dnndatasets info food101
uv run dnndatasets download food101 --categories pizza,sushi,ice_cream \
    --n-per-category 5 --splits train --random-seed 42 -o ./datasets
```

## Datasets

dnndatasets builds sets from 13 datasets. Sizes are those of the full
published source, in GB. For DigiFace, the classes are identities; for
Natural-Sounds-165, they are its 11 supercategories.

| Dataset | Name | Modality | Classes | Size (GB) | Access |
|---------|------|----------|---------|-----------|--------|
| ImageNet-1K | `imagenet1k` | image | 1,000 | 150 | Hugging Face token |
| Food-101 | `food101` | image | 101 | 5.0 | open |
| ecoset | `ecoset` | image | 565 | 154.2 | archive password |
| THINGS | `things` | image | 1,854 | 1.18 (CC0 edition), 5.02 (full) | open (CC0 edition), archive password (full) |
| DigiFace-1M (72 images per identity) | `digiface1m72` | image | 10,000 | 14.7 | open |
| DigiFace-1M (5 images per identity) | `digiface1m5` | image | 99,999 | 10.2 | open |
| ESC-50 | `esc50` | audio | 50 | 0.6 | open |
| FSD50K | `fsd50k` | audio | 200 | 24.0 | open |
| Natural-Sounds-165 | `natural-sounds-165` | audio | 11 | 0.05 | open |
| AudioSet | `audioset` | audio | 527 | 2.5 | open, labels only |
| VGGSound | `vggsound` | audio | 310 | 0.008 | open, labels only |
| HMDB51 | `hmdb51` | video | 51 | 2.1 | open |
| UCF101 | `ucf101` | video | 101 | 6.96 | open |

AudioSet and VGGSound publish segment references and labels for
YouTube videos, not the audio itself, so their sets hold labels only.
Each dataset keeps its own license. The
[dataset overview](https://VCCN-lab.github.io/dnndatasets/datasets/overview.html)
lists them with tasks, splits and download options, in a table you can
filter.

## Documentation

- [Installation](https://VCCN-lab.github.io/dnndatasets/installation.html)
- [Usage guide](https://VCCN-lab.github.io/dnndatasets/usage.html):
  choosing a dataset, selecting items, downloading, loading a set and
  citing it
- [Dataset overview](https://VCCN-lab.github.io/dnndatasets/datasets/overview.html)
- [Example gallery](https://VCCN-lab.github.io/dnndatasets/auto_examples/index.html),
  built from the scripts in [`examples/`](examples/)
- [API reference](https://VCCN-lab.github.io/dnndatasets/api_ref.html)

## Contributing

Contributions are welcome, whether a new dataset, a bug fix or a
clearer page in the docs. Install the development tools with:

```bash
uv sync --extra dev --extra docs
```

and run the tests that need no download, the linter and the formatter
check:

```bash
uv run pytest tests/ -m "not integration"
uv run flake8
uv run black --check dnndatasets/ tests/
```

[CONTRIBUTING.md](CONTRIBUTING.md) describes the workflow and how to
add a dataset.

## Getting help

If something does not work as expected, or you would like a dataset
added, please
[open an issue](https://github.com/VCCN-lab/dnndatasets/issues).

## Citation

If you use dnndatasets in your work, please cite it with the metadata
in [CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button
formats it for you. Each set you build also carries the citation of
its source dataset under `sourcedata/citation/`.

## License

dnndatasets is released under the BSD 3-Clause License; see
[LICENSE](LICENSE). The datasets it downloads are not covered by this
license: each keeps its own terms, listed in the dataset overview.
