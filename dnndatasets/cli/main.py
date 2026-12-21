#!/usr/bin/env python3
"""
Command-line interface for dnndatasets.

Provides commands for downloading datasets, listing them and
retrieving information about them.
"""

import argparse
import os
import sys
from pathlib import Path

from .termination import leave

# Set to any value to print the full traceback of a failure.
TRACEBACK_VARIABLE = "DNNDATASETS_TRACEBACK"

# The split ImageNet-1K and Food-101 download when --splits is not
# given. Every other dataset receives no split, and its own default
# applies.
_DEFAULT_SPLIT = "train"

# The seed a dataset that reads one receives when --random-seed is not
# given.
_DEFAULT_SEED = 42

_MAIN_EPILOG = """
Examples:
  # List available datasets
  dnndatasets list

  # Get information about a dataset
  dnndatasets info imagenet1k

  # Download a dataset
  dnndatasets download digiface1m72 --n-ids 1000

  # Download ImageNet with specific categories
  dnndatasets download imagenet1k --categories n01440764,n01443537

For more information, visit: see the project repository.
        """

_DOWNLOAD_EPILOG = """
Examples:
  # Download Digiface with 1000 identities
  dnndatasets download digiface1m72 --n-ids 1000

  # Download ImageNet with specific categories
  dnndatasets download imagenet1k --categories n01440764,n01443537

  # Download Food-101 with specific categories
  dnndatasets download food101 --categories pizza,sushi,tacos

  # Download to custom directory
  dnndatasets download imagenet1k -o /data/datasets --categories n01440764
        """

_BOILERPLATE_EPILOG = """
Examples:
  # Print text boilerplate
  dnndatasets boilerplate ./dnndatasets/ds-imagenet1k

  # Generate LaTeX version
  dnndatasets boilerplate ./dnndatasets/ds-imagenet1k -f latex

  # Save to file
  dnndatasets boilerplate ./dnndatasets/ds-imagenet1k -o methods.txt

  # Generate both formats
  dnndatasets boilerplate ./dnndatasets/ds-imagenet1k -f both -o dataset
        """


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for dnndatasets CLI."""
    parser = argparse.ArgumentParser(
        prog="dnndatasets",
        description=(
            "DNNDatasets - Download and manage deep learning datasets.\n\n"
            "Downloads datasets into a BIDS-inspired layout and writes "
            "citation files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_MAIN_EPILOG,
    )

    from ..provenance import package_version

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {package_version()}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        title="commands",
        description="Available commands",
        help="Command to execute",
    )

    _add_list_command(subparsers)
    _add_info_command(subparsers)
    _add_download_command(subparsers)
    _add_boilerplate_command(subparsers)
    _add_inspect_command(subparsers)
    _add_ls_command(subparsers)
    return parser


def _add_list_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the ``list`` command to the parser."""
    parser_list = subparsers.add_parser(
        "list",
        help="List all available datasets",
        description="List all available datasets with their information.",
    )
    parser_list.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed information for each dataset",
    )
    parser_list.add_argument(
        "--format",
        choices=["table", "simple", "json"],
        default="simple",
        help="Output format (default: simple)",
    )


def _add_info_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the ``info`` command to the parser."""
    parser_info = subparsers.add_parser(
        "info",
        help="Show detailed information about a dataset",
        description="Show detailed information about a specific dataset.",
    )
    parser_info.add_argument(
        "dataset_name",
        help="Name of the dataset (e.g., imagenet1k, food101)",
    )


def _add_download_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the ``download`` command to the parser."""
    parser_download = subparsers.add_parser(
        "download",
        help="Download a dataset",
        description="Download a dataset with various configuration options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_DOWNLOAD_EPILOG,
    )
    parser_download.add_argument(
        "dataset_name",
        help="Name of the dataset to download",
    )
    parser_download.add_argument(
        "-o",
        "--output-dir",
        default="./dnndatasets",
        help="Directory to save the dataset (default: ./dnndatasets)",
    )
    _add_subset_flags(parser_download)
    _add_run_flags(parser_download)
    _add_dataset_specific_flags(parser_download)
    _add_category_and_access_flags(parser_download)


def _add_subset_flags(
    parser_download: argparse.ArgumentParser,
) -> None:
    """Add the flags that select what part of a dataset is downloaded."""
    parser_download.add_argument(
        "--n-ids",
        type=int,
        help="Number of identities to download (for face datasets)",
    )
    parser_download.add_argument(
        "-c",
        "--categories",
        help="Comma-separated list of categories to download",
    )
    parser_download.add_argument(
        "-s",
        "--splits",
        default=None,
        help=(
            "Comma-separated list of splits. Defaults to 'train' for "
            "ImageNet-1K and Food-101; any other dataset takes its own "
            "default, such as every official split for FSD50K and "
            "ecoset, or the whole set for THINGS."
        ),
    )
    parser_download.add_argument(
        "--n-per-category",
        type=int,
        help="Number of items (images, clips or videos) per category",
    )
    parser_download.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help=(
            "Random seed for reproducibility (default: 42 for a "
            "dataset that reads a seed)"
        ),
    )


def _add_run_flags(
    parser_download: argparse.ArgumentParser,
) -> None:
    """Add the flags that control how a download runs."""
    parser_download.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if dataset exists",
    )
    parser_download.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars",
    )
    parser_download.add_argument(
        "--cache-dir",
        help="Directory for caching downloaded archives",
    )


def _add_dataset_specific_flags(
    parser_download: argparse.ArgumentParser,
) -> None:
    """Add the download flags that apply to one dataset each.

    ``--subsets`` and ``--files-per-identity`` are DigiFace's,
    ``--folds`` is ESC-50's, and ``--supercategories`` and
    ``--files-per-supercategory`` are Natural-Sounds-165's. A flag
    given for a dataset that does not read it is refused when the
    command runs.
    """
    parser_download.add_argument(
        "--subsets",
        help="Subset numbers for digiface datasets (e.g., 1,2,3)",
    )
    parser_download.add_argument(
        "--files-per-identity",
        type=int,
        help=(
            "Number of images per identity (digiface1m5: at most 5; "
            "digiface1m72: at most 72)"
        ),
    )
    parser_download.add_argument(
        "--folds",
        help=(
            "Comma-separated ESC-50 folds to download "
            "(any subset of 1,2,3,4,5; default all)"
        ),
    )
    parser_download.add_argument(
        "--supercategories",
        help=(
            "Comma-separated supercategories for natural-sounds-165 "
            "(e.g. 'EngSpeech,Music'; default all)"
        ),
    )
    parser_download.add_argument(
        "--files-per-supercategory",
        type=int,
        help="Cap files per supercategory (natural-sounds-165)",
    )


def _add_category_and_access_flags(
    parser_download: argparse.ArgumentParser,
) -> None:
    """Add the download flags that count categories, fetch embeddings
    or carry a credential.

    ``--n-categories`` is read by FSD50K, VGGSound, ImageNet-1K,
    ecoset, THINGS, HMDB51 and UCF101, ``--include-features`` by
    AudioSet, ``--auth-token`` by ImageNet-1K and ``--password-file``
    by ecoset. A flag given for a dataset that does not read it is
    refused when the command runs.
    """
    parser_download.add_argument(
        "--n-categories",
        type=int,
        help=(
            "Cap how many categories to keep (fsd50k, vggsound, "
            "imagenet1k, ecoset, things, hmdb51, ucf101). For the "
            "multi-label FSD50K a clip is kept when any of its labels "
            "is in the kept set, and keeps its full label set."
        ),
    )
    parser_download.add_argument(
        "--include-features",
        action="store_true",
        help=(
            "Fetch the 128-dimensional VGGish embeddings Google "
            "publish alongside the AudioSet index. The archive is "
            "2.4 GB, and reading it needs the tensorflow extra."
        ),
    )
    parser_download.add_argument(
        "--auth-token",
        help=(
            "Hugging Face token for imagenet1k, whose terms are "
            "accepted on the Hub; HF_TOKEN is read when not given"
        ),
    )
    parser_download.add_argument(
        "--password-file",
        help=(
            "File holding the ecoset archive password, issued once its "
            "licence is accepted; a final line break is not part of it"
        ),
    )


def _add_boilerplate_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the ``boilerplate`` command to the parser."""
    parser_boilerplate = subparsers.add_parser(
        "boilerplate",
        help="Generate citation boilerplate from a downloaded dataset",
        description=(
            "Generate citation boilerplate text from a downloaded dataset."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_BOILERPLATE_EPILOG,
    )
    parser_boilerplate.add_argument(
        "dataset_dir",
        help="Path to the downloaded dataset directory",
    )
    parser_boilerplate.add_argument(
        "-f",
        "--format",
        choices=["text", "latex", "both", "json"],
        default="text",
        help="Output format (default: text)",
    )
    parser_boilerplate.add_argument(
        "-o",
        "--output",
        help="Save boilerplate to file",
    )


def _add_inspect_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the ``inspect`` command to the parser."""
    parser_inspect = subparsers.add_parser(
        "inspect",
        help="Inspect a downloaded dataset",
        description=(
            "Inspect a downloaded dataset to see its structure and contents."
        ),
    )
    parser_inspect.add_argument(
        "dataset_dir",
        help="Path to the downloaded dataset directory",
    )
    parser_inspect.add_argument(
        "-s",
        "--split",
        default="train",
        help="Dataset split to inspect (default: train)",
    )


def _add_ls_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the ``ls`` command to the parser."""
    parser_ls = subparsers.add_parser(
        "ls",
        help="List downloaded datasets in a directory",
        description="List all downloaded datasets in a directory.",
    )
    parser_ls.add_argument(
        "base_dir",
        nargs="?",
        default="./dnndatasets",
        help="Base directory containing datasets (default: ./dnndatasets)",
    )


def cmd_list(args: argparse.Namespace) -> int:
    """Execute the list command."""
    from dnndatasets.api import get_all_dataset_info

    datasets = get_all_dataset_info()

    if not datasets:
        print("No datasets registered.")
        return 0

    if args.format == "json":
        _print_list_json(datasets)
        return 0

    if args.format == "table":
        _print_list_table(datasets)
        return 0

    # Simple format (default)
    print(f"\nAvailable Datasets ({len(datasets)}):")
    print("=" * 70)

    for name, info in sorted(datasets.items()):
        _print_list_entry(name, info, args.verbose)

    print()
    return 0


def _print_list_json(datasets: dict) -> None:
    """Print the registered datasets as one JSON object.

    Parameters
    ----------
    datasets : dict
        Dataset information keyed by registry name.
    """
    import json

    output = {}
    for name, info in datasets.items():
        output[name] = {
            "name": info.name,
            "description": info.description,
            "size_gb": info.size_gb,
            "num_samples": info.num_samples,
            "num_classes": info.num_classes,
            "modality": info.modality,
            "tasks": info.tasks,
            "homepage": info.homepage,
            "license": info.license,
        }
    print(json.dumps(output, indent=2))


def _print_list_table(datasets: dict) -> None:
    """Print the registered datasets as a table of their sizes.

    Parameters
    ----------
    datasets : dict
        Dataset information keyed by registry name.
    """
    header = (
        f"\n{'Dataset':<20} {'Samples':>12} "
        f"{'Classes':>10} {'Size (GB)':>12}"
    )
    print(header)
    print("=" * 70)
    for name, info in sorted(datasets.items()):
        samples = f"{info.num_samples:,}" if info.num_samples else "-"
        classes = str(info.num_classes) if info.num_classes else "-"
        size = f"{info.size_gb:.1f}" if info.size_gb else "-"
        print(f"{name:<20} {samples:>12} {classes:>10} {size:>12}")
    print()


def _print_list_entry(name: str, info, verbose: bool) -> None:
    """Print one dataset of the simple ``list`` output.

    Parameters
    ----------
    name : str
        Registry name of the dataset.
    info : DatasetInfo
        Catalogue entry of the dataset.
    verbose : bool
        Whether to add the homepage, licence and modality.
    """
    print(f"\n📊 {info.name}")
    print(f"   ID: {name}")

    # Always show description
    print(f"   Description: {info.description}")

    # Show details if verbose or if they exist
    if verbose or info.size_gb:
        if info.size_gb:
            print(f"   Size: ~{info.size_gb:.1f} GB")
    if verbose or info.num_samples:
        if info.num_samples:
            print(f"   Samples: {info.num_samples:,}")
    if verbose or info.num_classes:
        if info.num_classes:
            print(f"   Classes: {info.num_classes}")
    if verbose or info.tasks:
        if info.tasks:
            print(f"   Tasks: {', '.join(info.tasks)}")
    if verbose:
        if info.homepage:
            print(f"   Homepage: {info.homepage}")
        if info.license:
            print(f"   License: {info.license}")
        if info.modality:
            print(f"   Modality: {info.modality}")


def cmd_info(args: argparse.Namespace) -> int:
    """Execute the info command."""
    from dnndatasets.api import get_dataset_info, list_available_datasets

    if args.dataset_name not in list_available_datasets():
        print(f"Dataset '{args.dataset_name}' not found.", file=sys.stderr)
        print("\nAvailable datasets:")
        for name in list_available_datasets():
            print(f"  - {name}")
        return 1

    info = get_dataset_info(args.dataset_name)

    print(f"\n{info.name}")
    print("=" * 70)
    print(f"\nDescription: {info.description}")

    if info.homepage:
        print(f"Homepage: {info.homepage}")

    if info.license:
        print(f"License: {info.license}")

    if info.citation:
        print(f"Citation: {info.citation}")

    if info.version:
        print(f"Version: {info.version}")

    print("\nDataset Statistics:")
    if info.size_gb:
        print(f"  Size: ~{info.size_gb:.1f} GB")
    if info.num_samples:
        print(f"  Samples: {info.num_samples:,}")
    if info.num_classes:
        print(f"  Classes: {info.num_classes}")

    print(f"\nModality: {info.modality}")

    if info.tasks:
        print(f"Tasks: {', '.join(info.tasks)}")

    if info.tags:
        print(f"Tags: {', '.join(info.tags)}")

    if info.has_predefined_splits:
        print(f"\nPredefined Splits: {', '.join(info.available_splits)}")

    print()
    return 0


#: Download flags that set where and how a download runs. Every
#: dataset reads them.
_RUN_FLAGS = frozenset(
    {
        "command",
        "dataset_name",
        "output_dir",
        "force",
        "no_progress",
        "cache_dir",
    }
)

#: Flags that count something, so a value below 1 is refused.
_COUNT_FLAGS = (
    "n_ids",
    "n_per_category",
    "n_categories",
    "files_per_identity",
    "files_per_supercategory",
)

_AUDIO_SPLIT_FLAGS = frozenset(
    {"splits", "n_categories", "n_per_category", "random_seed"}
)
_CATEGORY_FLAGS = frozenset(
    {"categories", "n_per_category", "n_categories", "random_seed"}
)

#: The selection flags each dataset reads, by parser destination.
_FLAGS_READ = {
    "digiface1m72": frozenset(
        {"n_ids", "subsets", "files_per_identity", "splits", "random_seed"}
    ),
    # The command takes DigiFace-1M5 identities in order and reads no seed.
    "digiface1m5": frozenset(
        {"n_ids", "subsets", "files_per_identity", "splits"}
    ),
    "imagenet1k": _CATEGORY_FLAGS | {"splits", "auth_token"},
    "food101": frozenset(
        {"categories", "splits", "n_per_category", "random_seed"}
    ),
    "esc50": frozenset({"folds", "n_per_category", "random_seed"}),
    "fsd50k": _AUDIO_SPLIT_FLAGS,
    "vggsound": _AUDIO_SPLIT_FLAGS,
    "audioset": frozenset(
        {"splits", "n_per_category", "random_seed", "include_features"}
    ),
    "natural-sounds-165": frozenset(
        {"supercategories", "files_per_supercategory"}
    ),
    "ecoset": _CATEGORY_FLAGS | {"splits", "password_file"},
    "things": _CATEGORY_FLAGS,
    "hmdb51": _CATEGORY_FLAGS,
    "ucf101": _CATEGORY_FLAGS,
}

#: The flags a dataset registered without an entry in _FLAGS_READ
#: reads: the fields of the generic SubsetConfig.
_GENERIC_FLAGS = frozenset(
    {"n_ids", "categories", "splits", "n_per_category", "random_seed"}
)


def cmd_download(args: argparse.Namespace) -> int:
    """Execute the download command.

    Raises
    ------
    ValueError
        If a count flag is below 1, a list flag names nothing, a flag
        is given that the dataset does not read, or the dataset
        directory holds an incomplete set and --force is not given.
    """
    _reject_bad_counts(args)
    _reject_unread_flags(args)
    args = _with_default_seed(args)
    print(f"\nDownloading {args.dataset_name}...")

    split_list = _requested_splits(args)
    config = _download_config(args, split_list)
    downloader = _downloader_for(args, config, split_list)

    if downloader is None:
        print(f"Dataset '{args.dataset_name}' not found.", file=sys.stderr)
        return 1

    # Show what will be downloaded
    dataset_dir = downloader.get_dataset_dir()
    print(f"Dataset will be saved to: {dataset_dir}")

    if downloader.is_downloaded() and not args.force:
        if not downloader.is_complete():
            raise ValueError(
                f"{dataset_dir} holds an incomplete set, the start of a "
                f"download that did not finish; pass --force to download "
                f"it again."
            )
        print("\n⚠️  Dataset already exists!")
        print("Use --force to re-download")
        return 0

    result = downloader.download()
    _report_download(result)
    return 0


def _flag(dest: str) -> str:
    """Return the long option that sets the parser destination ``dest``."""
    return "--" + dest.replace("_", "-")


def _download_defaults() -> dict:
    """Return the value each download flag holds when it is not given."""
    return vars(create_parser().parse_args(["download", "dataset"]))


def _given_flags(args: argparse.Namespace) -> list[str]:
    """Return the selection flags given, as sorted parser destinations.

    A flag counts as given when its value differs from its default.
    """
    defaults = _download_defaults()
    return sorted(
        dest
        for dest, value in vars(args).items()
        if dest in defaults
        and dest not in _RUN_FLAGS
        and value != defaults[dest]
    )


def _reject_bad_counts(args: argparse.Namespace) -> None:
    """Refuse a count flag given a value below 1.

    Raises
    ------
    ValueError
        Naming the flag and its value.
    """
    for dest in _COUNT_FLAGS:
        value = getattr(args, dest, None)
        if value is not None and value < 1:
            raise ValueError(
                f"{_flag(dest)} is {value}; a count has to be at least 1."
            )


def _reject_unread_flags(args: argparse.Namespace) -> None:
    """Refuse a flag given for a dataset that does not read it.

    Raises
    ------
    ValueError
        Naming every such flag, the dataset, and the flags it reads.
    """
    read = _FLAGS_READ.get(args.dataset_name, _GENERIC_FLAGS)
    unread = [dest for dest in _given_flags(args) if dest not in read]
    if unread:
        raise ValueError(
            f"{', '.join(map(_flag, unread))} given for "
            f"{args.dataset_name}, which does not read "
            f"{'it' if len(unread) == 1 else 'them'}. "
            f"{args.dataset_name} reads "
            f"{', '.join(map(_flag, sorted(read)))}."
        )


def _with_default_seed(args: argparse.Namespace) -> argparse.Namespace:
    """Return ``args`` with the default seed for a dataset reading one.

    A dataset that reads ``--random-seed`` receives
    :data:`_DEFAULT_SEED` when the flag is not given; any other
    dataset receives no seed. ``args`` itself is left unchanged.
    """
    read = _FLAGS_READ.get(args.dataset_name, _GENERIC_FLAGS)
    if args.random_seed is not None or "random_seed" not in read:
        return args
    return argparse.Namespace(**{**vars(args), "random_seed": _DEFAULT_SEED})


def _listed(text: str, dest: str) -> list[str]:
    """Split a comma-separated flag value into its stripped items.

    Raises
    ------
    ValueError
        If the value names nothing.
    """
    items = [item.strip() for item in text.split(",") if item.strip()]
    if not items:
        raise ValueError(f"{_flag(dest)} names nothing: {text!r}.")
    return items


def _requested_splits(args: argparse.Namespace) -> list[str] | None:
    """The splits the command line asked for, or None when not given."""
    if args.splits is None:
        return None
    return _listed(args.splits, "splits")


def _subset_config(args: argparse.Namespace, split_list: list[str] | None):
    """The generic subset config, for datasets without a builder.

    ``--n-categories`` and ``--subsets`` are set on the instance as
    ``num_categories`` and ``digiface5_subsets``, the fields the
    datasets that read them declare, and reach those datasets through
    ``coerce_subset_config``. ``--files-per-identity`` is given as
    ``files_per_category``; only DigiFace-1M5 reaches this path with
    it, and ``--n-per-category`` is refused for that dataset.
    """
    from dnndatasets.api import SubsetConfig

    subset_config_kwargs = {}
    if args.n_ids is not None:
        subset_config_kwargs["num_identities"] = args.n_ids
    if args.categories is not None:
        subset_config_kwargs["categories"] = _listed(
            args.categories, "categories"
        )
    if split_list and len(split_list) == 1:
        subset_config_kwargs["split"] = split_list[0]
    elif split_list:
        subset_config_kwargs["splits"] = split_list
    if args.n_per_category is not None:
        subset_config_kwargs["files_per_category"] = args.n_per_category
    if args.files_per_identity is not None:
        subset_config_kwargs["files_per_category"] = args.files_per_identity
    if args.random_seed is not None:
        subset_config_kwargs["random_seed"] = args.random_seed

    subset_config = SubsetConfig(**subset_config_kwargs)
    if args.n_categories is not None:
        subset_config.num_categories = args.n_categories
    if args.subsets is not None:
        subset_config.digiface5_subsets = _listed(args.subsets, "subsets")
    return subset_config


def _download_config(args: argparse.Namespace, split_list: list[str] | None):
    """The download config every dataset starts from."""
    from dnndatasets.api import DownloadConfig

    subset_config = _subset_config(args, split_list)

    # Build download config
    config_kwargs = {
        "data_dir": args.output_dir,
        "show_progress": not args.no_progress,
        "force_download": args.force,
        "subset_config": subset_config,
    }

    if args.cache_dir:
        config_kwargs["cache_dir"] = args.cache_dir
    if args.auth_token is not None:
        config_kwargs["auth_token"] = args.auth_token
    if args.password_file is not None:
        config_kwargs["password"] = _read_password(args.password_file)

    config = DownloadConfig(**config_kwargs)
    return config


def _read_password(path: str) -> str:
    """Return the password a file holds, without its final line break.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file holds no password.
    """
    password = Path(path).read_text(encoding="utf-8").rstrip("\r\n")
    if not password:
        raise ValueError(f"The password file {path} is empty.")
    return password


def _downloader_for(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The downloader for this dataset, configured from the flags.

    A dataset with no builder of its own reaches the registry, which
    gives it the generic subset config of :func:`_subset_config`.
    """
    build = _DOWNLOADER_BUILDERS.get(args.dataset_name)
    if build is not None:
        return build(args, config, split_list)

    from dnndatasets.api import create_dataset_downloader

    return create_dataset_downloader(args.dataset_name, config=config)


def _report_download(result: dict) -> None:
    """Report where the dataset and its citation material landed."""
    # Show results
    print("\n✓ Download complete!")
    print(f"Dataset location: {result['dataset_dir']}")

    if "citation_files" in result:
        citation_dir = result["citation_files"]["directory"]
        print(f"\nCitation files: {citation_dir}")
        print("  - boilerplate.txt (plain text)")
        print("  - boilerplate.tex (LaTeX)")
        print("  - citation.bib (BibTeX)")
    print()


def _apply_run_flags(config, args: argparse.Namespace):
    """Set the output, progress, force and cache flags on ``config``."""
    config.data_dir = args.output_dir
    config.show_progress = not args.no_progress
    config.force_download = args.force
    if args.cache_dir:
        config.cache_dir = args.cache_dir
    return config


def _digiface1m72_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The digiface1m72 downloader, with the flags it reads."""
    from dnndatasets.api import (
        DigiFace1M72Downloader,
        get_digiface1m72_config,
    )

    config_kwargs = {}
    if args.subsets is not None:
        config_kwargs["subsets"] = [
            int(s) for s in _listed(args.subsets, "subsets")
        ]
    if args.n_ids is not None:
        config_kwargs["n_ids"] = args.n_ids
    if args.files_per_identity is not None:
        config_kwargs["files_per_identity"] = args.files_per_identity
    if split_list is not None:
        config_kwargs["splits"] = split_list
    if args.random_seed is not None:
        config_kwargs["random_seed"] = args.random_seed

    if config_kwargs:
        config = _apply_run_flags(
            get_digiface1m72_config(**config_kwargs), args
        )

    return DigiFace1M72Downloader(config=config)


def _imagenet1k_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The imagenet1k downloader, with the flags it reads.

    Without ``--splits``, the train split is downloaded.
    """
    from dnndatasets.api import (
        ImageNet1KDownloader,
        get_imagenet1k_config,
    )

    imagenet_kwargs = {"splits": split_list or [_DEFAULT_SPLIT]}
    if args.categories is not None:
        imagenet_kwargs["categories"] = _listed(args.categories, "categories")
    if args.n_per_category is not None:
        imagenet_kwargs["files_per_category"] = args.n_per_category
    if args.n_categories is not None:
        imagenet_kwargs["num_categories"] = args.n_categories
    if args.random_seed is not None:
        imagenet_kwargs["random_seed"] = args.random_seed

    # The helper answers a DownloadConfig; the command already has
    # one, carrying the flags common to every dataset.
    config.subset_config = get_imagenet1k_config(
        **imagenet_kwargs
    ).subset_config
    return ImageNet1KDownloader(config=config)


def _esc50_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The esc50 downloader, with the flags it reads."""
    from dnndatasets.api import Esc50Downloader, Esc50SubsetConfig

    esc_kwargs = {}
    if args.folds is not None:
        esc_kwargs["folds"] = [int(f) for f in _listed(args.folds, "folds")]
    if args.n_per_category is not None:
        esc_kwargs["files_per_category"] = args.n_per_category
    if args.random_seed is not None:
        esc_kwargs["random_seed"] = args.random_seed

    config.subset_config = Esc50SubsetConfig(**esc_kwargs)
    return Esc50Downloader(config=config)


def _audio_split_kwargs(
    args: argparse.Namespace, split_list: list[str] | None
) -> dict:
    """The subset fields FSD50K and VGGSound read from the flags."""
    kwargs = {}
    if split_list is not None:
        kwargs["splits"] = split_list
    if args.n_categories is not None:
        kwargs["num_categories"] = args.n_categories
    if args.n_per_category is not None:
        kwargs["files_per_category"] = args.n_per_category
    if args.random_seed is not None:
        kwargs["random_seed"] = args.random_seed
    return kwargs


def _fsd50k_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The fsd50k downloader, with the flags it reads."""
    from dnndatasets.api import (
        Fsd50kDownloader,
        Fsd50kSubsetConfig,
    )

    config.subset_config = Fsd50kSubsetConfig(
        **_audio_split_kwargs(args, split_list)
    )
    return Fsd50kDownloader(config=config)


def _vggsound_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The vggsound downloader, with the flags it reads."""
    from dnndatasets.api import (
        VggsoundDownloader,
        VggsoundSubsetConfig,
    )

    config.subset_config = VggsoundSubsetConfig(
        **_audio_split_kwargs(args, split_list)
    )
    return VggsoundDownloader(config=config)


def _audioset_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The audioset downloader, with the flags it reads."""
    from dnndatasets.api import (
        AudioSetDownloader,
        AudioSetSubsetConfig,
    )

    audioset_kwargs = {}
    if split_list is not None:
        audioset_kwargs["splits"] = split_list
    if args.n_per_category is not None:
        audioset_kwargs["files_per_category"] = args.n_per_category
    if args.random_seed is not None:
        audioset_kwargs["random_seed"] = args.random_seed
    if args.include_features:
        audioset_kwargs["include_features"] = True

    config.subset_config = AudioSetSubsetConfig(**audioset_kwargs)
    return AudioSetDownloader(config=config)


def _natural_sounds_165_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The natural-sounds-165 downloader, with the flags it reads."""
    from dnndatasets.api import (
        NaturalSounds165Downloader,
        NaturalSounds165SubsetConfig,
    )

    ns_kwargs = {}
    if args.supercategories is not None:
        ns_kwargs["supercategories"] = _listed(
            args.supercategories, "supercategories"
        )
    if args.files_per_supercategory is not None:
        ns_kwargs["files_per_supercategory"] = args.files_per_supercategory

    config.subset_config = NaturalSounds165SubsetConfig(**ns_kwargs)
    return NaturalSounds165Downloader(config=config)


def _food101_downloader(
    args: argparse.Namespace,
    config,
    split_list: list[str] | None,
):
    """The food101 downloader, with the flags it reads.

    Without ``--splits``, the train split is downloaded.
    """
    from dnndatasets.api import Food101Downloader, get_food101_config

    config_kwargs = {"splits": split_list or [_DEFAULT_SPLIT]}
    if args.categories is not None:
        config_kwargs["categories"] = _listed(args.categories, "categories")
    if args.n_per_category is not None:
        config_kwargs["files_per_category"] = args.n_per_category
    if args.random_seed is not None:
        config_kwargs["random_seed"] = args.random_seed

    config = _apply_run_flags(get_food101_config(**config_kwargs), args)
    return Food101Downloader(config=config)


# Datasets whose flags need a builder of their own.
_DOWNLOADER_BUILDERS = {
    "digiface1m72": _digiface1m72_downloader,
    "imagenet1k": _imagenet1k_downloader,
    "esc50": _esc50_downloader,
    "fsd50k": _fsd50k_downloader,
    "vggsound": _vggsound_downloader,
    "audioset": _audioset_downloader,
    "natural-sounds-165": _natural_sounds_165_downloader,
    "food101": _food101_downloader,
}


def cmd_boilerplate(args: argparse.Namespace) -> int:
    """Execute the boilerplate command."""
    from dnndatasets.citations.api import (
        generate_boilerplate_from_download,
    )

    print(f"\nGenerating boilerplate from {args.dataset_dir}...")

    result = generate_boilerplate_from_download(
        args.dataset_dir, output_format=args.format
    )

    if args.output:
        _save_boilerplate_result(result, Path(args.output), args.format)
    else:
        _print_boilerplate_result(result, args.format)

    print()
    return 0


def _save_boilerplate_result(
    result, output_path: Path, output_format: str
) -> None:
    """Write a generated boilerplate to the requested file or files.

    Parameters
    ----------
    result : str or dict
        Boilerplate as returned by ``generate_boilerplate_from_download``.
    output_path : Path
        Target file; for ``both`` its suffix is replaced by ``.txt``,
        ``.tex`` and ``.bib``.
    output_format : str
        Format the boilerplate was generated in.
    """
    if output_format == "both":
        # Save both text and LaTeX
        text_path = output_path.with_suffix(".txt")
        latex_path = output_path.with_suffix(".tex")

        with open(text_path, "w") as f:
            f.write(result["text"])
        print(f"Text saved to: {text_path}")

        with open(latex_path, "w") as f:
            f.write(result["latex"])
        print(f"LaTeX saved to: {latex_path}")

        bib_path = output_path.with_suffix(".bib")
        with open(bib_path, "w") as f:
            f.write(result["citation"])
        print(f"BibTeX saved to: {bib_path}")
        return

    with open(output_path, "w") as f:
        if isinstance(result, dict):
            import json

            json.dump(result, f, indent=2)
        else:
            f.write(result)
    print(f"Saved to: {output_path}")


def _print_boilerplate_result(result, output_format: str) -> None:
    """Print a generated boilerplate to standard output.

    Parameters
    ----------
    result : str or dict
        Boilerplate as returned by ``generate_boilerplate_from_download``.
    output_format : str
        Format the boilerplate was generated in.
    """
    if output_format == "both":
        print("\n" + "=" * 70)
        print("TEXT VERSION:")
        print("=" * 70)
        print(result["text"])
        print("\n" + "=" * 70)
        print("LATEX VERSION:")
        print("=" * 70)
        print(result["latex"])
        print("\n" + "=" * 70)
        print("CITATION:")
        print("=" * 70)
        print(result["citation"])
    elif isinstance(result, dict):
        import json

        print(json.dumps(result, indent=2))
    else:
        print(result)


def cmd_inspect(args: argparse.Namespace) -> int:
    """Execute the inspect command."""
    import json

    from dnndatasets.api import DNNDatasetLoader

    loader = DNNDatasetLoader(args.dataset_dir)

    print("\nDataset Information")
    print("=" * 70)

    # Basic info
    print(f"Name: {loader.info.name}")
    print(f"Description: {loader.info.description}")
    print(f"Path: {loader.dataset_dir}")

    # Splits
    if loader.info.available_splits:
        splits_str = ", ".join(loader.info.available_splits)
        print(f"\nAvailable splits: {splits_str}")

    # Load events for the specified split
    events = loader.load_events(args.split)

    print(f"\nSplit: {args.split}")
    print(f"Total images: {len(events):,}")

    if "identifier" in events.columns:
        n_identities = events["identifier"].nunique()
        print(f"Unique identities: {n_identities:,}")

    if "label" in events.columns:
        n_classes = events["label"].nunique()
        print(f"Unique classes: {n_classes:,}")

    # Show column info
    print(f"\nColumns: {', '.join(events.columns.tolist())}")

    # Show sample
    print("\nSample entries:")
    print(events.head(5).to_string(index=False))

    # Check for dataset_description.json
    desc_file = Path(args.dataset_dir) / "dataset_description.json"
    if desc_file.exists():
        with open(desc_file) as f:
            desc = json.load(f)

        if "SubsetInfo" in desc:
            print("\nSubset Information:")
            subset_info = desc["SubsetInfo"]
            for key, value in subset_info.items():
                print(f"  {key}: {value}")

    print()
    return 0


def cmd_ls(args: argparse.Namespace) -> int:
    """Execute the ls command."""
    from pathlib import Path

    base_path = Path(args.base_dir)

    # Find all dataset directories (starting with ds-)
    datasets = []
    for item in base_path.iterdir():
        if item.is_dir() and item.name.startswith("ds-"):
            # Check if it has dataset_description.json
            desc_file = item / "dataset_description.json"
            if desc_file.exists():
                datasets.append(item)

    if not datasets:
        print(f"No datasets found in {args.base_dir}")
        return 0

    print(f"\nDatasets in {args.base_dir}:")
    print("=" * 70)

    for dataset_path in sorted(datasets):
        import json

        print(f"\n📁 {dataset_path.name}")
        print(f"   Path: {dataset_path}")

        # Read description
        desc_file = dataset_path / "dataset_description.json"
        with open(desc_file) as f:
            desc = json.load(f)

        if "Name" in desc:
            print(f"   Name: {desc['Name']}")
        if "Description" in desc:
            print(f"   Description: {desc['Description']}")

        # Count files
        stimuli_dir = dataset_path / "stimuli"
        if stimuli_dir.exists():
            n_files = sum(1 for _ in stimuli_dir.rglob("*") if _.is_file())
            print(f"   Files: {n_files:,}")

        # Check for citation files
        citation_dir = dataset_path / "sourcedata" / "citation"
        if citation_dir.exists():
            print("   ✓ Citation files available")

    print()
    return 0


def main() -> int:
    """Run the command named on the command line and return its status.

    A failing command raises; :func:`run` reports it.
    """
    from dnndatasets.builtin import register_builtin_datasets

    register_builtin_datasets()

    parser = create_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    # Dispatch to appropriate command handler
    command_handlers = {
        "list": cmd_list,
        "info": cmd_info,
        "download": cmd_download,
        "boilerplate": cmd_boilerplate,
        "inspect": cmd_inspect,
        "ls": cmd_ls,
    }

    handler = command_handlers.get(args.command)
    if handler is None:
        print(f"Unknown command: {args.command}", file=sys.stderr)
        parser.print_help()
        return 1

    return handler(args)


def _report_failure(exc_type, failure, trace) -> None:
    """Report a failure no caller handled and leave with status 1.

    :func:`run` installs this as :data:`sys.excepthook`. A failure is
    printed as one ``error: <message>`` line on standard error. With
    :data:`TRACEBACK_VARIABLE` set, or for an interruption such as
    KeyboardInterrupt, the traceback is printed. The process is then
    left through :func:`leave`, which does not finalize the
    interpreter.
    """
    if os.environ.get(TRACEBACK_VARIABLE) or not issubclass(
        exc_type, Exception
    ):
        sys.__excepthook__(exc_type, failure, trace)
    else:
        print(f"error: {failure}", file=sys.stderr)
    leave(1)


def run() -> None:
    """Console entry point: run the command line tool and leave.

    ``main`` returns a status so that it can be called and checked,
    and lets a failing command raise. Here a failure is reported by
    :func:`_report_failure`, installed as :data:`sys.excepthook`.
    Leaving the process is separate, because the interpreter cannot
    finalize once the Hugging Face stack has been loaded.
    """
    sys.excepthook = _report_failure
    leave(main())


if __name__ == "__main__":
    run()
