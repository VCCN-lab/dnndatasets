"""
ecoset: license-gated access
============================

This example shows how a gated dataset declares the credential it
needs, how a download without it is refused, and the selection that
follows once you have a password. It does not download anything, since
a download needs the password.

ecoset's 1.5 million images sit in one password-protected archive. The
password is issued only after you have read and accepted its license.
No password ships with this package, and a download without one is
refused before the archive is contacted.

The same two steps apply to the full THINGS edition and, with a
Hugging Face token, to ImageNet-1K: accept the terms at the publisher,
then pass the credential in :class:`~dnndatasets.DownloadConfig`.
"""

# %%
# Imports
# -------
from pathlib import Path
import os
from dnndatasets.access import requires_agreement
from dnndatasets.base import DownloadConfig
from dnndatasets.vision.ecoset import EcosetDownloader, EcosetSubsetConfig

# %%
# Access requirement
# ------------------
# The dataset declares that it needs a credential and where to obtain
# one, without contacting the archive. The output names the
# :class:`~dnndatasets.DownloadConfig` field the credential goes in,
# ``password``, the page where you read and accept the license, and the
# steps to follow there.

# Downloads go to DNNDATASETS_EXAMPLE_DIR if you set it, and to
# ~/.cache/dnndatasets otherwise.
default_root = Path.home() / ".cache" / "dnndatasets"
example_root = Path(os.environ.get("DNNDATASETS_EXAMPLE_DIR", default_root))

downloader = EcosetDownloader(
    config=DownloadConfig(data_dir=example_root / "ecoset_gated")
)
requirement = downloader.info.access

print(f"Credential needed: {requirement.credential}")
print(f"Obtain it at: {requirement.obtain_url}")
print(f"\n{requirement.instructions}")

# %%
# Refusal without a password
# --------------------------
# ``download()`` first reads the credential from the configuration
# field named above. When that field is empty, it raises
# :class:`~dnndatasets.access.DatasetAccessError`, whose message names
# the page where you accept the terms. The refusal comes before any
# request, so an unattended run fails before any transfer. You can run
# the same check on the configuration alone:

supplied = getattr(downloader.config, requirement.credential)
print(f"Released under an agreement: {requires_agreement(downloader.info)}")
print(f"{requirement.credential} supplied: {supplied is not None}")
if supplied is None:
    print("download() raises DatasetAccessError before any request.")

# %%
# Selection with a password
# -------------------------
# The archive holds 1,503,109 stored entries. Its directory is read
# once, and only the selected entries are fetched by byte range. The
# selection below, 20 images from each of 10 of the 565 categories in
# the train split, transfers 200 images of the 154 GB archive.
# ``to_suffix`` prints the part of the directory name the selection
# writes: the split, since it is not all three, the number of
# categories and the files per category.

config = EcosetSubsetConfig(
    splits=["train"],
    num_categories=10,
    files_per_category=20,
    random_seed=42,
)

print(f"\nsplits={config.splits}")
print(f"categories={config.num_categories}, "
      f"per category={config.files_per_category}")
print(f"suffix: {config.to_suffix()}")

print("\nWith a password, the download is:")
print("  EcosetDownloader(config=DownloadConfig(")
print('      password="<password from the license step>",')
print("      subset_config=config,")
print("  )).download()")

# %%
# Source description
# ------------------
# The package's record of ecoset, available before anything is
# fetched: its size, number of images and categories, its published
# splits and its license. The overview table of every dataset shows the
# same record.

info = downloader.info
print(f"\nSize: {info.size_gb} GB for {info.num_samples} images "
      f"in {info.num_classes} categories")
print(f"Splits: {info.available_splits}")
print(f"License: {info.license}")
