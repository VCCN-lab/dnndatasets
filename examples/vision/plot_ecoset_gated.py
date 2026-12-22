"""
ecoset: license-gated access
============================

This example shows the credential ecoset needs, the error a download
raises without it, and a subset you can download once you have the
password. It downloads nothing, since a download needs the password.

ecoset's 1.5 million images sit in one password-protected archive. You
receive the password after you read and accept its license; no
password ships with this package. The same two steps apply to the full
THINGS edition and, with a Hugging Face token, to ImageNet-1K: accept
the terms at the publisher, then pass the credential in
:class:`~dnndatasets.api.DownloadConfig`.
"""

from pathlib import Path
import os
from dnndatasets.access import requires_agreement
from dnndatasets.api import (
    DownloadConfig,
    EcosetDownloader,
    EcosetSubsetConfig,
)

# %%
# Access requirement
# ------------------
# The dataset declares the credential it needs and where to obtain it,
# without contacting the archive. The output names the
# :class:`~dnndatasets.api.DownloadConfig` field the credential goes in,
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
# Missing password
# ----------------
# ``download()`` first reads the credential from the configuration
# field named above. When that field is empty, it raises
# :class:`~dnndatasets.access.DatasetAccessError` before any request,
# with a message that names the page where you accept the terms. You
# can run the same check on the configuration alone:

supplied = getattr(downloader.config, requirement.credential)
print(f"Released under an agreement: {requires_agreement(downloader.info)}")
print(f"{requirement.credential} supplied: {supplied is not None}")
if supplied is None:
    print("download() raises DatasetAccessError before any request.")

# %%
# Subset
# ------
# The archive holds 1,503,109 stored entries. A download reads its
# directory once and fetches only the selected entries by byte range.
# The subset below, 20 images from each of 10 of the 565 categories in
# the train split, transfers 200 images of the 154 GiB archive.
# ``to_suffix`` prints the part of the directory name the subset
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
# Dataset record
# --------------
# ``downloader.info`` holds the package's record of ecoset, available
# before anything is fetched: its size, number of images and
# categories, published splits and license. The overview table of all
# datasets shows the same record.

info = downloader.info
print(f"\nSize: {info.size_gb} GB for {info.num_samples} images "
      f"in {info.num_classes} categories")
print(f"Splits: {info.available_splits}")
print(f"License: {info.license}")
