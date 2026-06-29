#!/usr/bin/env python3
"""
Download the CrackForest dataset (public, academic use) into data/crackforest/.

CrackForest is hosted at:
  https://github.com/cuilimeng/CrackForest-dataset

This script clones (sparse-checkout) only the image and ground-truth folders.
If git is unavailable it falls back to downloading a zip archive.

Usage
-----
    python scripts/download_data.py
    python scripts/download_data.py --dest data/crackforest --max-images 50
"""

import argparse
import os
import sys
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path


CRACKFOREST_ZIP_URL = (
    "https://github.com/cuilimeng/CrackForest-dataset/archive/refs/heads/master.zip"
)
CRACKFOREST_SUBDIR = "CrackForest-dataset-master"


def download_via_zip(dest: Path) -> None:
    zip_path = dest.parent / "crackforest_tmp.zip"
    print(f"Downloading CrackForest archive from GitHub …")
    urllib.request.urlretrieve(CRACKFOREST_ZIP_URL, zip_path)
    print(f"Extracting to {dest} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest.parent / "_cf_tmp")
    src = dest.parent / "_cf_tmp" / CRACKFOREST_SUBDIR
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(src), str(dest))
    shutil.rmtree(dest.parent / "_cf_tmp", ignore_errors=True)
    if zip_path.exists():
        zip_path.unlink()
    print(f"Done. Dataset at {dest}")


def count_images(dest: Path) -> int:
    return len(list(dest.rglob("*.jpg"))) + len(list(dest.rglob("*.png")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CrackForest dataset.")
    parser.add_argument("--dest", default="data/crackforest", help="Destination folder.")
    parser.add_argument(
        "--max-images", type=int, default=None,
        help="Keep only the first N images (for quick tests).",
    )
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    if count_images(dest) > 0:
        print(f"Dataset already present at {dest} ({count_images(dest)} images). Skipping download.")
    else:
        download_via_zip(dest)

    n = count_images(dest)
    print(f"Dataset ready: {n} images found under {dest}")

    if args.max_images is not None and n > args.max_images:
        # Keep only the first --max-images images from the image subfolder
        all_imgs = sorted(
            list(dest.rglob("*.jpg")) + list(dest.rglob("*.png"))
        )
        to_delete = all_imgs[args.max_images:]
        for p in to_delete:
            p.unlink()
        print(f"Trimmed to {args.max_images} images.")


if __name__ == "__main__":
    main()
