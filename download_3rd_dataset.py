"""
download_3rd_dataset.py
=======================
Downloads the 3rd dataset  (Kaggle: gunavenkatdoddi/eye-diseases-classification,
about 4217 fundus images, 4 classes, 771 MB zip)  into  data/3rd_dataset/

Two methods, tried in this order (--method auto):
  1. kagglehub        pip install kagglehub
  2. Kaggle REST API  pip install requests   (needs your Kaggle credentials)

If Kaggle asks for credentials, create a token (Kaggle > Settings > API) and set,
in the same PowerShell window:
    $env:KAGGLE_USERNAME = "your_kaggle_username"
    $env:KAGGLE_KEY      = "your_kaggle_key"

Usage:
    python download_3rd_dataset.py
    python download_3rd_dataset.py --method api
    python download_3rd_dataset.py --force        # delete and download again

Nothing outside data/3rd_dataset (and a temporary folder next to it that is
removed afterwards) is touched. Your data/train and data/test stay as they are.
"""

import argparse
import os
import shutil
import zipfile

from build_three_dataset import IMG_EXT, find_class_root

SLUG = "gunavenkatdoddi/eye-diseases-classification"
DEFAULT_API_URL = f"https://www.kaggle.com/api/v1/datasets/download/{SLUG}"


def report(dst: str) -> None:
    root, dirs = find_class_root(dst)
    print(f"\n[Download] class folders found in: {root}")
    total = 0
    for cls, d in dirs.items():
        n = sum(1 for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        total += n
        print(f"  {cls:<24}{n:>6}")
    print(f"  {'TOTAL':<24}{total:>6}   (expected about 4217)")
    if not 3500 <= total <= 5000:
        print("[warn] the total is far from 4217 -- check that the download is complete.")


def download_kagglehub(dst: str, tmp: str) -> None:
    os.makedirs(tmp, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = tmp            # keep the cache inside the project
    import kagglehub                               # ImportError -> handled by the caller
    print("[Download] method: kagglehub (this can take several minutes, 771 MB)")
    path = kagglehub.dataset_download(SLUG)
    shutil.move(path, dst)                         # dst must not exist yet


def download_api(dst: str, tmp: str, url: str) -> None:
    import requests
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not (user and key):
        raise RuntimeError("KAGGLE_USERNAME / KAGGLE_KEY are not set")
    os.makedirs(tmp, exist_ok=True)
    zpath = os.path.join(tmp, "dataset.zip")
    print("[Download] method: Kaggle API (771 MB)")
    with requests.get(url, auth=(user, key), stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(zpath, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print("\n[Download] extracting...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dst)
    os.remove(zpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="./data/3rd_dataset")
    ap.add_argument("--method", choices=["auto", "kagglehub", "api"], default="auto")
    ap.add_argument("--api_url", default=DEFAULT_API_URL, help=argparse.SUPPRESS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dst = os.path.abspath(args.dst)
    tmp = os.path.join(os.path.dirname(dst), "_download_tmp")

    if os.path.isdir(dst) and os.listdir(dst):
        if not args.force:
            print(f"[Download] {dst} already exists -- nothing to do (use --force to download again).")
            report(dst)
            return
        shutil.rmtree(dst)

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    methods = ["kagglehub", "api"] if args.method == "auto" else [args.method]

    errors = []
    try:
        for m in methods:
            shutil.rmtree(dst, ignore_errors=True)      # drop any partial attempt
            try:
                if m == "kagglehub":
                    download_kagglehub(dst, tmp)
                else:
                    download_api(dst, tmp, args.api_url)
                break
            except Exception as e:                      # noqa: BLE001 - report and try next
                errors.append(f"{m}: {type(e).__name__}: {e}")
                print(f"[Download] {m} failed -> {type(e).__name__}: {e}")
        else:
            print("\n[Download] All methods failed:")
            for e in errors:
                print("  -", e)
            print(
                "\nWhat to try:\n"
                "  1. pip install kagglehub requests\n"
                "  2. Kaggle > Settings > API > create a token, then in PowerShell:\n"
                '       $env:KAGGLE_USERNAME = "your_username"\n'
                '       $env:KAGGLE_KEY      = "your_key"\n'
                "  3. run this script again (python download_3rd_dataset.py)\n"
            )
            raise SystemExit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    report(dst)
    print("\n[Download] done. Next: python build_three_dataset.py")


if __name__ == "__main__":
    main()