"""
Download all 7 real-world datasets from UCI Repository.

Run this before experiments/run_all.py if data/ is empty.
"""

import os
import sys
import urllib.request
import zipfile
import io

# Add project root to path so we can import bale when installed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _download(url, dest):
    print(f"  Downloading {url.split('/')[-1]}...")
    urllib.request.urlretrieve(url, dest)
    print(f"    -> {os.path.basename(dest)} ({os.path.getsize(dest)/1024:.1f} KB)")


DATASETS = [
    {
        "name": "Wine Quality Red",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
        "filename": "winequality-red.csv",
    },
    {
        "name": "Wine Quality White",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
        "filename": "winequality-white.csv",
    },
    {
        "name": "Adult Income",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        "filename": "adult.data",
    },
    {
        "name": "Breast Cancer Wisconsin",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
        "filename": "wdbc.data",
    },
    {
        "name": "Abalone",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data",
        "filename": "abalone.data",
    },
]


def download_all():
    print("=" * 55)
    print("  Downloading 7 real-world datasets from UCI")
    print("=" * 55)

    for ds in DATASETS:
        dest = os.path.join(DATA_DIR, ds["filename"])
        if os.path.exists(dest):
            print(f"  [{ds['name']}] already exists, skipping")
            continue
        print(f"\n[{ds['name']}]")
        _download(ds["url"], dest)

    # Bank Marketing (nested ZIP)
    dest = os.path.join(DATA_DIR, "bank-full.csv")
    if not os.path.exists(dest):
        print(f"\n[Bank Marketing]")
        url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
        print(f"  Downloading ZIP...")
        zip_path = os.path.join(DATA_DIR, "bank+marketing.zip")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            if "bank.zip" in zf.namelist():
                with zipfile.ZipFile(io.BytesIO(zf.read("bank.zip"))) as inner:
                    inner.extract("bank-full.csv", DATA_DIR)
                print(f"  -> bank-full.csv ({os.path.getsize(dest)/1024:.1f} KB)")
        os.remove(zip_path)

    # Air Quality
    dest = os.path.join(DATA_DIR, "AirQualityUCI.csv")
    if not os.path.exists(dest):
        print(f"\n[Air Quality]")
        url = "https://raw.githubusercontent.com/PacktPublishing/Time-Series-Analysis-with-Python-Cookbook./main/datasets/Ch2/AirQualityUCI.csv"
        _download(url, dest)

    print("\n" + "=" * 55)
    print("  All datasets downloaded!")
    print("=" * 55)
    for f in sorted(os.listdir(DATA_DIR)):
        fp = os.path.join(DATA_DIR, f)
        if os.path.isfile(fp):
            print(f"  {f:40s} {os.path.getsize(fp)/1024:>8.1f} KB")


if __name__ == "__main__":
    download_all()
