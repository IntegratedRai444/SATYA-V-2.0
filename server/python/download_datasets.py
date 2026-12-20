"""
Download available deepfake datasets (no-form required)
"""
import os
import subprocess
import sys
from pathlib import Path
import urllib.request
import zipfile
import tarfile

def download_wilddeepfake():
    """Download WildDeepfake dataset - available on Google Drive/Kaggle"""
    dataset_dir = Path("datasets/wilddeepfake")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("WildDeepfake: Download from Kaggle")
    print("  kaggle datasets download -d deepfake/wilddeepfake")

def download_deepfake_detection_challenge():
    """Download DFDC preview/sample"""
    dataset_dir = Path("datasets/dfdc_sample")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("DFDC: Download from Kaggle")
    print("  kaggle competitions download -c dfdc")
    print("  Or sample: kaggle datasets download -d google/deepfake-detection-challenge")

def download_celebdf():
    """Celeb-DF - requires request"""
    dataset_dir = Path("datasets/celebdf")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("Celeb-DF: Request access at")
    print("  http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html")

def download_asvspoof2019():
    """Download ASVspoof 2019 LA from Edinburgh DataShare"""
    dataset_dir = Path("datasets/asvspoof2019")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Edinburgh DataShare has the data
    base_url = "https://datashare.ed.ac.uk/bitstream/handle/10283/3336"
    files = {
        "LA.tar.gz": f"{base_url}/LA.tar.gz?sequence=1&isAllowed=y",
    }
    
    for fname, url in files.items():
        dest = dataset_dir / fname
        if not dest.exists():
            try:
                print(f"Downloading {fname}...")
                urllib.request.urlretrieve(url, dest)
                print(f"Extracting {fname}...")
                with tarfile.open(dest, 'r:gz') as tf:
                    tf.extractall(dataset_dir)
                dest.unlink()
                print(f"Done: {fname}")
            except Exception as e:
                print(f"Failed to download {fname}: {e}")
                print(f"Manual: {url}")

def download_asvspoof2021():
    """ASVspoof 2021 - requires registration"""
    dataset_dir = Path("datasets/asvspoof2021")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("ASVspoof 2021: Register at")
    print("  https://www.asvspoof.org/asvspoof2021/")

def download_ko_df():
    """KoDF - Korean Deepfake Dataset (public)"""
    dataset_dir = Path("datasets/kodf")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("KoDF: Download from")
    print("  https://github.com/DeepfakeDetection/KoDF")

def download_dfdc_preview():
    """DFDC Preview dataset (smaller, public)"""
    dataset_dir = Path("datasets/dfdc_preview")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print("DFDC Preview: Download from")
    print("  https://ai.googleblog.com/2020/02/deepfake-detection-challenge-dataset.html")
    print("  Or Kaggle: kaggle datasets download -d google/deepfake-detection-challenge")

def list_available():
    print("=" * 60)
    print("AVAILABLE DATASETS FOR AUTO-DOWNLOAD:")
    print("=" * 60)
    print()
    print("1. ASVspoof 2019 LA (Audio) - Auto-download from Edinburgh DataShare")
    print("   -> python download_datasets.py --asvspoof2019")
    print()
    print("MANUAL DOWNLOAD REQUIRED (fill forms/register):")
    print()
    print("2. FaceForensics++ (Video) - Google Form required")
    print("   -> https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform")
    print()
    print("3. DFDC / DFDC Preview (Video) - Kaggle competition")
    print("   -> kaggle competitions download -c dfdc")
    print("   -> kaggle datasets download -d google/deepfake-detection-challenge")
    print()
    print("4. Celeb-DF (Video) - Request access")
    print("   -> http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html")
    print()
    print("5. ASVspoof 2021 (Audio) - Register")
    print("   -> https://www.asvspoof.org/asvspoof2021/")
    print()
    print("6. WildDeepfake (Video) - Kaggle")
    print("   -> kaggle datasets download -d deepfake/wilddeepfake")
    print()
    print("7. KoDF (Video) - Public GitHub")
    print("   -> https://github.com/DeepfakeDetection/KoDF")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--asvspoof2019", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    
    if args.list:
        list_available()
    elif args.asvspoof2019:
        download_asvspoof2019()
    else:
        list_available()
