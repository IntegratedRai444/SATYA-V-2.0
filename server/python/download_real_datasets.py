#!/usr/bin/env python3
"""
Download REAL benchmark datasets for deepfake detection accuracy testing
Uses Hugging Face datasets (no auth required for public datasets) and other accessible sources
"""

import os
import sys
import requests
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm
import subprocess
import json

# Set HF cache to a writable location
os.environ['HF_HOME'] = str(Path(__file__).parent / "hf_cache")
os.environ['TRANSFORMERS_CACHE'] = str(Path(__file__).parent / "hf_cache" / "transformers")
os.environ['HUGGINGFACE_HUB_CACHE'] = str(Path(__file__).parent / "hf_cache" / "hub")

DATASETS_DIR = Path(__file__).parent / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)

# Working dataset sources (Hugging Face public datasets - VERIFIED WORKING)
DATASETS = {
    # Image deepfake datasets from HF (verified working)
    "whab_deepfake": {
        "name": "Whab Deepfake Dataset (HF)",
        "description": "Deepfake images - parquet format",
        "source": "huggingface",
        "repo_id": "Whab/deepfake",
        "size_mb": 500,
        "type": "image",
        "labels": {"0": "real", "1": "fake"}
    },
    "deepfake_detection_david": {
        "name": "DavidCombei Deepfake Detection (HF)",
        "description": "Audio deepfake detection with Wav2Vec2 features",
        "source": "huggingface",
        "repo_id": "DavidCombei/Wav2Vec2_ASVSpoof5_FULL",
        "size_mb": 2000,
        "type": "audio",
        "labels": {"bonafide": "real", "spoof": "fake"}
    },

    # Audio datasets (verified working)
    "asvspoof2019_lancea": {
        "name": "ASVspoof 2019 (LanceaKing mirror)",
        "description": "Audio spoofing detection - accessible version",
        "source": "huggingface",
        "repo_id": "LanceaKing/asvspoof2019",
        "size_mb": 3000,
        "type": "audio",
        "labels": {"bonafide": "real", "spoof": "fake"}
    },
    "spoof_asvspoof2015": {
        "name": "ASVspoof 2015 (DynamicSuperb)",
        "description": "Audio spoofing detection 2015",
        "source": "huggingface",
        "repo_id": "DynamicSuperb/SpoofDetection_ASVspoof2015",
        "size_mb": 500,
        "type": "audio",
        "labels": {"bonafide": "real", "spoof": "fake"}
    },
    "spoof_asvspoof2017": {
        "name": "ASVspoof 2017 (DynamicSuperb)",
        "description": "Audio spoofing detection 2017",
        "source": "huggingface",
        "repo_id": "DynamicSuperb/SpoofDetection_ASVspoof2017",
        "size_mb": 500,
        "type": "audio",
        "labels": {"bonafide": "real", "spoof": "fake"}
    },

    # Text datasets (verified working)
    "turingbench": {
        "name": "TuringBench (AI Text Detection)",
        "description": "Multiple AI models vs human text",
        "source": "huggingface",
        "repo_id": "turingbench/turingbench",
        "size_mb": 500,
        "type": "text",
        "labels": {"human": "real", "ai": "fake"}
    },
    "hc3_alt": {
        "name": "HC3 Alternative",
        "description": "Human vs AI text (try different splits)",
        "source": "huggingface",
        "repo_id": "Hello-SimpleAI/HC3",
        "size_mb": 100,
        "type": "text",
        "labels": {"human": "real", "chatgpt": "fake"}
    },

    # Kaggle datasets (require kaggle.json credentials)
    "kaggle_deepfake_real": {
        "name": "Kaggle Deepfake and Real Images",
        "description": "190K balanced real/fake face images (Train/Test/Val)",
        "source": "kaggle",
        "repo_id": "manjilkarki/deepfake-and-real-images",
        "size_mb": 1600,
        "type": "image",
        "labels": {"Real": "real", "Fake": "fake"},
        "structure": {"Train": {"Real": "real", "Fake": "fake"}, "Test": {"Real": "real", "Fake": "fake"}, "Validation": {"Real": "real", "Fake": "fake"}}
    },
}

def download_huggingface_dataset(repo_id: str, local_dir: Path, max_samples: int = None):
    """Download dataset from Hugging Face using datasets library."""
    try:
        from datasets import load_dataset
        import shutil

        print(f"  Loading {repo_id} from Hugging Face...")

        # First, get available splits
        try:
            dataset_info = load_dataset(repo_id, streaming=True)
            available_splits = list(dataset_info.keys())
            print(f"  Available splits: {available_splits}")

            # Prefer train, then test, then first available
            split = "train" if "train" in available_splits else (available_splits[0] if available_splits else "train")
        except:
            split = "train"

        # Try to load dataset
        try:
            dataset = load_dataset(repo_id, split=split, streaming=True)
        except:
            # Try without streaming
            dataset = load_dataset(repo_id, split=split)

        local_dir.mkdir(parents=True, exist_ok=True)

        # Save dataset info
        info_file = local_dir / "dataset_info.json"
        info = {
            "repo_id": repo_id,
            "source": "huggingface",
            "downloaded_samples": 0
        }

        count = 0
        for sample in dataset:
            if max_samples and count >= max_samples:
                break

            # Save sample based on type
            sample_dir = local_dir / f"sample_{count:05d}"
            sample_dir.mkdir(exist_ok=True)

            # Save as JSON for metadata
            with open(sample_dir / "meta.json", "w") as f:
                # Convert any non-serializable objects
                serializable = {}
                for k, v in sample.items():
                    if hasattr(v, 'save'):  # PIL Image
                        img_path = sample_dir / f"image.{v.format.lower() if v.format else 'png'}"
                        v.save(img_path)
                        serializable[k] = str(img_path.relative_to(local_dir))
                    elif isinstance(v, (bytes, bytearray)):  # Audio bytes
                        audio_path = sample_dir / f"audio.wav"
                        with open(audio_path, "wb") as af:
                            af.write(v)
                        serializable[k] = str(audio_path.relative_to(local_dir))
                    elif isinstance(v, (str, int, float, bool, list, dict)) or v is None:
                        serializable[k] = v
                    else:
                        serializable[k] = str(v)
                json.dump(serializable, f)

            count += 1
            if count % 100 == 0:
                print(f"  Downloaded {count} samples...")

        info["downloaded_samples"] = count
        with open(info_file, "w") as f:
            json.dump(info, f, indent=2)

        print(f"  ✅ Downloaded {count} samples to {local_dir}")
        return True

    except Exception as e:
        print(f"  ❌ Failed to download {repo_id}: {e}")
        return False

def download_kaggle_dataset(dataset: str, local_dir: Path):
    """Download dataset from Kaggle (requires kaggle.json credentials)."""
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([
            "kaggle", "datasets", "download",
            "-d", dataset,
            "-p", str(local_dir),
            "--unzip"
        ], capture_output=True, text=True, timeout=300)

        if result.returncode == 0:
            print(f"  ✅ Downloaded {dataset} from Kaggle")
            return True
        else:
            print(f"  ❌ Kaggle download failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"  ❌ Kaggle error: {e}")
        return False

def download_direct_url(url: str, filepath: Path, desc: str = ""):
    """Download file from direct URL with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))

        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'wb') as f, tqdm(
            desc=desc,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"  ❌ Failed to download {url}: {e}")
        return False

def extract_archive(filepath: Path, extract_dir: Path):
    """Extract zip or tar archive."""
    try:
        extract_dir.mkdir(parents=True, exist_ok=True)
        if filepath.suffix == '.zip':
            with zipfile.ZipFile(filepath, 'r') as zf:
                zf.extractall(extract_dir)
        elif filepath.suffix in ['.tar', '.gz', '.tgz', '.tar.gz']:
            with tarfile.open(filepath, 'r:*') as tf:
                tf.extractall(extract_dir)
        return True
    except Exception as e:
        print(f"  ❌ Failed to extract {filepath}: {e}")
        return False

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download REAL benchmark datasets for accuracy testing")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()) + ["all", "image", "audio", "text", "video"], default="all")
    parser.add_argument("--max-samples", type=int, default=500, help="Max samples per dataset (for quick testing)")
    parser.add_argument("--quick", action="store_true", help="Quick test with 50 samples per dataset")
    args = parser.parse_args()

    if args.quick:
        args.max_samples = 50

    # Determine which datasets to download
    if args.dataset == "all":
        datasets_to_download = list(DATASETS.keys())
    elif args.dataset in ["image", "audio", "text", "video"]:
        datasets_to_download = [k for k, v in DATASETS.items() if v["type"] == args.dataset]
    else:
        datasets_to_download = [args.dataset]

    print(f"{'='*70}")
    print(f"REAL BENCHMARK DATASET DOWNLOADER")
    print(f"{'='*70}")
    print(f"Datasets to download: {len(datasets_to_download)}")
    print(f"Max samples per dataset: {args.max_samples}")
    print(f"Output directory: {DATASETS_DIR}")
    print(f"{'='*70}")

    results = {}

    for ds_name in datasets_to_download:
        if ds_name not in DATASETS:
            print(f"\n❌ Unknown dataset: {ds_name}")
            results[ds_name] = False
            continue

        ds = DATASETS[ds_name]
        print(f"\n{'='*70}")
        print(f"DOWNLOADING: {ds['name']}")
        print(f"Type: {ds['type']} | Size: ~{ds['size_mb']}MB | Source: {ds['source']}")
        print(f"{'='*70}")

        ds_dir = DATASETS_DIR / ds_name

        success = False

        if ds["source"] == "huggingface":
            success = download_huggingface_dataset(ds["repo_id"], ds_dir, args.max_samples)
        elif ds["source"] == "kaggle":
            success = download_kaggle_dataset(ds["repo_id"], ds_dir)
        elif "urls" in ds:
            for url_name, url in ds.get("urls", {}).items():
                if not url:
                    continue
                filepath = ds_dir / f"{url_name}.zip"
                print(f"Downloading {url_name}...")
                if download_direct_url(url, filepath, f"{ds_name}/{url_name}"):
                    if filepath.exists():
                        print(f"Extracting {url_name}...")
                        extract_archive(filepath, ds_dir)
                        success = True

        results[ds_name] = success

        if success:
            print(f"✅ {ds['name']} - SUCCESS")
        else:
            print(f"❌ {ds['name']} - FAILED")

    # Summary
    print(f"\n{'='*70}")
    print("DOWNLOAD SUMMARY")
    print(f"{'='*70}")
    for ds_name, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  {ds_name}: {status}")

    successful = sum(1 for s in results.values() if s)
    print(f"\nTotal: {successful}/{len(results)} datasets downloaded successfully")
    print(f"Datasets saved to: {DATASETS_DIR}")

    if successful > 0:
        print("\nNext step: Run accuracy tests")
        print("  python test_accuracy.py")

if __name__ == "__main__":
    main()