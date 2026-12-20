"""
Benchmark Dataset Downloader for Deepfake Detection
Downloads: FaceForensics++, DFDC, Celeb-DF, ASVspoof 2019/2021
"""

import os
import sys
import json
import subprocess
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DATASETS_DIR = Path(__file__).parent / "datasets"

DATASETS = {
    "faceforensics_c23": {
        "name": "FaceForensics++ (c23 compression)",
        "type": "video",
        "size_gb": 50,
        "source": "official",
        "splits": ["train", "val", "test"],
        "methods": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "Original"],
        "download_script": "https://github.com/ondyari/FaceForensics/raw/master/dataset/download_faceforensics.py",
        "checksum": None
    },
    "faceforensics_c40": {
        "name": "FaceForensics++ (c40 compression)",
        "type": "video",
        "size_gb": 80,
        "source": "official",
        "splits": ["train", "val", "test"],
        "methods": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "Original"],
        "download_script": "https://github.com/ondyari/FaceForensics/raw/master/dataset/download_faceforensics.py",
        "checksum": None
    },
    "dfdc": {
        "name": "Deepfake Detection Challenge (DFDC)",
        "type": "video",
        "size_gb": 450,
        "source": "kaggle",
        "kaggle_dataset": "deepfake-detection-challenge/dfdc",
        "splits": ["train", "test"],
        "checksum": None
    },
    "celeb_df": {
        "name": "Celeb-DF v2",
        "type": "video",
        "size_gb": 15,
        "source": "official",
        "url": "http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html",
        "splits": ["train", "test"],
        "checksum": None
    },
    "asvspoof2019_la": {
        "name": "ASVspoof 2019 LA (Logical Access)",
        "type": "audio",
        "size_gb": 10,
        "source": "official",
        "url": "https://datashare.ed.ac.uk/handle/10283/3336",
        "splits": ["train", "dev", "eval"],
        "checksum": None
    },
    "asvspoof2021_la": {
        "name": "ASVspoof 2021 LA (Logical Access)",
        "type": "audio",
        "size_gb": 20,
        "source": "official",
        "url": "https://zenodo.org/record/4837263",
        "splits": ["train", "dev", "eval"],
        "checksum": None
    },
    "asvspoof2021_df": {
        "name": "ASVspoof 2021 DF (Deepfake)",
        "type": "audio",
        "size_gb": 15,
        "source": "official",
        "url": "https://zenodo.org/record/4837263",
        "splits": ["train", "dev", "eval"],
        "checksum": None
    },
    "wilddeepfake": {
        "name": "WildDeepfake",
        "type": "video",
        "size_gb": 20,
        "source": "kaggle",
        "kaggle_dataset": "xhluca/wilddeepfake",
        "splits": ["train", "test"],
        "checksum": None
    },
    "dfdc_preview": {
        "name": "DFDC Preview Set",
        "type": "video",
        "size_gb": 5,
        "source": "kaggle",
        "kaggle_dataset": "deepfake-detection-challenge/dfdc-preview",
        "splits": ["train", "test"],
        "checksum": None
    }
}


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> bool:
    """Run command and return success status."""
    try:
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            logger.error(f"Command failed: {' '.join(cmd)}")
            logger.error(f"stderr: {result.stderr[:500]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"Command timed out: {' '.join(cmd)}")
        return False
    except Exception as e:
        logger.error(f"Command error: {e}")
        return False


def download_faceforensics(dataset_key: str, output_dir: Path, compression: str = "c23") -> bool:
    """Download FaceForensics++ using official script."""
    logger.info(f"Downloading FaceForensics++ ({compression})...")
    
    script_path = output_dir / "download_faceforensics.py"
    
    # Download the official script
    import urllib.request
    ssl._create_default_https_context = ssl._create_unverified_context
    urllib.request.urlretrieve(
        "https://github.com/ondyari/FaceForensics/raw/master/dataset/download_faceforensics.py",
        script_path
    )
    
    # Run the script
    cmd = [
        sys.executable, str(script_path),
        "--compression", compression,
        "--dataset", "all",
        "--output_path", str(output_dir / f"faceforensics_{compression}")
    ]
    
    return run_cmd(cmd)


def download_kaggle_dataset(dataset_key: str, kaggle_slug: str, output_dir: Path) -> bool:
    """Download dataset from Kaggle."""
    logger.info(f"Downloading {dataset_key} from Kaggle ({kaggle_slug})...")
    
    # Check for kaggle.json
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if not kaggle_json.exists():
        logger.error(f"Kaggle credentials not found at {kaggle_json}")
        logger.error("Please download kaggle.json from https://www.kaggle.com/settings/account")
        return False
    
    # Set permissions
    os.chmod(kaggle_json, 0o600)
    
    # Install kaggle if needed
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "kaggle"])
    
    # Download
    cmd = [
        "kaggle", "datasets", "download",
        "-d", kaggle_slug,
        "-p", str(output_dir / dataset_key),
        "--unzip"
    ]
    
    return run_cmd(cmd)


def download_asvspoof(dataset_key: str, output_dir: Path) -> bool:
    """Download ASVspoof dataset - manual step with instructions."""
    logger.info(f"ASVspoof ({dataset_key}) requires manual download from official sources.")
    logger.info("Please download from:")
    
    urls = {
        "asvspoof2019_la": "https://datashare.ed.ac.uk/handle/10283/3336",
        "asvspoof2021_la": "https://zenodo.org/record/4837263",
        "asvspoof2021_df": "https://zenodo.org/record/4837263"
    }
    
    logger.info(f"  {urls.get(dataset_key, 'Unknown')}")
    logger.info(f"Extract to: {output_dir / dataset_key}")
    
    # Create directory structure
    (output_dir / dataset_key).mkdir(parents=True, exist_ok=True)
    (output_dir / dataset_key / "README.txt").write_text(
        f"ASVspoof dataset: {dataset_key}\n"
        f"Download from: {urls.get(dataset_key)}\n"
        f"Expected structure:\n"
        f"  train/\n"
        f"  dev/\n"
        f"  eval/\n"
        f"Each with .flac audio files and protocol .txt files"
    )
    
    return True


def create_dataset_index(datasets_dir: Path) -> Dict:
    """Create index of all downloaded datasets."""
    index = {"datasets": {}}
    
    for ds_dir in datasets_dir.iterdir():
        if ds_dir.is_dir() and not ds_dir.name.startswith('.'):
            # Count files
            video_files = list(ds_dir.rglob("*.mp4")) + list(ds_dir.rglob("*.avi")) + list(ds_dir.rglob("*.mov"))
            audio_files = list(ds_dir.rglob("*.wav")) + list(ds_dir.rglob("*.flac")) + list(ds_dir.rglob("*.mp3"))
            image_files = list(ds_dir.rglob("*.jpg")) + list(ds_dir.rglob("*.png")) + list(ds_dir.rglob("*.jpeg"))
            
            index["datasets"][ds_dir.name] = {
                "path": str(ds_dir.relative_to(datasets_dir)),
                "video_count": len(video_files),
                "audio_count": len(audio_files),
                "image_count": len(image_files),
                "size_mb": sum(f.stat().st_size for f in ds_dir.rglob("*") if f.is_file()) / (1024*1024)
            }
    
    return index


def main():
    parser = argparse.ArgumentParser(description="Download benchmark datasets for deepfake detection")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS.keys()) + ["all"], 
                       default=["all"], help="Datasets to download")
    parser.add_argument("--output-dir", type=Path, default=DATASETS_DIR, help="Output directory")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already downloaded datasets")
    
    args = parser.parse_args()
    
    if "all" in args.datasets:
        datasets_to_download = list(DATASETS.keys())
    else:
        datasets_to_download = args.datasets
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    for ds_key in datasets_to_download:
        if ds_key not in DATASETS:
            logger.warning(f"Unknown dataset: {ds_key}")
            continue
        
        ds_info = DATASETS[ds_key]
        output_path = args.output_dir / ds_key
        
        if args.skip_existing and output_path.exists() and any(output_path.iterdir()):
            logger.info(f"Skipping {ds_key} (already exists)")
            results[ds_key] = "skipped"
            continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Downloading: {ds_info['name']}")
        logger.info(f"Type: {ds_info['type']} | Est. Size: {ds_info.get('size_gb', '?')} GB")
        logger.info(f"{'='*60}")
        
        success = False
        
        if ds_key.startswith("faceforensics"):
            compression = "c23" if "c23" in ds_key else "c40"
            success = download_faceforensics(ds_key, args.output_dir, compression)
            
        elif ds_key in ["dfdc", "wilddeepfake", "dfdc_preview"]:
            success = download_kaggle_dataset(ds_key, ds_info["kaggle_dataset"], args.output_dir)
            
        elif ds_key.startswith("asvspoof"):
            success = download_asvspoof(ds_key, args.output_dir)
            
        elif ds_key == "celeb_df":
            logger.info("Celeb-DF requires manual download from:")
            logger.info("  http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html")
            logger.info(f"Extract to: {output_path}")
            output_path.mkdir(parents=True, exist_ok=True)
            success = True
            
        else:
            logger.warning(f"No download method for {ds_key}")
            success = False
        
        results[ds_key] = "success" if success else "failed"
        logger.info(f"Result: {results[ds_key]}")
    
    # Create index
    logger.info("\nCreating dataset index...")
    index = create_dataset_index(args.output_dir)
    index_path = args.output_dir / "dataset_index.json"
    index_path.write_text(json.dumps(index, indent=2))
    logger.info(f"Index saved to: {index_path}")
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("="*60)
    for ds, result in results.items():
        logger.info(f"  {ds}: {result}")
    
    logger.info("\nDataset Index:")
    for ds, info in index["datasets"].items():
        logger.info(f"  {ds}: {info['video_count']} videos, {info['audio_count']} audio, {info['image_count']} images ({info['size_mb']:.1f} MB)")


if __name__ == "__main__":
    import ssl
    main()
