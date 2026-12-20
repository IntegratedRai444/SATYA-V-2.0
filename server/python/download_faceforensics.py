"""
Download FaceForensics++ and other video deepfake datasets
"""
import os
import subprocess
import sys
from pathlib import Path

def download_faceforensics():
    """Download FaceForensics++ using official script"""
    dataset_dir = Path("datasets/faceforensics")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Try different URL for the download script
    script_urls = [
        "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/download_faceforensicspp.py",
        "https://github.com/ondyari/FaceForensics/raw/master/dataset/download_faceforensicspp.py",
    ]
    
    script_path = dataset_dir / "download_faceforensicspp.py"
    
    import urllib.request
    for url in script_urls:
        try:
            print(f"Trying: {url}")
            urllib.request.urlretrieve(url, script_path)
            print("Download script downloaded!")
            break
        except Exception as e:
            print(f"Failed: {e}")
            continue
    else:
        print("Could not download script. Creating minimal version...")
        create_minimal_script(script_path)
    
    # Run download for c23 (compressed) - smaller, good for training
    cmd = [
        sys.executable, str(script_path),
        "--data_dir", str(dataset_dir),
        "--compression", "c23",
        "--methods", "Deepfakes,Face2Face,FaceSwap,NeuralTextures"
    ]
    print("Running FaceForensics++ download (c23 compression)...")
    subprocess.run(cmd, check=True)

def create_minimal_script(script_path):
    """Create a minimal download script if official one fails"""
    script_content = '''#!/usr/bin/env python3
import argparse
import os
import sys
import zipfile
import urllib.request
from pathlib import Path

# FaceForensics++ file list (c23 compression)
FILES = {
    "original_sequences/youtube": "https://github.com/ondyari/FaceForensics/raw/master/dataset/original_sequences/youtube/c23.zip",
    "manipulated_sequences/Deepfakes": "https://github.com/ondyari/FaceForensics/raw/master/dataset/manipulated_sequences/Deepfakes/c23.zip",
    "manipulated_sequences/Face2Face": "https://github.com/ondyari/FaceForensics/raw/master/dataset/manipulated_sequences/Face2Face/c23.zip",
    "manipulated_sequences/FaceSwap": "https://github.com/ondyari/FaceForensics/raw/master/dataset/manipulated_sequences/FaceSwap/c23.zip",
    "manipulated_sequences/NeuralTextures": "https://github.com/ondyari/FaceForensics/raw/master/dataset/manipulated_sequences/NeuralTextures/c23.zip",
}

def download_file(url, dest):
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, dest)
    print(f"Extracting {dest}...")
    with zipfile.ZipFile(dest, 'r') as z:
        z.extractall(os.path.dirname(dest))
    os.remove(dest)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--compression", default="c23")
    parser.add_argument("--methods", default="Deepfakes,Face2Face,FaceSwap,NeuralTextures")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    methods = args.methods.split(",")
    
    # Download original sequences
    for key, url in FILES.items():
        if "original" in key or any(m in key for m in methods):
            dest = data_dir / f"{key.replace('/', '_')}.zip"
            try:
                download_file(url, dest)
            except Exception as e:
                print(f"Failed to download {key}: {e}")

if __name__ == "__main__":
    main()
'''
    with open(script_path, 'w') as f:
        f.write(script_content)

def download_dfdc():
    print("DFDC: kaggle competitions download -c dfdc")

def download_celebdf():
    print("Celeb-DF: http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html")

def download_asvspoof():
    print("ASVspoof 2019: https://datashare.ed.ac.uk/handle/10283/3336")
    print("ASVspoof 2021: https://www.asvspoof.org/asvspoof2021/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--faceforensics", action="store_true")
    parser.add_argument("--asvspoof", action="store_true")
    args = parser.parse_args()
    
    if args.faceforensics:
        download_faceforensics()
    if args.asvspoof:
        download_asvspoof()
    if not args.faceforensics and not args.asvspoof:
        print("Usage: python download_faceforensics.py --faceforensics --asvspoof")
