#!/usr/bin/env python3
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
