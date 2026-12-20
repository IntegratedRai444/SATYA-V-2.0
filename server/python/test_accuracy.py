#!/usr/bin/env python3
"""
Test accuracy of all detectors on REAL benchmark datasets
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from sentinel_agent import SentinelAgent
from detectors.image_detector import ImageDetector
from detectors.audio_detector import AudioDetector
from detectors.text_nlp_detector import TextNLPDetector as TextDetector
from detectors.video_detector import VideoDetector

DATASETS_DIR = Path(__file__).parent / "datasets"

def load_image_dataset(dataset_dir: Path):
    """Load image dataset from downloaded files."""
    samples = []
    meta_files = list(dataset_dir.glob("sample_*/meta.json"))
    for meta_file in meta_files:
        with open(meta_file) as f:
            meta = json.load(f)
        # Find the image file
        sample_dir = meta_file.parent
        img_files = list(sample_dir.glob("image.*"))
        if img_files:
            meta["image_path"] = str(img_files[0])
            samples.append(meta)
    return samples

def load_text_dataset(dataset_dir: Path):
    """Load text dataset from downloaded files."""
    samples = []
    meta_files = list(dataset_dir.glob("sample_*/meta.json"))
    for meta_file in meta_files:
        with open(meta_file) as f:
            meta = json.load(f)
        samples.append(meta)
    return samples

def load_audio_dataset(dataset_dir: Path):
    """Load audio dataset from downloaded files."""
    samples = []
    meta_files = list(dataset_dir.glob("sample_*/meta.json"))
    for meta_file in meta_files:
        with open(meta_file) as f:
            meta = json.load(f)
        sample_dir = meta_file.parent
        audio_files = list(sample_dir.glob("audio.*"))
        if audio_files:
            meta["audio_path"] = str(audio_files[0])
            samples.append(meta)
    return samples

def load_video_dataset(dataset_dir: Path):
    """Load video dataset from downloaded files."""
    samples = []
    meta_files = list(dataset_dir.glob("sample_*/meta.json"))
    for meta_file in meta_files:
        with open(meta_file) as f:
            meta = json.load(f)
        sample_dir = meta_file.parent
        video_files = list(sample_dir.glob("video.*"))
        if video_files:
            meta["video_path"] = str(video_files[0])
            samples.append(meta)
    return samples

def evaluate_image(samples, detector):
    """Evaluate image detector on real dataset."""
    results = {"real_correct": 0, "fake_correct": 0, "total_real": 0, "total_fake": 0, "predictions": []}

    for sample in tqdm(samples, desc="Evaluating images"):
        try:
            # Load image
            from PIL import Image
            img = Image.open(sample["image_path"]).convert("RGB")
            img_array = np.array(img)

            # Get ground truth
            # Dataset labels: 0=real, 1=fake
            gt_label = sample.get("label", sample.get("class", None))
            if gt_label is None:
                continue

            gt = "real" if gt_label in [0, "0", "real", "REAL"] else "fake"

            # Run detection
            result = detector.analyze(img_array)
            pred = result.get("authenticity", "").upper()
            conf = result.get("confidence", 0)

            if pred == "REAL":
                pred_label = "real"
            elif pred == "FAKE":
                pred_label = "fake"
            else:
                pred_label = "uncertain"

            results["predictions"].append({
                "ground_truth": gt,
                "prediction": pred_label,
                "confidence": conf,
                "correct": pred_label == gt
            })

            if gt == "real":
                results["total_real"] += 1
                if pred_label == "real":
                    results["real_correct"] += 1
            else:
                results["total_fake"] += 1
                if pred_label == "fake":
                    results["fake_correct"] += 1

        except Exception as e:
            print(f"Error on sample: {e}")
            continue

    # Calculate metrics
    total = results["total_real"] + results["total_fake"]
    if total > 0:
        results["accuracy"] = (results["real_correct"] + results["fake_correct"]) / total
        results["real_accuracy"] = results["real_correct"] / results["total_real"] if results["total_real"] > 0 else 0
        results["fake_accuracy"] = results["fake_correct"] / results["total_fake"] if results["total_fake"] > 0 else 0

    return results

def evaluate_text(samples, detector):
    """Evaluate text detector on real dataset."""
    results = {"real_correct": 0, "fake_correct": 0, "total_real": 0, "total_fake": 0, "predictions": []}

    for sample in tqdm(samples, desc="Evaluating text"):
        try:
            # Try multiple keys for text content (TuringBench uses 'Generation')
            text = sample.get("text", sample.get("content", sample.get("human", sample.get("chatgpt", sample.get("Generation", "")))))
            if not text:
                continue

            # Get ground truth - TuringBench labels: "human" = real, everything else = AI/fake
            gt = sample.get("label", sample.get("source", sample.get("class", ""))).lower()
            if gt == "human":
                gt = "real"
            elif gt in ["grover_base", "grover_large", "grover_mega", "pplm_gpt2", "transfo_xl",
                       "xlnet_base", "xlnet_large", "xlm", "gpt2_small", "gpt2_medium", "gpt2_large",
                       "gpt2_xl", "gpt2_pytorch", "gpt1", "gpt2", "gpt3", "fair_wmt19", "fair_wmt20"]:
                gt = "fake"
            else:
                print(f"  Unknown label: {gt}, skipping")
                continue

            # Run detection
            result = detector.analyze_text(text)
            # Text detector returns: label (human_written/ai_generated/suspicious), prediction (HUMAN_WRITTEN/AI_GENERATED/SUSPICIOUS), authenticity_score
            label = result.get("label", "").lower()
            pred = result.get("prediction", "").upper()
            authenticity_score = result.get("authenticity_score", 0.5)
            conf = result.get("confidence", 0)

            # Determine prediction from label field (most reliable)
            if label == "human_written":
                pred_label = "real"
            elif label == "ai_generated":
                pred_label = "fake"
            elif label == "suspicious":
                # Suspicious leans toward AI/fake but with lower confidence
                pred_label = "fake" if authenticity_score < 0.5 else "uncertain"
            elif "HUMAN" in pred:
                pred_label = "real"
            elif "AI" in pred:
                pred_label = "fake"
            elif "SUSPICIOUS" in pred:
                pred_label = "fake" if authenticity_score < 0.5 else "uncertain"
            elif authenticity_score > 0.5:
                pred_label = "real"
            elif authenticity_score < 0.5:
                pred_label = "fake"
            else:
                pred_label = "uncertain"

            results["predictions"].append({
                "ground_truth": gt,
                "prediction": pred_label,
                "confidence": conf,
                "correct": pred_label == gt
            })

            if gt == "real":
                results["total_real"] += 1
                if pred_label == "real":
                    results["real_correct"] += 1
            else:
                results["total_fake"] += 1
                if pred_label == "fake":
                    results["fake_correct"] += 1

        except Exception as e:
            print(f"Error on sample: {e}")
            continue

    # Calculate metrics
    total = results["total_real"] + results["total_fake"]
    if total > 0:
        results["accuracy"] = (results["real_correct"] + results["fake_correct"]) / total
        results["real_accuracy"] = results["real_correct"] / results["total_real"] if results["total_real"] > 0 else 0
        results["fake_accuracy"] = results["fake_correct"] / results["total_fake"] if results["total_fake"] > 0 else 0

    return results

def evaluate_audio(samples, detector):
    """Evaluate audio detector on real dataset."""
    results = {"real_correct": 0, "fake_correct": 0, "total_real": 0, "total_fake": 0, "predictions": []}

    for sample in tqdm(samples, desc="Evaluating audio"):
        try:
            audio_path = sample.get("audio_path")
            if not audio_path or not os.path.exists(audio_path):
                continue

            # Load audio
            import librosa
            audio, sr = librosa.load(audio_path, sr=16000)

            # Get ground truth
            gt = sample.get("label", sample.get("class", "")).lower()
            if gt in ["bonafide", "0", "real"]:
                gt = "real"
            elif gt in ["spoof", "1", "fake"]:
                gt = "fake"
            else:
                continue

            # Run detection
            result = detector.detect(audio, sample_rate=sr)
            pred = result.get("prediction", "").upper()
            conf = result.get("confidence", 0)

            if pred == "REAL":
                pred_label = "real"
            elif pred == "FAKE":
                pred_label = "fake"
            else:
                pred_label = "uncertain"

            results["predictions"].append({
                "ground_truth": gt,
                "prediction": pred_label,
                "confidence": conf,
                "correct": pred_label == gt
            })

            if gt == "real":
                results["total_real"] += 1
                if pred_label == "real":
                    results["real_correct"] += 1
            else:
                results["total_fake"] += 1
                if pred_label == "fake":
                    results["fake_correct"] += 1

        except Exception as e:
            print(f"Error on sample: {e}")
            continue

    # Calculate metrics
    total = results["total_real"] + results["total_fake"]
    if total > 0:
        results["accuracy"] = (results["real_correct"] + results["fake_correct"]) / total
        results["real_accuracy"] = results["real_correct"] / results["total_real"] if results["total_real"] > 0 else 0
        results["fake_accuracy"] = results["fake_correct"] / results["total_fake"] if results["total_fake"] > 0 else 0

    return results

def evaluate_video(samples, detector):
    """Evaluate video detector on real dataset."""
    results = {"real_correct": 0, "fake_correct": 0, "total_real": 0, "total_fake": 0, "predictions": []}

    for sample in tqdm(samples, desc="Evaluating video"):
        try:
            video_path = sample.get("video_path")
            if not video_path or not os.path.exists(video_path):
                continue

            # Get ground truth
            gt = sample.get("label", sample.get("class", "")).lower()
            if gt in ["0", "real"]:
                gt = "real"
            elif gt in ["1", "fake"]:
                gt = "fake"
            else:
                continue

            # Run detection
            result = detector.detect(video_path)
            pred = result.get("prediction", "").upper()
            conf = result.get("confidence", 0)

            if pred == "REAL":
                pred_label = "real"
            elif pred == "FAKE":
                pred_label = "fake"
            else:
                pred_label = "uncertain"

            results["predictions"].append({
                "ground_truth": gt,
                "prediction": pred_label,
                "confidence": conf,
                "correct": pred_label == gt
            })

            if gt == "real":
                results["total_real"] += 1
                if pred_label == "real":
                    results["real_correct"] += 1
            else:
                results["total_fake"] += 1
                if pred_label == "fake":
                    results["fake_correct"] += 1

        except Exception as e:
            print(f"Error on sample: {e}")
            continue

    # Calculate metrics
    total = results["total_real"] + results["total_fake"]
    if total > 0:
        results["accuracy"] = (results["real_correct"] + results["fake_correct"]) / total
        results["real_accuracy"] = results["real_correct"] / results["total_real"] if results["total_real"] > 0 else 0
        results["fake_accuracy"] = results["fake_correct"] / results["total_fake"] if results["total_fake"] > 0 else 0

    return results

def print_results(modality, results):
    """Print evaluation results."""
    print(f"\n{'='*60}")
    print(f"{modality.upper()} DETECTOR ACCURACY")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {results.get('accuracy', 0):.2%}")
    print(f"Real Accuracy:    {results.get('real_accuracy', 0):.2%} ({results.get('real_correct', 0)}/{results.get('total_real', 0)})")
    print(f"Fake Accuracy:    {results.get('fake_accuracy', 0):.2%} ({results.get('fake_correct', 0)}/{results.get('total_fake', 0)})")
    print(f"Total Samples:    {results.get('total_real', 0) + results.get('total_fake', 0)}")

    # Confusion matrix
    preds = results.get("predictions", [])
    if preds:
        cm = defaultdict(lambda: defaultdict(int))
        for p in preds:
            cm[p["ground_truth"]][p["prediction"]] += 1
        print(f"\nConfusion Matrix:")
        print(f"                 Pred Real  Pred Fake  Pred Uncertain")
        for gt in ["real", "fake"]:
            row = f"  GT {gt:5s}  "
            for pred in ["real", "fake", "uncertain"]:
                row += f"  {cm[gt][pred]:8d}  "
            print(row)

def main():
    print("="*70)
    print("REAL BENCHMARK ACCURACY TESTING")
    print("="*70)

    # Initialize SentinelAgent (loads all detectors)
    print("\nInitializing detectors...")
    agent = SentinelAgent()
    agent.initialize_detectors()
    print("✅ All detectors initialized")

    # Get individual detectors
    image_detector = agent.image_detector
    text_detector = agent.text_nlp_detector
    audio_detector = agent.audio_detector
    video_detector = agent.video_detector

    all_results = {}

    # Test Image
    print("\n" + "="*70)
    print("TESTING IMAGE DETECTOR")
    print("="*70)

    for ds_name in ["whab_deepfake"]:
        ds_dir = DATASETS_DIR / ds_name
        if ds_dir.exists():
            print(f"\nLoading {ds_name}...")
            samples = load_image_dataset(ds_dir)
            print(f"Loaded {len(samples)} samples")

            if samples:
                results = evaluate_image(samples[:100], image_detector)  # Limit for speed
                print_results("Image", results)
                all_results[f"image_{ds_name}"] = results

    # Test Text
    print("\n" + "="*70)
    print("TESTING TEXT DETECTOR")
    print("="*70)

    for ds_name in ["turingbench"]:
        ds_dir = DATASETS_DIR / ds_name
        if ds_dir.exists():
            print(f"\nLoading {ds_name}...")
            samples = load_text_dataset(ds_dir)
            print(f"Loaded {len(samples)} samples")

            if samples:
                results = evaluate_text(samples[:100], text_detector)
                print_results("Text", results)
                all_results[f"text_{ds_name}"] = results

    # Test Audio (if available)
    print("\n" + "="*70)
    print("TESTING AUDIO DETECTOR")
    print("="*70)
    # Skip audio for now due to torchcodec issues on Windows

    # Test Video (if available)
    print("\n" + "="*70)
    print("TESTING VIDEO DETECTOR")
    print("="*70)
    # Skip video for now

    # Summary
    print("\n" + "="*70)
    print("FINAL ACCURACY SUMMARY")
    print("="*70)

    for modality, results in all_results.items():
        acc = results.get('accuracy', 0)
        real_acc = results.get('real_accuracy', 0)
        fake_acc = results.get('fake_accuracy', 0)
        print(f"{modality:30s} | Acc: {acc:.2%} | Real: {real_acc:.2%} | Fake: {fake_acc:.2%}")

    # Save results
    output_file = DATASETS_DIR / "accuracy_results.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {output_file}")

if __name__ == "__main__":
    main()