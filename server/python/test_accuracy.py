#!/usr/bin/env python3
"""
Unified Benchmark Accuracy Evaluator for SatyaAI Detectors.
Evaluates Image (Kaggle Test + Whab), Text (TuringBench), Audio (if files exist),
and Video (if files exist), reporting accuracy, balanced accuracy, F1, and ROC-AUC.
"""

import argparse
import json
import os
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from sentinel_agent import SentinelAgent

DATASETS_DIR = Path(__file__).parent / "datasets"


def compute_metrics(y_true, y_pred, y_prob_fake):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    real_acc = float(cm[0, 0] / max(1, cm[0].sum()))
    fake_acc = float(cm[1, 1] / max(1, cm[1].sum()))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(y_true, y_prob_fake)) if len(set(y_true)) > 1 else None
    return {
        "total_samples": len(y_true),
        "total_real": int(cm[0].sum()),
        "total_fake": int(cm[1].sum()),
        "real_correct": int(cm[0, 0]),
        "fake_correct": int(cm[1, 1]),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(0.5 * (real_acc + fake_acc), 4),
        "real_accuracy": round(real_acc, 4),
        "fake_accuracy": round(fake_acc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_kaggle_images(detector, max_per_class: int = 100, seed: int = 42):
    test_dir = DATASETS_DIR / "kaggle_deepfake_real" / "Dataset" / "Test"
    if not test_dir.exists():
        return {"status": "skipped", "reason": "kaggle_deepfake_real/Dataset/Test not found"}

    rng = random.Random(seed)
    real_files = sorted((test_dir / "Real").glob("*.jpg"))
    fake_files = sorted((test_dir / "Fake").glob("*.jpg"))
    rng.shuffle(real_files)
    rng.shuffle(fake_files)

    samples = [(p, 0) for p in real_files[:max_per_class]] + [(p, 1) for p in fake_files[:max_per_class]]
    rng.shuffle(samples)

    y_true, y_pred, y_prob = [], [], []
    for p, gt in tqdm(samples, desc="Image (Kaggle Test)"):
        img = np.array(Image.open(p).convert("RGB"))
        res = detector.analyze(img, detect_faces=False, analyze_forensics=False)
        auth = str(res.get("authenticity", "")).upper()
        ml_det = res.get("ml_analysis", {}).get("details", {})
        fake_p = ml_det.get("fake_probability")
        if fake_p is None:
            conf = float(res.get("confidence", 0.5))
            fake_p = conf if auth == "FAKE" else (1.0 - conf if auth == "REAL" else 0.5)
        y_true.append(gt)
        y_prob.append(float(fake_p))
        y_pred.append(1 if (auth == "FAKE" or (auth not in ("REAL", "FAKE") and fake_p >= 0.5)) else 0)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["status"] = "completed"
    metrics["dataset"] = "kaggle_deepfake_real/Test"
    return metrics


def evaluate_text_turingbench(detector, max_samples: int = 500):
    tb_dir = DATASETS_DIR / "turingbench"
    if not tb_dir.exists():
        return {"status": "skipped", "reason": "turingbench not found"}

    samples = []
    for meta_file in sorted(tb_dir.glob("sample_*/meta.json"))[:max_samples]:
        with open(meta_file, encoding="utf-8", errors="replace") as f:
            meta = json.load(f)
        text = meta.get("Generation", meta.get("text", ""))
        lbl = str(meta.get("label", "")).lower()
        if not text or not lbl:
            continue
        gt = 0 if lbl == "human" else 1
        samples.append((text, gt, lbl))

    if not samples:
        return {"status": "skipped", "reason": "no valid samples in turingbench"}

    y_true, y_pred, y_prob = [], [], []
    for text, gt, _ in tqdm(samples, desc="Text (TuringBench)"):
        res = detector.detect(text)
        label = str(res.get("label", "")).lower()
        auth_score = float(res.get("authenticity_score", 0.5))  # higher = more human
        ai_prob = 1.0 - auth_score
        pred = 1 if (label == "ai_generated" or (label != "human_written" and ai_prob >= 0.5)) else 0
        y_true.append(gt)
        y_pred.append(pred)
        y_prob.append(ai_prob)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["status"] = "completed"
    metrics["dataset"] = "turingbench"
    return metrics


def evaluate_audio_if_present(detector, max_samples: int = 100):
    audio_dirs = [DATASETS_DIR / "asvspoof2019", DATASETS_DIR / "spoof_asvspoof2015", DATASETS_DIR / "spoof_asvspoof2017"]
    samples = []
    for d in audio_dirs:
        if not d.exists():
            continue
        for mf in sorted(d.glob("sample_*/meta.json")):
            meta = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
            af = list(mf.parent.glob("audio.*"))
            if af:
                lbl = str(meta.get("label", meta.get("class", ""))).lower()
                if lbl in ("bonafide", "bona-fide", "0", "real"):
                    samples.append((str(af[0]), 0))
                elif lbl in ("spoof", "1", "fake"):
                    samples.append((str(af[0]), 1))
    if not samples:
        return {"status": "skipped", "reason": "no audio files found in datasets/asvspoof*"}

    y_true, y_pred, y_prob = [], [], []
    for path, gt in tqdm(samples[:max_samples], desc="Audio"):
        res = detector.detect(path)
        pred_str = str(res.get("prediction", "")).upper()
        mean_fp = float(res.get("details", {}).get("mean_fake_probability", 0.5))
        pred = 1 if pred_str == "FAKE" else (0 if pred_str == "REAL" else (1 if mean_fp >= 0.5 else 0))
        y_true.append(gt)
        y_pred.append(pred)
        y_prob.append(mean_fp)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["status"] = "completed"
    return metrics


def evaluate_video_if_present(detector, max_samples: int = 50):
    ff_dir = DATASETS_DIR / "faceforensics"
    samples = []
    if ff_dir.exists():
        for mf in sorted(ff_dir.glob("sample_*/meta.json")):
            meta = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
            vf = list(mf.parent.glob("video.*"))
            if vf:
                lbl = str(meta.get("label", meta.get("class", ""))).lower()
                if lbl in ("0", "real"):
                    samples.append((str(vf[0]), 0))
                elif lbl in ("1", "fake"):
                    samples.append((str(vf[0]), 1))
    if not samples:
        return {"status": "skipped", "reason": "no video files found in datasets/faceforensics"}

    y_true, y_pred, y_prob = [], [], []
    for path, gt in tqdm(samples[:max_samples], desc="Video"):
        res = detector.detect(path)
        pred_str = str(res.get("prediction", "")).upper()
        mean_fp = float(res.get("details", {}).get("mean_fake_probability", 0.5))
        pred = 1 if pred_str == "FAKE" else (0 if pred_str == "REAL" else (1 if mean_fp >= 0.5 else 0))
        y_true.append(gt)
        y_pred.append(pred)
        y_prob.append(mean_fp)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["status"] = "completed"
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark SatyaAI detectors")
    parser.add_argument("--image-per-class", type=int, default=100)
    parser.add_argument("--text-max", type=int, default=500)
    parser.add_argument("--offline", action="store_true", help="Use cached HF models only")
    args = parser.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    agent = SentinelAgent()
    agent.initialize_detectors()

    results = {
        "image_kaggle": evaluate_kaggle_images(agent.image_detector, max_per_class=args.image_per_class),
        "text_turingbench": evaluate_text_turingbench(agent.text_nlp_detector, max_samples=args.text_max),
        "audio": evaluate_audio_if_present(agent.audio_detector),
        "video": evaluate_video_if_present(agent.video_detector),
    }

    print("\n" + "=" * 70)
    print("BENCHMARK ACCURACY SUMMARY")
    print("=" * 70)
    for name, res in results.items():
        if res.get("status") == "completed":
            print(
                f"{name:20s} | Acc: {res['accuracy']:.2%} | BalAcc: {res['balanced_accuracy']:.2%} | "
                f"Real: {res['real_accuracy']:.2%} | Fake: {res['fake_accuracy']:.2%} | AUC: {res['roc_auc']}"
            )
        else:
            print(f"{name:20s} | SKIPPED ({res.get('reason')})")

    output_file = DATASETS_DIR / "accuracy_results.json"
    output_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to: {output_file}")


if __name__ == "__main__":
    main()
