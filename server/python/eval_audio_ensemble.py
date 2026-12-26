"""Evaluate the wired-in audio ensemble on all eval sets."""
import os, sys, glob, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors.audio_detector import AudioDetector

BASE = os.path.join(os.path.dirname(__file__), 'datasets', 'eval_tmp', 'audio')

def gt_of(path):
    n = os.path.basename(path).lower()
    # hardfake/ contains pitch- & time-shifted REAL speech -> still real (FP-robustness test)
    if n.startswith('real') or '/real_' in path.lower() or 'hardfake' in path.lower():
        return 0
    return 1  # fake/spoof/tts

def main():
    det = AudioDetector()
    results = {}
    for subset in ['asvspoof', 'tts', 'hardfake']:
        files = sorted(glob.glob(os.path.join(BASE, subset, '*.wav')))
        fps = {}
        for f in files:
            t = time.time()
            r = det.detect(f)
            dt = time.time() - t
            fp = r['details'].get('mean_fake_probability', 0.5)
            fps[os.path.basename(f)] = round(float(fp), 4)
            print(f"{subset}/{os.path.basename(f)} -> {r['prediction']} fp={fp:.3f} ({dt:.1f}s)", flush=True)
        # accuracy sweep
        gts = {k: gt_of(k) for k in fps}
        best = (0, 0)
        for th in np.arange(0.05, 0.96, 0.025):
            acc = sum(1 for k in fps if (fps[k] >= th) == (gts[k] == 1)) / len(fps)
            if acc > best[0]:
                best = (round(acc, 4), round(float(th), 3))
        acc05 = sum(1 for k in fps if (fps[k] >= 0.5) == (gts[k] == 1)) / len(fps)
        results[subset] = {'n': len(fps), 'acc@0.5': round(acc05, 4), 'best': best, 'fps': fps}
        print(f"== {subset}: acc@0.5={acc05:.1%} best={best[0]:.1%}@{best[1]} (n={len(fps)})", flush=True)
    out = os.path.join(BASE, 'ensemble_eval_results.json')
    json.dump(results, open(out, 'w'), indent=1)
    print('saved', out)

if __name__ == '__main__':
    main()
