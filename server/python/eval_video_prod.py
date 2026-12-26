"""Production video eval: full VideoDetector (ViT+ConvNeXt frames + R3D temporal)
on video_fp + unseen advff_all methods."""
import os, sys, glob, json, random
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
ADVFF = os.path.join(BASE, 'advff_all', 'adv_ff')

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detectors.video_detector import VideoDetector
    det = VideoDetector()
    groups = {
        'real': sorted(glob.glob(f'{BASE}/video_fp/real/*.mp4'))[:40],
        'insightface': sorted(glob.glob(f'{BASE}/video_fp/fake/*.mp4'))[:30],
        'liveportrait': sorted(glob.glob(f'{BASE}/video_fp/fake2/*.mp4'))[:30],
    }
    for m in ('inswap', 'simswap', 'ff_mcnet', 'ff_reliablefs'):
        files = sorted(glob.glob(os.path.join(ADVFF, m, '*.mp4')))
        random.Random(9).shuffle(files)
        groups[f'advff_{m}'] = files[:30]
    res = {}
    for name, files in groups.items():
        gt = 0 if name == 'real' else 1
        probs, preds = [], []
        for i, f in enumerate(files):
            try:
                r = det.detect(f)
                d = r.get('details', {})
                fp = d.get('jitter_adjusted_fake_probability',
                            d.get('mean_fake_probability', 0.5))
                pred = 1 if str(r.get('prediction', '')).upper() == 'FAKE' else 0
                probs.append(float(fp)); preds.append(pred)
            except Exception as e:
                probs.append(0.5); preds.append(0)
            if (i + 1) % 10 == 0:
                print(f'  {name} {i+1}/{len(files)}', flush=True)
        probs, preds = np.array(probs), np.array(preds)
        labels = np.full(len(probs), gt)
        acc = float((preds == labels).mean())
        res[name] = {'n': len(probs), 'acc': round(acc, 4),
                     'mean_fake_prob': round(float(probs.mean()), 4)}
        print(f'{name:18s} n={len(probs):3d} acc={acc:.3f} mean_fp={probs.mean():.3f}', flush=True)
    with open(f'{BASE}/video_prod_results.json', 'w') as fh:
        json.dump(res, fh, indent=1)
    print('saved video_prod_results.json')

if __name__ == '__main__':
    main()
