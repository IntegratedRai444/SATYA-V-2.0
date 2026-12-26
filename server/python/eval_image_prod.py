"""Production-pipeline image eval: ViT v3 + ConvNeXt v2 ensemble.
Per-source accuracy on every eval dir incl. unseen simswap."""
import os, sys, glob, json, random
import numpy as np
from PIL import Image

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
KAGGLE = os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset')

def collect():
    sets = {}
    def add(name, pattern, label, cap=150):
        files = sorted(glob.glob(pattern))
        files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.Random(5).shuffle(files)
        sets[name] = (files[:cap], label)
    add('kaggle_test_real', f'{KAGGLE}/Test/Real/*', 0)
    add('kaggle_test_fake', f'{KAGGLE}/Test/Fake/*', 1)
    for m in ('real', 'insightface', 'liveportrait', 'reliablefs'):
        add(f'image_multi_{m}', f'{BASE}/image_multi/{m}/*', 0 if m == 'real' else 1)
    for m in ('inswap', 'simswap', 'ff_mcnet', 'ff_reliablefs'):
        add(f'advff_{m}', f'{BASE}/image_advff/{m}/*', 1)
    add('djramirezp_real', f'{BASE}/image_rw/raw2/face_classification_dataset/test/REAL/*', 0)
    add('djramirezp_fake', f'{BASE}/image_rw/raw2/face_classification_dataset/test/FAKE/*', 1)
    return sets

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detectors.image_detector import ensemble_inference_with_tta
    sets = collect()
    out = {}
    for name, (files, label) in sets.items():
        if not files:
            print(f'{name}: EMPTY'); continue
        probs, preds = [], []
        for f in files:
            try:
                img = np.array(Image.open(f).convert('RGB'))
                r = ensemble_inference_with_tta(img)
                d = r.get('details', {})
                fp = d.get('fake_probability')
                if fp is None:
                    fp = 0.9 if r.get('prediction') == 'likely_fake' else 0.1
                probs.append(float(fp))
                preds.append(1 if fp >= 0.5 else 0)
            except Exception as e:
                probs.append(0.5); preds.append(0)
        probs, preds = np.array(probs), np.array(preds)
        labels = np.full(len(probs), label)
        acc = float((preds == labels).mean())
        # for fake sets also report mean p_fake; real sets mean p_fake (should be low)
        out[name] = {'n': len(probs), 'label': label, 'acc@0.5': round(acc, 4),
                     'mean_p_fake': round(float(probs.mean()), 4)}
        print(f'{name:22s} n={len(probs):3d} label={"REAL" if label==0 else "FAKE":4s} '
              f'acc={acc:.3f} mean_p_fake={probs.mean():.3f}', flush=True)
    with open(f'{BASE}/image_prod_results.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print('saved image_prod_results.json')

if __name__ == '__main__':
    main()
