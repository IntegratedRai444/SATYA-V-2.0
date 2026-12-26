"""Honest comparison: temporal v1 vs v2 checkpoints.

Eval sets:
  - video_fp real/fake (both models trained on these - sanity/regression)
  - advff videos NOT used in v2 training (methods beyond the 120/method cap;
    v1 never saw advff at all) - true generalization test
"""
import os, sys, glob, random
import cv2
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors.video_temporal import _build_r3d_attn

ROOT = '/mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp'
ADVFF = os.path.join(ROOT, 'advff_all', 'adv_ff')
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
T, SIZE = 16, 112

def frames_of(path, n=24):
    cap = cv2.VideoCapture(path)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
    idx = np.linspace(0, nf - 1, n).astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out

def predict(model, dev, frames):
    if len(frames) < 8:
        return None
    idxs = np.linspace(0, len(frames) - 1, T).astype(int)
    clips = []
    for i in idxs:
        f = cv2.resize(frames[i], (SIZE, SIZE)).astype(np.float32) / 255.0
        clips.append((f - MEAN) / STD)
    while len(clips) < T:
        clips.append(clips[-1])
    x = torch.from_numpy(np.stack(clips)).permute(3, 0, 1, 2).unsqueeze(0).to(dev)
    with torch.no_grad():
        return torch.softmax(model(x), 1)[0, 1].item()

@torch.no_grad()
def eval_set(model, dev, items, label):
    ps = []
    for p in items:
        r = predict(model, dev, frames_of(p))
        if r is not None:
            ps.append(r)
    ps = np.array(ps)
    if len(ps) == 0:
        print(f'  {label}: no data'); return
    # for fake sets: recall = frac p>0.5 ; for real: fp = frac p>0.5
    print(f'  {label:28s} n={len(ps):3d} mean_p_fake={ps.mean():.3f} frac>0.5={np.mean(ps>0.5):.2f}')

def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpts = {
        'v1': '/mnt/e/SATYA-V-2.0/models/video/model_trained.pth',
        'v2': '/mnt/e/SATYA-V-2.0/models/video/model_trained_v2.pth',
    }
    # unseen advff: skip first 120 alphabetical? gather() shuffled with seed 7
    # and took files[:120] after shuffle - reproduce to EXCLUDE trained ones
    trained_advff = set()
    for method in ('inswap', 'simswap', 'ff_mcnet', 'ff_reliablefs'):
        files = sorted(glob.glob(os.path.join(ADVFF, method, '*.mp4')))
        random.Random(7).shuffle(files)
        trained_advff.update(files[:120])
    unseen = []
    for method in ('inswap', 'simswap', 'ff_mcnet', 'ff_reliablefs'):
        files = sorted(glob.glob(os.path.join(ADVFF, method, '*.mp4')))
        random.Random(11).shuffle(files)
        pool = [f for f in files if f not in trained_advff]
        unseen += [(p, method) for p in pool[:60]]
    random.Random(3).shuffle(unseen)

    sets = {
        'video_fp_real': ([p for p in sorted(glob.glob(f'{ROOT}/video_fp/real/*.mp4'))[:20]], 0),
        'video_fp_fake': ([p for p in sorted(glob.glob(f'{ROOT}/video_fp/fake/*.mp4'))[:20]], 1),
        'advff_unseen':   ([p for p, m in unseen], 1),
    }
    for name, path in ckpts.items():
        if not os.path.exists(path):
            print(name, 'missing'); continue
        m = _build_r3d_attn().to(dev).eval()
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
        print(f'=== {name} ({os.path.basename(path)})')
        for sname, (paths, lbl) in sets.items():
            eval_set(m, dev, paths, f'{sname}')

if __name__ == '__main__':
    main()
