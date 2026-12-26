"""Evaluate reconstructed R3D video model on real-world eval clips."""
import os, sys, glob, random
import cv2
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from test_r3d import R3DVideoNet

ROOT = '/mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp'
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
T = 16

def load_clip(path, T=T):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(0, max(n - 1, 0), T).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        f = cv2.resize(f, (112, 112)).astype(np.float32) / 255.0
        f = (f - MEAN) / STD
        frames.append(f)
    cap.release()
    if len(frames) < T // 2:
        return None
    while len(frames) < T:
        frames.append(frames[-1])
    # (T,H,W,C) -> (C,T,H,W)
    return torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).unsqueeze(0)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = R3DVideoNet().to(dev).eval()
    sd = torch.load('/mnt/e/SATYA-V-2.0/models/video/model.pth',
                    map_location='cpu', weights_only=False)
    m.load_state_dict(sd)

    groups = {
        'real':     glob.glob(f'{ROOT}/video_fp/real/*.mp4'),
        'inswap':   glob.glob(f'{ROOT}/video_fp/fake/*.mp4'),
        'liveport': glob.glob(f'{ROOT}/video_fp/fake2/*.mp4'),
        'rw_real':  glob.glob(f'{ROOT}/video/real_*.mp4'),
        'rw_fake':  glob.glob(f'{ROOT}/video/fake_*.mp4'),
    }

    for name, paths in groups.items():
        paths = paths[:40]
        probs, labels = [], []
        for p in paths:
            x = load_clip(p)
            if x is None:
                continue
            with torch.no_grad():
                logits = m(x.to(dev))
                pr = torch.softmax(logits, 1)[0]
            probs.append(pr[1].item())   # assume class1=fake; check both below
            labels.append(0 if name == 'real' else 1)
        if not probs:
            print(f'{name}: no videos found ({len(paths)} paths)')
            continue
        probs = np.array(probs)
        print(f'{name:10s} n={len(probs):3d} mean_p1={probs.mean():.3f} '
              f'min={probs.min():.3f} max={probs.max():.3f}')

if __name__ == '__main__':
    main()
