import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
from detectors.video_temporal import get_temporal_model

m = get_temporal_model()
assert m.load()
ROOT = 'datasets/eval_tmp'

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

for name, pat in [('real', f'{ROOT}/video_fp/real/*.mp4'),
                  ('inswap', f'{ROOT}/video_fp/fake/*.mp4'),
                  ('liveport', f'{ROOT}/video_fp/fake2/*.mp4')]:
    ps = []
    for p in sorted(glob.glob(pat))[:15]:
        r = m.predict_clip(frames_of(p))
        ps.append(r['p_fake'] if r else None)
    ps = [x for x in ps if x is not None]
    print(f'{name:9s} n={len(ps)} mean_p_fake={np.mean(ps):.3f} '
          f'>0.5 frac={np.mean([x > 0.5 for x in ps]):.2f}')
