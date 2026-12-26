"""Extract middle frames from advff videos -> datasets/eval_tmp/image_advff/<method>/
for image-model retraining. 2 frames per video, capped per method."""
import os, sys, glob, random
import cv2
import numpy as np

ADVFF = '/mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp/advff_all/adv_ff'
OUT = '/mnt/e/SATYA-V-2.0/server/python/datasets/eval_tmp/image_advff'
PER_METHOD = int(os.getenv('PER_METHOD', '200'))
FRAMES_PER_VIDEO = 2

os.makedirs(OUT, exist_ok=True)
for method in ('inswap', 'simswap', 'ff_mcnet', 'ff_reliablefs'):
    d = os.path.join(ADVFF, method)
    od = os.path.join(OUT, method)
    os.makedirs(od, exist_ok=True)
    files = sorted(glob.glob(os.path.join(d, '*.mp4')))
    random.Random(7).shuffle(files)
    files = files[:PER_METHOD]
    n_done = 0
    for i, p in enumerate(files):
        cap = cv2.VideoCapture(p)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if nf < 10:
            cap.release(); continue
        for j, frac in enumerate((0.35, 0.65)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(nf * frac))
            ok, f = cap.read()
            if ok:
                cv2.imwrite(os.path.join(od, f'{os.path.basename(p)[:-4]}_{j}.jpg'), f)
                n_done += 1
        cap.release()
        if (i + 1) % 50 == 0:
            print(f'{method}: {i+1}/{len(files)}', flush=True)
    print(f'{method}: wrote {n_done} frames', flush=True)
print('DONE')
