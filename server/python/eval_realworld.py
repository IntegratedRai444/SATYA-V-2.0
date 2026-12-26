"""Evaluate detectors on real-world (non-Kaggle) eval sets."""
import os, sys, glob, json, time
import numpy as np
from PIL import Image

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
IMG_DIR = os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test')
VID_DIR = os.path.join(BASE, 'video_rw')
N_IMG_PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ONLY = sys.argv[2] if len(sys.argv) > 2 else 'all'

def metrics(fps, gts):
    best = (0, 0)
    for th in np.arange(0.05, 0.96, 0.025):
        acc = sum(1 for k in fps if (fps[k] >= th) == (gts[k] == 1)) / len(fps)
        if acc > best[0]:
            best = (round(acc, 4), round(float(th), 3))
    acc05 = sum(1 for k in fps if (fps[k] >= 0.5) == (gts[k] == 1)) / len(fps)
    return {'n': len(fps), 'acc@0.5': round(acc05, 4), 'best': best}

def eval_image():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detectors.image_detector import ImageDetector
    det = ImageDetector()
    fps = {}
    for cls, gt in [('REAL', 0), ('FAKE', 1)]:
        files = sorted(glob.glob(os.path.join(IMG_DIR, cls, '*.jpg')) +
                       glob.glob(os.path.join(IMG_DIR, cls, '*.png')))[:N_IMG_PER_CLASS]
        for i, f in enumerate(files):
            img = np.array(Image.open(f).convert('RGB'))
            r = det.analyze(img, detect_faces=False, analyze_forensics=False)
            ml = r.get('ml_analysis', {})
            det_d = ml.get('details', {})
            fp = det_d.get('fake_probability')
            if fp is None:
                fp = 0.5 if str(r.get('authenticity', '')).upper() == 'FAKE' else 0.1
            fps[f'{cls}/{os.path.basename(f)}'] = round(float(fp), 4)
            if (i + 1) % 20 == 0:
                print(f'image {cls} {i+1}/{len(files)}', flush=True)
    gts = {k: (1 if k.startswith('FAKE') else 0) for k in fps}
    return {'image_rw_djramirezp': {**metrics(fps, gts), 'fps': fps}}

def eval_video():
    from detectors.video_detector import VideoDetector
    det = VideoDetector()
    fps = {}
    for cls in ['real', 'fake']:
        files = sorted(glob.glob(os.path.join(VID_DIR, cls, '*.mp4')))
        for i, f in enumerate(files):
            r = det.detect(f)
            fp = r.get('details', {}).get('mean_fake_probability', 0.5)
            fps[f'{cls}/{os.path.basename(f)}'] = round(float(fp), 4)
            print(f'video {cls} {i+1}/{len(files)} {os.path.basename(f)} fp={fp:.3f}', flush=True)
    gts = {k: (1 if k.startswith('fake') else 0) for k in fps}
    return {'video_rw_tonystark': {**metrics(fps, gts), 'fps': fps}}

def main():
    out = {}
    if ONLY in ('all', 'image'):
        out.update(eval_image())
    if ONLY in ('all', 'video'):
        out.update(eval_video())
    path = os.path.join(BASE, 'realworld_results.json')
    json.dump(out, open(path, 'w'), indent=1)
    for k, v in out.items():
        print(k, 'acc@0.5=', v['acc@0.5'], 'best=', v['best'])
    print('saved', path)

if __name__ == '__main__':
    main()
