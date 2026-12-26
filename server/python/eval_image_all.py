"""Evaluate ImageDetector across all FakePartsSample/adv_ff method dirs."""
import os, sys, glob, json
import numpy as np
from PIL import Image

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
IMG = os.path.join(BASE, 'image_fp')
ADVFF = os.path.join(BASE, 'advff', 'reliablefs', 'adv_ff', 'ff_reliablefs')

def metrics(fps, gts):
    best = (0, 0)
    for th in np.arange(0.05, 0.96, 0.025):
        acc = sum(1 for k in fps if (fps[k] >= th) == (gts[k] == 1)) / len(fps)
        if acc > best[0]:
            best = (round(acc, 4), round(float(th), 3))
    acc05 = sum(1 for k in fps if (fps[k] >= 0.5) == (gts[k] == 1)) / len(fps)
    return {'n': len(fps), 'acc@0.5': round(acc05, 4), 'best': best}

def score(det, path):
    img = np.array(Image.open(path).convert('RGB'))
    r = det.analyze(img, detect_faces=False, analyze_forensics=False)
    ml = r.get('ml_analysis', {})
    fp = ml.get('details', {}).get('fake_probability')
    if fp is None:
        fp = 0.5 if str(r.get('authenticity', '')).upper() == 'FAKE' else 0.1
    return round(float(fp), 4)

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detectors.image_detector import ImageDetector
    det = ImageDetector()
    groups = {}
    groups['real'] = sorted(glob.glob(os.path.join(IMG, 'REAL', '*.jpg')))
    for d in ['fake', 'fake2']:
        groups[d] = sorted(glob.glob(os.path.join(IMG, d, '*.jpg')))
    groups['reliablefs'] = sorted(glob.glob(os.path.join(ADVFF, '*.mp4')))[:40]

    res = {}
    real_fps = {}
    for i, f in enumerate(groups['real']):
        real_fps[f] = score(det, f)
        if (i+1) % 10 == 0: print(f'real {i+1}/{len(groups["real"])}', flush=True)

    for name, files in groups.items():
        if name == 'real':
            continue
        if name == 'reliablefs':
            # extract middle frame on the fly
            import cv2, tempfile
            fps_d = {}
            for i, vf in enumerate(files):
                v = cv2.VideoCapture(vf)
                n = int(v.get(7)); v.set(1, max(0, n//2))
                ok, fr = v.read(); v.release()
                if not ok: continue
                tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False).name
                cv2.imwrite(tmp, fr)
                fps_d[os.path.basename(vf)] = score(det, tmp)
                os.unlink(tmp)
                print(f'{name} {i+1}/{len(files)}', flush=True)
        else:
            fps_d = {os.path.basename(f): score(det, f) for f in files}
        gts = {k: 1 for k in fps_d}
        m = metrics(fps_d, gts)
        # fake recall at 0.5
        recall = sum(1 for v in fps_d.values() if v >= 0.5) / len(fps_d)
        res[name] = {**m, 'fake_recall@0.5': round(recall, 4), 'mean_fp': round(float(np.mean(list(fps_d.values()))), 4)}

    gts_real = {k: 0 for k in real_fps}
    m_real = metrics(real_fps, gts_real)
    fp_rate = sum(1 for v in real_fps.values() if v >= 0.5) / len(real_fps)
    res['real'] = {**m_real, 'fp_rate@0.5': round(fp_rate, 4), 'mean_fp': round(float(np.mean(list(real_fps.values()))), 4)}

    out = {'image_multi_method': res, 'real_fps': real_fps}
    path = os.path.join(BASE, 'image_multi_results.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    print('saved', path)

if __name__ == '__main__':
    main()
