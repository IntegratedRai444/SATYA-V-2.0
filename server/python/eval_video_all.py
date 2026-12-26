"""Evaluate VideoDetector across all method dirs."""
import os, sys, glob, json
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
VID = os.path.join(BASE, 'video_fp')
ADVFF = os.path.join(BASE, 'advff', 'reliablefs', 'adv_ff', 'ff_reliablefs')

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from detectors.video_detector import VideoDetector
    det = VideoDetector()
    groups = {
        'real': sorted(glob.glob(os.path.join(VID, 'real', '*.mp4'))),
        'insightface': sorted(glob.glob(os.path.join(VID, 'fake', '*.mp4'))),
        'liveportrait': sorted(glob.glob(os.path.join(VID, 'fake2', '*.mp4'))),
        'reliablefs': sorted(glob.glob(os.path.join(ADVFF, '*.mp4')))[:25],
    }
    res = {}
    for name, files in groups.items():
        gt = 0 if name == 'real' else 1
        fps = {}
        for i, f in enumerate(files):
            r = det.detect(f)
            d = r.get('details', {})
            fp = d.get('mean_fake_probability', d.get('fake_probability', 0.5))
            fps[os.path.basename(f)] = round(float(fp), 4)
            print(f'{name} {i+1}/{len(files)} fp={fp:.3f}', flush=True)
        acc05 = sum(1 for v in fps.values() if (v >= 0.5) == (gt == 1)) / len(fps)
        res[name] = {'n': len(fps), 'acc@0.5': round(acc05, 4),
                     'mean_fp': round(float(np.mean(list(fps.values()))), 4), 'fps': fps}
    path = os.path.join(BASE, 'video_multi_results.json')
    json.dump(res, open(path, 'w'), indent=1)
    for k, v in res.items():
        print(k, v['acc@0.5'], v['mean_fp'])
    print('saved', path)

if __name__ == '__main__':
    main()
