"""Extract 3 frames (25%,50%,75%) from every eval video into image_multi/."""
import cv2, glob, os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
DST = os.path.join(BASE, 'image_multi')
SOURCES = {
    'real': os.path.join(BASE, 'video_fp', 'real'),
    'insightface': os.path.join(BASE, 'video_fp', 'fake'),
    'liveportrait': os.path.join(BASE, 'video_fp', 'fake2'),
    'reliablefs': os.path.join(BASE, 'advff', 'reliablefs', 'adv_ff', 'ff_reliablefs'),
}
FRACS = [0.1, 0.3, 0.5, 0.7, 0.9]

for cls, src in SOURCES.items():
    outdir = os.path.join(DST, cls)
    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, '*.mp4')))[:100]
    n_done = 0
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        v = cv2.VideoCapture(f)
        n = int(v.get(7))
        if n <= 0:
            v.release(); continue
        for j, fr_ in enumerate(FRACS):
            out = os.path.join(outdir, f'{stem}_f{j}.jpg')
            if os.path.exists(out):
                continue
            v.set(1, int(n * fr_))
            ok, frame = v.read()
            if ok:
                cv2.imwrite(out, frame)
                n_done += 1
        v.release()
    print(cls, len(glob.glob(os.path.join(outdir, '*.jpg'))), 'frames')
