"""Train the R3D-18+temporal-attention video model.

v2: pre-extracts clips once to WSL-native cache (~/satya_clips) because
/mnt/e video decode is the bottleneck. Then epochs run on cached tensors.

Data: datasets/eval_tmp/video_fp/{real,fake,fake2} + video/{real_*,fake_*}
Split BY VIDEO. Saves best-by-val-acc to models/video/model_trained.pth.
"""
import os, sys, glob, random, json, time, hashlib, argparse
import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from detectors.video_temporal import (_build_r3d_attn, _build_c3d_attn, _build_lstm,
                                      _frames_to_lstm_features)

ROOT = os.getenv('SATYA_DATA_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp'))
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.join(HERE, '..', '..')
CACHE = os.path.expanduser('~/satya_clips')
CACHE_LSTM = os.path.expanduser('~/satya_lstm_feats')
ARCH_CKPT = {'r3d': 'model_trained.pth', 'c3d': 'temporal_3dcnn.pth', 'lstm': 'temporal_lstm.pth'}
OUT = os.getenv('OUT_CKPT', os.path.join(REPO_ROOT, 'models', 'video', ARCH_CKPT['r3d']))
RESULTS = os.path.join(ROOT, 'temporal_train_results.json')
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
T, SIZE = 16, 112
CLIPS_PER_VIDEO = 6
EPOCHS = int(os.getenv('EPOCHS', '20'))
BATCH_VIDEOS = 4
SEED = 42

ADVFF = os.path.join(ROOT, 'advff_all', 'adv_ff')
ADVFF_PER_METHOD = int(os.getenv('ADVFF_PER_METHOD', '40'))


def gather():
    data = []
    for pat, lab in [
        (f'{ROOT}/video_fp/real/*.mp4', 0),
        (f'{ROOT}/video_fp/fake/*.mp4', 1),
        (f'{ROOT}/video_fp/fake2/*.mp4', 1),
        (f'{ROOT}/video/real_*.mp4', 0),
        (f'{ROOT}/video/fake_*.mp4', 1),
    ]:
        for p in sorted(glob.glob(pat)):
            data.append((p, lab))
    # advff: unseen manipulation methods (inswap/simswap/MCNet/reliablefs)
    for method in ('inswap', 'simswap', 'ff_mcnet', 'ff_reliablefs'):
        d = os.path.join(ADVFF, method)
        files = sorted(glob.glob(os.path.join(d, '*.mp4')))
        random.Random(7).shuffle(files)
        for p in files[:ADVFF_PER_METHOD]:
            data.append((p, 1))
    random.Random(SEED).shuffle(data)
    n_val = max(1, int(len(data) * 0.2))
    return data[n_val:], data[:n_val]


def clip_path_for(video_path):
    h = hashlib.md5(video_path.encode()).hexdigest()[:16]
    return os.path.join(CACHE, h + '.npy')


def extract_clips(video_path, n_clips=CLIPS_PER_VIDEO):
    """Extract n_clips clips of T frames at SIZE -> uint8 (n,T,H,W,3)."""
    cap = cv2.VideoCapture(video_path)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or T
    span = max(1, nf - T)
    starts = np.linspace(0, span, n_clips + 2)[1:-1].astype(int) if nf > T * 2 else [max(0, nf // 2 - T // 2)] * n_clips
    clips = np.zeros((len(starts), T, SIZE, SIZE, 3), np.uint8)
    for ci, s in enumerate(starts):
        for j in range(T):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(s + j))
            ok, f = cap.read()
            if not ok:
                f = np.zeros((SIZE, SIZE, 3), np.uint8)
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            clips[ci, j] = cv2.resize(f, (SIZE, SIZE))
    cap.release()
    return clips


def build_cache(items):
    os.makedirs(CACHE, exist_ok=True)
    todo = [(p, l, clip_path_for(p)) for p, l in items
            if not os.path.exists(clip_path_for(p))]
    print(f'cache: {len(items) - len(todo)} exist, {len(todo)} to extract', flush=True)
    for i, (p, l, cp) in enumerate(todo):
        try:
            clips = extract_clips(p)
            np.save(cp, clips)
        except Exception as e:
            print(f'  extract fail {os.path.basename(p)}: {e}', flush=True)
            np.save(cp, np.zeros((CLIPS_PER_VIDEO, T, SIZE, SIZE, 3), np.uint8))
        if (i + 1) % 25 == 0:
            print(f'  extracted {i+1}/{len(todo)}', flush=True)


def load_video_clips(video_path):
    cp = clip_path_for(video_path)
    if os.path.exists(cp):
        return np.load(cp)
    return extract_clips(video_path)


# ---- LSTM feature cache (per-clip 512-d frame features) ----
def lstm_feat_path_for(video_path):
    h = hashlib.md5(video_path.encode()).hexdigest()[:16]
    return os.path.join(CACHE_LSTM, h + '.npy')


def build_lstm_cache(items):
    os.makedirs(CACHE_LSTM, exist_ok=True)
    todo = [(p, l) for p, l in items if not os.path.exists(lstm_feat_path_for(p))]
    print(f'lstm cache: {len(items) - len(todo)} exist, {len(todo)} to extract', flush=True)
    for i, (p, l) in enumerate(todo):
        try:
            clips = load_video_clips(p)  # (C,T,H,W,3)
            feats = []
            for ci in range(clips.shape[0]):
                f = _frames_to_lstm_features([fr for fr in clips[ci]])
                feats.append(f.numpy())
            np.save(lstm_feat_path_for(p), np.stack(feats))  # (C,T,512)
        except Exception as e:
            print(f'  lstm extract fail {os.path.basename(p)}: {e}', flush=True)
            np.save(lstm_feat_path_for(p), np.zeros((CLIPS_PER_VIDEO, T, 512), np.float32))
        if (i + 1) % 25 == 0:
            print(f'  lstm extracted {i+1}/{len(todo)}', flush=True)


def load_lstm_feats(video_path):
    fp = lstm_feat_path_for(video_path)
    if os.path.exists(fp):
        return np.load(fp)
    return None


def make_batch_lstm(items, train=True):
    """items: list of (path,label). Returns x (N,T,512) float, y."""
    xs, ys = [], []
    for path, label in items:
        feats = load_lstm_feats(path)  # (C,T,512)
        if feats is None:
            continue
        c = feats.shape[0]
        sel = np.random.randint(0, c, CLIPS_PER_VIDEO) if train else np.linspace(0, c - 1, CLIPS_PER_VIDEO).astype(int)
        for ci in sel:
            f = feats[ci].astype(np.float32)
            if train:
                f = f + np.random.normal(0, 0.01, f.shape).astype(np.float32)
            xs.append(torch.from_numpy(f))
            ys.append(label)
    if not xs:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return torch.stack(xs), torch.tensor(ys)


@torch.no_grad()
def evaluate_lstm(model, val_items, dev):
    model.eval()
    probs, labels = [], []
    for path, label in val_items:
        feats = load_lstm_feats(path)
        if feats is None:
            continue
        c = feats.shape[0]
        sel = np.linspace(0, c - 1, min(4, c)).astype(int)
        ps = []
        for ci in sel:
            x = torch.from_numpy(feats[ci].astype(np.float32)).unsqueeze(0).to(dev)
            ps.append(torch.softmax(model(x), 1)[0, 1].item())
        probs.append(float(np.mean(ps))); labels.append(label)
    probs, labels = np.array(probs), np.array(labels)
    pred = (probs > 0.5).astype(int)
    acc = float((pred == labels).mean())
    fp = float(((pred == 1) & (labels == 0)).sum() / max((labels == 0).sum(), 1))
    fn = float(((pred == 0) & (labels == 1)).sum() / max((labels == 1).sum(), 1))
    model.train()
    return acc, fp, fn


def make_batch(items, train=True):
    """items: list of (path,label). Returns x (N,3,T,H,W) float, y."""
    xs, ys = [], []
    for path, label in items:
        clips = load_video_clips(path)  # (C,T,H,W,3) uint8
        c = clips.shape[0]
        sel = np.random.randint(0, c, CLIPS_PER_VIDEO) if train else np.linspace(0, c - 1, CLIPS_PER_VIDEO).astype(int)
        for ci in sel:
            cl = clips[ci].astype(np.float32) / 255.0     # (T,H,W,3)
            cl = cl.transpose(3, 0, 1, 2)                # (3,T,H,W)
            if train:
                if random.random() < 0.5:
                    cl = cl[:, :, :, ::-1].copy()
                cl = cl * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05)
                np.clip(cl, 0, 1, out=cl)
            cl = (cl - MEAN[:, None, None, None]) / STD[:, None, None, None]
            xs.append(torch.from_numpy(cl))
            ys.append(label)
    return torch.stack(xs), torch.tensor(ys)


@torch.no_grad()
def evaluate(model, val_items, dev):
    model.eval()
    probs, labels = [], []
    for path, label in val_items:
        clips = load_video_clips(path)
        c = clips.shape[0]
        sel = np.linspace(0, c - 1, min(4, c)).astype(int)
        ps = []
        for ci in sel:
            cl = clips[ci].astype(np.float32) / 255.0
            cl = cl.transpose(3, 0, 1, 2)
            cl = (cl - MEAN[:, None, None, None]) / STD[:, None, None, None]
            x = torch.from_numpy(cl).unsqueeze(0).to(dev)
            ps.append(torch.softmax(model(x), 1)[0, 1].item())
        probs.append(float(np.mean(ps))); labels.append(label)
    probs, labels = np.array(probs), np.array(labels)
    pred = (probs > 0.5).astype(int)
    acc = float((pred == labels).mean())
    fp = float(((pred == 1) & (labels == 0)).sum() / max((labels == 0).sum(), 1))
    fn = float(((pred == 0) & (labels == 1)).sum() / max((labels == 1).sum(), 1))
    model.train()
    return acc, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', choices=['r3d', 'c3d', 'lstm'], default='r3d')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--batch-videos', type=int, default=BATCH_VIDEOS)
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    arch = args.arch
    out_ckpt = args.out
    epochs = args.epochs
    bv = args.batch_videos
    print(f'device={dev} arch={arch} epochs={epochs} out={out_ckpt}', flush=True)

    train_items, val_items = gather()
    print(f'train={len(train_items)} val={len(val_items)}', flush=True)

    if arch == 'lstm':
        build_lstm_cache(train_items + val_items)
        model = _build_lstm().to(dev)
        make_batch_fn = make_batch_lstm
        evaluate_fn = evaluate_lstm
    else:
        build_cache(train_items + val_items)
        builder = _build_r3d_attn if arch == 'r3d' else _build_c3d_attn
        model = builder().to(dev)
        size = 56 if arch == 'c3d' else 112
        global SIZE
        SIZE = size
        make_batch_fn = make_batch
        evaluate_fn = evaluate

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_pos = sum(l for _, l in train_items)
    n_neg = len(train_items) - n_pos
    w = torch.tensor([1.0, n_neg / max(n_pos, 1)], device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    print(f'class weights: real=1.0 fake={w[1].item():.2f} (neg={n_neg} pos={n_pos})', flush=True)

    best = -1.0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        order = train_items[:]
        random.shuffle(order)
        tot, nb = 0.0, 0
        for i in range(0, len(order), bv):
            xs, ys = make_batch_fn(order[i:i + bv], train=True)
            if xs.numel() == 0:
                continue
            xs, ys = xs.to(dev), ys.to(dev)
            loss = lossf(model(xs), ys)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        acc, fp, fn = evaluate_fn(model, val_items, dev)
        print(f'ep{ep+1:02d} loss={tot/max(nb,1):.3f} val_acc={acc:.3f} '
              f'fp={fp:.3f} fn={fn:.3f} ({time.time()-t0:.0f}s)', flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out_ckpt)
            print(f'  -> saved best={acc:.3f} to {out_ckpt}', flush=True)

    res = {'arch': arch, 'val_acc': best, 'epochs': epochs, 'train_videos': len(train_items),
           'val_videos': len(val_items), 'clips_per_video': CLIPS_PER_VIDEO}
    with open(RESULTS, 'w') as f:
        json.dump(res, f, indent=2)
    print('FINAL', res, flush=True)


if __name__ == '__main__':
    main()
