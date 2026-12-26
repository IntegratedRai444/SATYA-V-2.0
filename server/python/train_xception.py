"""Fine-tune the Xception deepfake detector (models/xception/model.pth).

Trains the architecture reconstructed in detectors/xception_detector.py on
the Kaggle Deepfake-and-Real-Images subset, overwriting the untrained
checkpoint with models/xception/model_trained.pth (state_dict container),
which detectors/xception_detector.py auto-enables when present and trained.

Usage:
  python train_xception.py [--epochs 4] [--max-samples 400] [--img-size 160] [--batch-size 16]
"""
import os, sys, json, time, random, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors.xception_detector import XceptionDeepfake, XCEPTION_MEAN, XCEPTION_STD

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, 'datasets', 'kaggle_deepfake_real', 'Dataset')
OUT = os.path.join(os.path.dirname(HERE), '..', '..', 'models', 'xception', 'model_trained.pth')
RESULTS = os.path.join(HERE, 'datasets', 'eval_tmp', 'xception_train_results.json')
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


class KaggleDS(Dataset):
    def __init__(self, split, transform, max_samples=None, seed=42):
        self.samples = []
        self.transform = transform
        base = Path(ROOT) / split
        for lbl, cls in ((0, 'Real'), (1, 'Fake')):
            d = base / cls
            files = sorted([p for p in d.rglob('*') if p.suffix.lower() in IMG_EXTS]) if d.exists() else []
            rng = random.Random(seed)
            rng.shuffle(files)
            if max_samples:
                files = files[:max_samples]
            self.samples += [(str(p), lbl) for p in files]
        rng = random.Random(seed + 1)
        rng.shuffle(self.samples)
        print(f'{split}: {len(self.samples)} samples', flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, lbl = self.samples[i]
        img = Image.open(p).convert('RGB')
        return self.transform(img), lbl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--max-samples', type=int, default=400)
    ap.add_argument('--img-size', type=int, default=160)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    dev = torch.device(args.device)
    print(f'device={dev} epochs={args.epochs} max/class={args.max_samples} img={args.img_size}', flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.15, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(XCEPTION_MEAN, XCEPTION_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(XCEPTION_MEAN, XCEPTION_STD),
    ])

    train_ds = KaggleDS('Train', train_tf, args.max_samples)
    val_ds = KaggleDS('Validation', val_tf, max(100, args.max_samples // 4), seed=7)
    dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    vl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = XceptionDeepfake(num_classes=2).to(dev)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = -1.0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time(); tot = 0; correct = 0; n = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            tot += loss.item()
            correct += (logits.argmax(1) == y).sum().item(); n += y.size(0)
        sched.step()
        acc = correct / max(n, 1)

        # validation
        model.eval()
        vp, vlb = [], []
        with torch.no_grad():
            for x, y in vl:
                p = torch.softmax(model(x.to(dev)), 1)[:, 1]
                vp += p.cpu().tolist(); vlb += y.tolist()
        vp = np.array(vp); vlb = np.array(vlb)
        pred = (vp > 0.5).astype(int)
        vacc = float((pred == vlb).mean())
        print(f'ep{ep+1:02d} train_loss={tot/max(len(dl),1):.4f} train_acc={acc:.3f} '
              f'val_acc={vacc:.3f} ({time.time()-t0:.0f}s)', flush=True)
        if vacc > best:
            best = vacc
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({'state_dict': model.state_dict(),
                        'arch': 'xception_deepfake', 'num_classes': 2,
                        'val_acc': best, 'epochs': ep + 1}, args.out)
            print(f'  -> saved best val_acc={best:.3f} to {args.out}', flush=True)

    res = {'arch': 'xception', 'val_acc': best, 'epochs': args.epochs,
           'train_samples': len(train_ds), 'val_samples': len(val_ds)}
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, 'w') as f:
        json.dump(res, f, indent=2)
    print('FINAL', res, flush=True)


if __name__ == '__main__':
    main()
