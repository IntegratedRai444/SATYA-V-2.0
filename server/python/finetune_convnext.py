"""Fine-tune ConvNeXt-Tiny as a second, architecturally-diverse image model.

Same data/holdout design as finetune_vit.py. Saves to
models/convnext_deepfake_ft/model.pt (state_dict + eval transforms noted).
"""
import os, sys, glob, json, random, time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as tvm

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_MODELS = os.path.join(ROOT, '..', '..', 'models')
OUT_DIR = os.path.join(REPO_MODELS, 'convnext_deepfake_ft_v3')
KAGGLE = os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset')
ADVFF_IMG = os.path.join(BASE, 'image_advff')

SOURCES = [
    (os.path.join(BASE, 'image_multi', 'real'), 0, 400),
    (os.path.join(BASE, 'image_multi', 'insightface'), 1, 500),
    (os.path.join(BASE, 'image_multi', 'liveportrait'), 1, 500),
    (os.path.join(BASE, 'image_multi', 'reliablefs'), 1, 400),
    (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'REAL'), 0, 300),
    (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'FAKE'), 1, 300),  # v3: GAN faces in-train
    (os.path.join(KAGGLE, 'Train', 'Real'), 0, 2000),
    (os.path.join(KAGGLE, 'Train', 'Fake'), 1, 2000),
    # advff methods - simswap HELD OUT for honest unseen-method eval
    (os.path.join(ADVFF_IMG, 'inswap'), 1, 400),
    (os.path.join(ADVFF_IMG, 'ff_mcnet'), 1, 400),
    (os.path.join(ADVFF_IMG, 'ff_reliablefs'), 1, 400),
]
EVAL_DIRS = {
    'simswap_unseen': (os.path.join(ADVFF_IMG, 'simswap'), 1),
    'inswap_intrain': (os.path.join(ADVFF_IMG, 'inswap'), 1),
    'reliablefs': (os.path.join(BASE, 'image_multi', 'reliablefs'), 1),
    'djramirezp_fake': (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'FAKE'), 1),
    'djramirezp_real': (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'REAL'), 0),
    'kaggle_test_real': (os.path.join(KAGGLE, 'Test', 'Real'), 0),
    'kaggle_test_fake': (os.path.join(KAGGLE, 'Test', 'Fake'), 1),
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items = items; self.tf = tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, lbl = self.items[i]
        try:
            img = Image.open(p).convert('RGB')
        except Exception:
            img = Image.new('RGB', (224, 224))
        return self.tf(img), lbl


def build_items():
    items = []
    for d, lbl, cap in SOURCES:
        if cap == 0:
            continue
        files = sorted(glob.glob(os.path.join(d, '*')))
        files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.Random(0).shuffle(files)
        for f in files[:cap]:
            items.append((f, lbl))
    random.Random(1).shuffle(items)
    return items


@torch.no_grad()
def evaluate(model, device, eval_sets, max_per=150):
    model.eval()
    res = {}
    for name, (d, lbl) in eval_sets.items():
        files = sorted(glob.glob(os.path.join(d, '*')))
        files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.Random(2).shuffle(files)
        files = files[:max_per]
        probs = []
        for f in files:
            img = Image.open(f).convert('RGB')
            inp = eval_tf(img).unsqueeze(0).to(device)
            p = torch.softmax(model(inp), dim=-1)[0]
            probs.append(p.cpu().numpy())
        probs = np.array(probs)
        # find fake-class index: argmax mean prob; report both
        res[name] = {'n': len(files), 'probs_mean': probs.mean(0).round(4).tolist()}
        print(name, res[name], flush=True)
    return res


def main():
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, flush=True)

    items = build_items()
    fs_dirs = {os.path.join(BASE, 'image_multi', 'insightface'),
               os.path.join(BASE, 'image_multi', 'liveportrait'),
               os.path.join(BASE, 'image_multi', 'reliablefs')}
    fs_items = [it for it in items if os.path.dirname(it[0]) in fs_dirs]
    items = items + fs_items
    print('train items', len(items), 'pos', sum(l for _, l in items), flush=True)
    dl = DataLoader(ImgDS(items, train_tf), batch_size=32, shuffle=True,
                    num_workers=2, pin_memory=(device == 'cuda'))

    model = tvm.convnext_tiny(weights='DEFAULT')
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    epochs = int(os.getenv('EPOCHS', '8'))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for ep in range(epochs):
        t0 = time.time(); tot = 0
        for x, yb in dl:
            x, yb = x.to(device), yb.to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda')):
                loss = crit(model(x), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        print(f'epoch {ep} loss={tot/len(dl):.4f} time={time.time()-t0:.0f}s', flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save({'state_dict': model.state_dict(),
                'arch': 'convnext_tiny', 'num_classes': 2},
               os.path.join(OUT_DIR, 'model.pt'))
    print('saved', OUT_DIR, flush=True)

    res = evaluate(model, device, EVAL_DIRS)
    # normalize: determine which logit index is 'fake' by mean on fake dirs
    json.dump(res, open(os.path.join(BASE, 'convnext_eval.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
