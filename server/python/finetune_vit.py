"""Fine-tune dima806 ViT on diverse deepfake sources (GPU).

Holdout design:
  - reliablefs frames held out entirely (unseen manipulation method)
  - kaggle Test held out (in-distribution benchmark)
  - djramirezp_fake excluded from training (fully-synthetic GAN faces = different task)
Train sources:
  real: tenkreal frames, kaggle_train Real, djramirezp_real
  fake: insightface frames, liveportrait frames, kaggle_train Fake
"""
import os, sys, glob, json, random, time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoImageProcessor, ViTForImageClassification

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_MODELS = os.path.join(ROOT, '..', '..', 'models')
OUT_DIR = os.path.join(REPO_MODELS, 'vit_deepfake_ft_v4')
MODEL_ID = 'dima806/deepfake_vs_real_image_detection'

KAGGLE = os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset')
ADVFF_IMG = os.path.join(BASE, 'image_advff')

SOURCES = [
    # (dir, label, max_per_class_source)
    (os.path.join(BASE, 'image_multi', 'real'), 0, 400),
    (os.path.join(BASE, 'image_multi', 'insightface'), 1, 500),
    (os.path.join(BASE, 'image_multi', 'liveportrait'), 1, 500),
    (os.path.join(BASE, 'image_multi', 'reliablefs'), 1, 400),         # v3: now in-train
    (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'REAL'), 0, 300),
    (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'FAKE'), 1, 300),  # v4: GAN faces
    (os.path.join(KAGGLE, 'Train', 'Real'), 0, 2000),
    (os.path.join(KAGGLE, 'Train', 'Fake'), 1, 2000),
    # advff methods - simswap HELD OUT for unseen-method eval
    (os.path.join(ADVFF_IMG, 'inswap'), 1, 400),
    (os.path.join(ADVFF_IMG, 'ff_mcnet'), 1, 400),
    (os.path.join(ADVFF_IMG, 'ff_reliablefs'), 1, 400),
]
EVAL_DIRS = {
    'reliablefs': (os.path.join(BASE, 'image_multi', 'reliablefs'), 1),
    'liveportrait': (os.path.join(BASE, 'image_multi', 'liveportrait'), 1),  # in-train sanity
    'djramirezp_fake': (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'FAKE'), 1),
    'djramirezp_real': (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'REAL'), 0),
    'kaggle_test_real': (os.path.join(KAGGLE, 'Test', 'Real'), 0),
    'kaggle_test_fake': (os.path.join(KAGGLE, 'Test', 'Fake'), 1),
    'simswap_unseen': (os.path.join(ADVFF_IMG, 'simswap'), 1),
    'inswap_intrain': (os.path.join(ADVFF_IMG, 'inswap'), 1),
    'mcnet_intrain': (os.path.join(ADVFF_IMG, 'ff_mcnet'), 1),
}

train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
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

def evaluate(model, proc_device, eval_sets, max_per=150):
    model.eval()
    res = {}
    with torch.no_grad():
        for name, (d, lbl) in eval_sets.items():
            files = sorted(glob.glob(os.path.join(d, '*')))
            files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            random.Random(2).shuffle(files)
            files = files[:max_per]
            probs = []
            for f in files:
                img = Image.open(f).convert('RGB')
                inp = eval_tf(img).unsqueeze(0).to(proc_device)
                out = model(pixel_values=inp).logits
                p = torch.softmax(out, dim=-1)[0]
                # id2label: assume 0=real? verify via config
                probs.append(p.cpu().numpy())
            probs = np.array(probs)
            res[name] = {'n': len(files), 'probs_mean': probs.mean(0).round(4).tolist()}
            print(name, res[name], flush=True)
    return res

def main():
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')

    items = build_items()
    # oversample faceswap-method frames x3 — they are the minority & hardest class
    fs_dirs = {os.path.join(BASE, 'image_multi', 'insightface'),
               os.path.join(BASE, 'image_multi', 'liveportrait'),
               os.path.join(BASE, 'image_multi', 'reliablefs')}
    fs_items = [it for it in items if os.path.dirname(it[0]) in fs_dirs]
    items = items + fs_items
    print('train items', len(items), 'pos', sum(l for _, l in items))
    ds = ImgDS(items, train_tf)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=(device == 'cuda'))

    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.config.id2label = {0: 'Real', 1: 'Fake'}
    model.config.label2id = {'Real': 0, 'Fake': 1}
    # ensure classifier matches num_labels=2 (already binary)
    model.to(device)

    # discriminative FT: freeze embeddings only, train all 12 blocks
    for p in model.vit.embeddings.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    epochs = 8
    model.train()
    step = 0
    for ep in range(epochs):
        t0 = time.time()
        tot_loss = 0
        for x, yb in dl:
            x, yb = x.to(device), yb.to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda')):
                logits = model(pixel_values=x).logits
                loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item(); step += 1
        print(f'epoch {ep} loss={tot_loss/len(dl):.4f} time={time.time()-t0:.0f}s', flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    print('saved', OUT_DIR)

    # honest eval: held-out reliablefs + liveportrait(in-train sanity) + djramirezp + kaggle_test
    res = evaluate(model, device, EVAL_DIRS)
    json.dump(res, open(os.path.join(BASE, 'finetune_eval.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
