"""Proper metrics eval for fine-tuned ViT."""
import os, sys, glob, json, random
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from transformers import ViTForImageClassification

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, '..', '..', 'models', 'vit_deepfake_ft_v4')
KAGGLE = os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset')

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

SETS = {
    'reliablefs_heldout': (os.path.join(BASE, 'image_multi', 'reliablefs'), 1),
    'insightface_train': (os.path.join(BASE, 'image_multi', 'insightface'), 1),
    'liveportrait_train': (os.path.join(BASE, 'image_multi', 'liveportrait'), 1),
    'tenkreal_train': (os.path.join(BASE, 'image_multi', 'real'), 0),
    'djramirezp_fake': (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'FAKE'), 1),
    'djramirezp_real': (os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'REAL'), 0),
    'kaggle_test_real': (os.path.join(KAGGLE, 'Test', 'Real'), 0),
    'kaggle_test_fake': (os.path.join(KAGGLE, 'Test', 'Fake'), 1),
}

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ViTForImageClassification.from_pretrained(MODEL_DIR).to(device).eval()
    res = {}
    for name, (d, lbl) in SETS.items():
        files = [f for f in sorted(glob.glob(os.path.join(d, '*')))
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.Random(2).shuffle(files)
        files = files[:150]
        probs = []
        with torch.no_grad():
            for f in files:
                img = Image.open(f).convert('RGB')
                x = tf(img).unsqueeze(0).to(device)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda')):
                    logits = model(pixel_values=x).logits
                p = torch.softmax(logits.float(), dim=-1)[0]
                probs.append(float(p[1].cpu()))  # fake prob
        probs = np.array(probs)
        yt = np.full(len(probs), lbl)
        acc = float(((probs >= 0.5).astype(int) == yt).mean())
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(yt, probs)) if len(set(yt)) > 1 else float('nan')
        except Exception:
            auc = float('nan')
        res[name] = {'n': len(probs), 'fake_prob_mean': round(float(probs.mean()), 4),
                     'fake_prob_std': round(float(probs.std()), 4),
                     'acc@0.5': round(acc, 4), 'auc': round(auc, 4) if auc == auc else None}
        print(name, res[name], flush=True)
    json.dump(res, open(os.path.join(BASE, 'finetune_eval.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
