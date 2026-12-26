"""Extract ViT CLS embeddings for all eval image dirs -> embeddings.npz"""
import os, sys, glob, json
import numpy as np
from PIL import Image
import torch

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'eval_tmp')
DIRS = {
    'real': os.path.join(BASE, 'image_multi', 'real'),
    'insightface': os.path.join(BASE, 'image_multi', 'insightface'),
    'liveportrait': os.path.join(BASE, 'image_multi', 'liveportrait'),
    'reliablefs': os.path.join(BASE, 'image_multi', 'reliablefs'),
    'djramirezp_real': os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'REAL'),
    'djramirezp_fake': os.path.join(BASE, 'image_rw', 'raw2', 'face_classification_dataset', 'test', 'FAKE'),
    'kaggle_real': os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset', 'Train', 'Real'),
    'kaggle_fake': os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset', 'Train', 'Fake'),
    'kaggle_test_real': os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset', 'Test', 'Real'),
    'kaggle_test_fake': os.path.join(os.path.dirname(BASE), 'kaggle_deepfake_real', 'Dataset', 'Test', 'Fake'),
}
LIMITS = {'kaggle_real': 800, 'kaggle_fake': 800, 'kaggle_test_real': 200, 'kaggle_test_fake': 200}

def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import detectors.image_detector as m
    m.load_hugging_face_image_model()
    model = m.HF_IMAGE_MODEL
    proc = m.HF_IMAGE_PROCESSOR
    model.eval()
    device = next(model.parameters()).device

    embs, labels, sources, names = [], [], [], []
    for src, d in DIRS.items():
        files = sorted(glob.glob(os.path.join(d, '*.jpg')) + glob.glob(os.path.join(d, '*.png')) +
                       glob.glob(os.path.join(d, '*.jpeg')))[:LIMITS.get(src, 120)]
        for i, f in enumerate(files):
            img = Image.open(f).convert('RGB')
            inp = proc(img, return_tensors='pt')
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.no_grad():
                out = model.vit(**inp)
                cls = out.last_hidden_state[:, 0].squeeze(0).cpu().numpy()
            embs.append(cls)
            is_real = 'real' in src.lower()
            labels.append(0 if is_real else 1)
            sources.append(src)
            names.append(os.path.basename(f))
            if (i + 1) % 25 == 0:
                print(src, i + 1, '/', len(files), flush=True)
    np.savez_compressed(os.path.join(BASE, 'embeddings.npz'),
                        emb=np.stack(embs), labels=np.array(labels),
                        sources=np.array(sources), names=np.array(names))
    print('saved', len(embs), 'embeddings, dim', embs[0].shape)

if __name__ == '__main__':
    main()
