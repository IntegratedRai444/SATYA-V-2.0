"""Test if models/video/model.pth is a usable trained deepfake classifier."""
import torch, os, glob
import numpy as np
from PIL import Image
from torchvision import transforms

CKPT = '/mnt/e/SATYA-V-2.0/models/video/model.pth'
sd = torch.load(CKPT, map_location='cpu', weights_only=False)
# inspect head shapes
for k in ['classifier.1.weight', 'classifier.2.weight', 'fc.weight']:
    if k in sd:
        print(k, tuple(sd[k].shape))

# try efficientnet_pytorch
try:
    from efficientnet_pytorch import EfficientNet
    for arch in ['efficientnet-b0', 'efficientnet-b1', 'efficientnet-b2']:
        try:
            m = EfficientNet.from_pretrained(arch)
            # replace classifier to match ckpt head
            num_feat = m._conv_head.out_channels
            m.classifier = torch.nn.Sequential(
                torch.nn.Dropout(0.3),
                torch.nn.Linear(num_feat, 2),
                torch.nn.BatchNorm1d(2),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(2, 2),
            )
            missing, unexpected = m.load_state_dict(sd, strict=False)
            print(arch, 'missing:', len(missing), 'unexpected:', len(unexpected), unexpected[:5])
            break
        except Exception as e:
            print(arch, 'fail', str(e)[:100])
except ImportError as e:
    print('no efficientnet_pytorch', e)
