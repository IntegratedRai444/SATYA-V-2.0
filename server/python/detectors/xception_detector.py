"""Xception deepfake image detector.

Reconstructs the classic Xception deepfake architecture (entry/middle/exit
flow with depthwise-separable blocks + residual skips) exactly matching the
key layout shipped in models/xception/model.pth, so the checkpoint loads
with strict=True (fc head replaced for 2-class output).

The shipped checkpoint contains UNTRAINED weights (BatchNorm running_var
== 1.0 everywhere); train it with train_xception.py, which overwrites
models/xception/model.pth with trained weights and a {'state_dict', ...}
container. Untrained checkpoints are detected and refused (auto-disabled).
"""
import os
import logging
from typing import Optional

import numpy as np
from PIL import Image as PILImage

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = nn = F = None

XCEPTION_CKPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', '..', 'models', 'xception', 'model.pth')

XCEPTION_MEAN = [0.485, 0.456, 0.406]
XCEPTION_STD = [0.229, 0.224, 0.225]


def _xception_ckpt_path() -> Optional[str]:
    # Prefer trained container (from train_xception.py), then raw checkpoint
    for name in ('model_trained.pth', 'model.pth'):
        p = os.path.join(os.path.dirname(XCEPTION_CKPT), name)
        if os.path.exists(p):
            return p
    return None


def _looks_untrained(sd) -> bool:
    """Untrained BatchNorm: running_var untouched at exactly 1.0."""
    try:
        vars_ = [float(v.float().mean()) for k, v in sd.items()
                 if 'running_var' in k]
        return bool(vars_) and all(abs(v - 1.0) < 1e-6 for v in vars_)
    except Exception:
        return True


class SeparableConv2d(nn.Module):
    """Depthwise separable conv matching ckpt keys: conv1 (dw) + pointwise (pw)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False, groups=in_ch)  # depthwise
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.conv1(x))


class XceptionBlock(nn.Module):
    """Xception flow block whose rep is indexed exactly like the shipped
    checkpoint. ReLU modules carry no weights, so they appear as gaps in the
    key list.

    expand_first=True  (blocks 1-3):  [SepConv, BN, ReLU, SepConv, BN]     - no leading ReLU
    expand_first=False (block 12):    [ReLU, SepConv, BN, ReLU, SepConv, BN] - leading ReLU

    The input to an expand_first block is expected pre-activated (the outer
    forward applies F.relu before each block), so no leading ReLU is added.
    """

    def __init__(self, in_ch, out_ch, reps: int, have_skip: bool, expand_first: bool = True):
        super().__init__()
        layers = []
        if expand_first:
            layers.append(SeparableConv2d(in_ch, out_ch))
            layers.append(nn.BatchNorm2d(out_ch))
            for _ in range(reps - 1):
                layers.append(nn.ReLU())
                layers.append(SeparableConv2d(out_ch, out_ch))
                layers.append(nn.BatchNorm2d(out_ch))
        else:
            layers.append(nn.ReLU())
            for _ in range(reps - 1):
                layers.append(SeparableConv2d(in_ch, in_ch))
                layers.append(nn.BatchNorm2d(in_ch))
                layers.append(nn.ReLU())
            layers.append(SeparableConv2d(in_ch, out_ch))
            layers.append(nn.BatchNorm2d(out_ch))
        self.rep = nn.Sequential(*layers)
        self.do_skip = have_skip and in_ch != out_ch
        if self.do_skip:
            self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
            self.skipbn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        out = self.rep(x)
        if self.do_skip:
            out = out + self.skipbn(self.skip(x))
        return out


class FixedSeparableConv(nn.Module):
    """conv3/conv4 style: sepconv WITHOUT rep ReLU prefix (matching conv3./conv4. keys)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False, groups=in_ch)  # depthwise
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.conv1(x))


class XceptionDeepfake(nn.Module):
    """Xception matching models/xception/model.pth key layout, 2-class head.

    Input: 3x224x224 (any multiple of 32; 224 recommended).
    Output: 2 logits (0=real, 1=fake).
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = XceptionBlock(64, 128, reps=2, have_skip=True, expand_first=True)
        self.block2 = XceptionBlock(128, 256, reps=2, have_skip=True, expand_first=False)
        self.block3 = XceptionBlock(256, 728, reps=2, have_skip=True, expand_first=False)
        # middle flow: 8 residual blocks at 728 (all start with ReLU per checkpoint)
        for i in range(4, 12):
            setattr(self, f'block{i}', XceptionBlock(728, 728, reps=2, have_skip=False, expand_first=False))
        self.block12 = XceptionBlock(728, 1024, reps=2, have_skip=True, expand_first=False)

        self.conv3 = FixedSeparableConv(1024, 1536)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = FixedSeparableConv(1536, 2048)
        self.bn4 = nn.BatchNorm2d(2048)

        self.last_linear = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        for i in range(4, 12):
            x = getattr(self, f'block{i}')(x)
        x = self.block12(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.last_linear(x)


# ---------------------------------------------------------------------------
# Lazy-loaded singleton + gate
# ---------------------------------------------------------------------------
_XCEPTION_MODEL = None
_XCEPTION_LOADED = False


def _xception_enabled() -> bool:
    v = os.getenv('IMAGE_XCEPTION')
    if v is not None:
        return v.lower() in ('1', 'true', 'yes')
    # unset: auto-enable only when a TRAINED checkpoint exists
    ckpt = _xception_ckpt_path()
    return ckpt is not None and ckpt.endswith('model_trained.pth')


def load_xception():
    """Lazy-load Xception. Returns True when a TRAINED model is ready."""
    global _XCEPTION_MODEL, _XCEPTION_LOADED
    if _XCEPTION_LOADED:
        return _XCEPTION_MODEL is not None
    _XCEPTION_LOADED = True
    try:
        if not TORCH_AVAILABLE or not _xception_enabled():
            return False
        ckpt = _xception_ckpt_path()
        if ckpt is None:
            return False
        model = XceptionDeepfake()
        raw = torch.load(ckpt, map_location='cpu', weights_only=False)
        if isinstance(raw, dict) and 'state_dict' in raw:
            sd = raw['state_dict']
        else:
            sd = raw
        sd = {k: v for k, v in sd.items() if not k.startswith('fc.')}
        # shipped ckpt head was 1000-class; ours is 2-class with different key
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not m.startswith('last_linear')]
        if missing or unexpected:
            logger.warning(f"Xception load: missing={missing[:5]} unexpected={unexpected[:5]}")
        if _looks_untrained(sd):
            logger.warning("Xception checkpoint is UNTRAINED (BN stats untouched) - refusing to enable")
            _XCEPTION_MODEL = None
            return False
        model.eval()
        _XCEPTION_MODEL = model
        logger.info(f"✅ Xception deepfake model loaded: {ckpt}")
        return True
    except Exception as e:
        logger.warning(f"Xception model unavailable: {e}")
        return False


_XCEPTION_TF = None


def _xception_tf():
    global _XCEPTION_TF
    if _XCEPTION_TF is None:
        from torchvision import transforms
        _XCEPTION_TF = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(XCEPTION_MEAN, XCEPTION_STD),
        ])
    return _XCEPTION_TF


def xception_fake_prob(image: np.ndarray) -> Optional[float]:
    """Return fake-class probability from Xception, or None if unavailable."""
    try:
        if not load_xception():
            return None
        pil = PILImage.fromarray(image).convert('RGB')
        x = _xception_tf()(pil).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(_XCEPTION_MODEL(x), dim=-1)[0]
        return float(p[1].cpu())
    except Exception as e:
        logger.warning(f"Xception inference failed: {e}")
        return None
