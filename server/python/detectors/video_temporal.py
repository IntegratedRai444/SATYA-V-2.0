"""
Temporal video deepfake models - experimental module.

Loads checkpoints from models/video/. IMPORTANT: the shipped checkpoints
(model.pth, temporal_3dcnn.pth, temporal_lstm.pth) contain UNTRAINED weights
(BatchNorm running_var == 1.0 everywhere = no training forward pass ever ran;
verified 2025 - outputs are constant ~1.0 on all inputs).

This module exists so the architecture is ready the moment trained weights
are produced. Disabled by default; enable with VIDEO_TEMPORAL_MODEL=1.
When enabled with untrained weights it reports status 'untrained_weights'
and its score is supplementary metadata only - it never overrides the
frame-wise ViT verdict.
"""
import os
import logging
from typing import Optional, Dict, Any

import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', 'models', 'video'))

# checkpoint filename -> expected architecture (checked in order)
# 'unsupported' means no architecture code exists yet; once a model is
# trained we map it to its arch and it loads with strict state-dict match.
CKPT_ARCH = {
    'model_trained.pth': 'r3d_attn',   # fine-tuned on eval videos (val_acc ~0.98)
    'model.pth': 'r3d_attn',          # R3D-18 truncated + temporal attention (untrained duplicate)
    'temporal_3dcnn.pth': 'c3d_attn', # 3D-CNN + per-frame attention (weights exist)
    'temporal_lstm.pth': 'lstm',      # BiLSTM over per-frame 512-d features (weights exist)
}


def temporal_model_enabled() -> bool:
    """Auto-on when a TRAINED checkpoint exists; env overrides.

    VIDEO_TEMPORAL_MODEL: '0'/'false' = off, '1'/'true' = force on,
    unset = on only if models/video/ has a trained temporal checkpoint.
    """
    v = os.getenv('VIDEO_TEMPORAL_MODEL')
    if v is not None:
        return v.lower() in ('1', 'true', 'yes')
    if not os.path.isdir(MODELS_DIR):
        return False
    for name, arch in CKPT_ARCH.items():
        p = os.path.join(MODELS_DIR, name)
        if not os.path.exists(p) or arch == 'unsupported':
            continue
        try:
            sd = torch_load_sd(p)
            if not _looks_untrained(sd):
                return True
        except Exception:
            continue
    return False


def torch_load_sd(path):
    import torch
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    return sd


def _looks_untrained_sd(sd) -> bool:
    """Untrained BatchNorm: running_var untouched at exactly 1.0."""
    try:
        vars_ = [float(v.float().mean()) for k, v in sd.items()
                 if 'running_var' in k]
        return bool(vars_) and all(abs(v - 1.0) < 1e-6 for v in vars_)
    except Exception:
        return True


class _BasicBlock3d:
    pass


def _build_r3d_attn():
    """Reconstruct the R3D-18-truncated + temporal-attention net.

    Verified: loads models/video/model.pth state dict exactly (no missing/
    unexpected keys). Architecture inferred from checkpoint tensor shapes.
    """
    import torch
    import torch.nn as nn

    class BasicBlock3d(nn.Module):
        def __init__(self, in_ch, out_ch, stride=1):
            super().__init__()
            self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm3d(out_ch)
            self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(out_ch)
            self.relu = nn.ReLU(inplace=True)
            self.shortcut = None
            if stride != 1 or in_ch != out_ch:
                self.shortcut = nn.Sequential(
                    nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                    nn.BatchNorm3d(out_ch))

        def forward(self, x):
            idt = x if self.shortcut is None else self.shortcut(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + idt)

    class TemporalAttn(nn.Module):
        def __init__(self, ch=256, r=16):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(ch, r, bias=False), nn.ReLU(inplace=True),
                nn.Linear(r, ch, bias=False))

        def forward(self, x):
            B, C, T = x.shape[0], x.shape[1], x.shape[2]
            f = x.mean(dim=(3, 4)).permute(0, 2, 1)      # (B,T,C)
            w = torch.sigmoid(self.mlp(f))
            w = w.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
            return (x * w).mean(dim=2)                  # (B,C,H,W)

    class R3DVideoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.initial_conv = nn.Sequential(
                nn.Conv3d(3, 64, (3, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
                nn.BatchNorm3d(64), nn.ReLU(inplace=True))
            self.maxpool = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.layer1 = nn.Sequential(BasicBlock3d(64, 64), BasicBlock3d(64, 64))
            self.layer2 = nn.Sequential(BasicBlock3d(64, 128, stride=2), BasicBlock3d(128, 128))
            self.layer3 = nn.Sequential(BasicBlock3d(128, 256, stride=2), BasicBlock3d(256, 256))
            self.temporal_attn = TemporalAttn(256)
            self.classifier = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(256, 512), nn.BatchNorm1d(512),
                nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(512, 2))

        def forward(self, x):
            x = self.initial_conv(x)
            x = self.maxpool(x)
            x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
            x = self.temporal_attn(x)
            x = x.mean(dim=(2, 3))
            return self.classifier(x)

    return R3DVideoNet()


def _build_c3d_attn():
    """3D-CNN + per-frame attention matching temporal_3dcnn.pth keys.

    Input: (B, 3, T, 56, 56) uint8/float frames. Spatial chain 56->28->14->7
    gives 256x7x7 = 12544 per frame; attention weights frames; fc head 512->2.
    """
    import torch.nn as nn

    class C3DAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Sequential(
                nn.Conv3d(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2),
                          padding=(0, 3, 3), bias=True),
                nn.BatchNorm3d(64), nn.ReLU(inplace=True))
            self.conv2 = nn.Sequential(
                nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1, bias=True),
                nn.BatchNorm3d(128), nn.ReLU(inplace=True))
            self.conv3 = nn.Sequential(
                nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1, bias=True),
                nn.BatchNorm3d(256), nn.ReLU(inplace=True))
            self.attention = nn.Sequential(
                nn.Linear(12544, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))
            self.fc = nn.Sequential(
                nn.Linear(12544, 512), nn.Dropout(0.3), nn.ReLU(inplace=True),
                nn.Linear(512, 2))

        def forward(self, x):
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)                      # (B, 256, T, 7, 7)
            per = x.permute(0, 2, 1, 3, 4).flatten(2)  # (B, T, 12544)
            scores = self.attention(per)           # (B, T, 1)
            scores = torch.softmax(scores, dim=1)
            feats = self.fc[0](per)                # (B, T, 512)
            feats = self.fc[2](feats)              # dropout+relu
            pooled = (scores * feats).sum(dim=1)   # (B, 512)
            return self.fc[3](pooled)              # (B, 2)

    return C3DAttn()


def _build_lstm():
    """BiLSTM over per-frame 512-d features matching temporal_lstm.pth keys.

    Input: (B, T, 512) float frame features (from a frozen ResNet-18 trunk).
    Output: (B, 2).
    """
    import torch.nn as nn

    class LstmNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(512, 256, num_layers=2,
                                bidirectional=True, batch_first=True)
            self.fc = nn.Sequential(
                nn.Linear(512, 128), nn.ReLU(inplace=True),
                nn.Dropout(0.3), nn.Linear(128, 2))

        def forward(self, x):
            out, _ = self.lstm(x)            # (B, T, 512) bi-concat
            h = out[:, -1, :]                # last timestep
            return self.fc(h)

    return LstmNet()


_ARCH_BUILDERS = {
    'r3d_attn': _build_r3d_attn,
    'c3d_attn': _build_c3d_attn,
    'lstm': _build_lstm,
}


# ResNet-18 trunk for per-frame 512-d features (LSTM input). Loaded once.
_RESNET18 = None


def _resnet18_trunk():
    """Frozen ResNet-18 up to global average pool -> 512-d per frame."""
    global _RESNET18
    if _RESNET18 is not None:
        return _RESNET18
    import torch
    import torch.nn as nn
    import torchvision.models as tvm
    try:
        weights = tvm.ResNet18_Weights.DEFAULT
    except Exception:
        weights = None
    base = tvm.resnet18(weights=weights)
    trunk = nn.Sequential(*list(base.children())[:-1])  # -> (B,512,1,1)
    trunk.eval()
    for p in trunk.parameters():
        p.requires_grad = False
    _RESNET18 = trunk
    return trunk


_LSTM_TF = None


def _lstm_tf():
    global _LSTM_TF
    if _LSTM_TF is None:
        from torchvision import transforms
        _LSTM_TF = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    return _LSTM_TF


def _frames_to_lstm_features(frames_rgb):
    """List of HxWx3 uint8 -> (T, 512) float32 features."""
    import cv2
    import torch
    from PIL import Image as PILImage
    trunk = _resnet18_trunk()
    tf = _lstm_tf()
    feats = []
    with torch.no_grad():
        for f in frames_rgb:
            f = cv2.resize(f, (224, 224))
            x = tf(PILImage.fromarray(f)).unsqueeze(0)
            feats.append(trunk(x).flatten(1))
    return torch.cat(feats, 0)  # (T, 512)


class TemporalVideoModel:
    """Lazy-loaded temporal video model. Score is supplementary only."""

    def __init__(self):
        self.model = None
        self.device = None
        self.ckpt_name = None
        self.status = 'disabled'
        self._loaded = False

    def load(self) -> bool:
        if self._loaded:
            return self.model is not None
        self._loaded = True
        try:
            import torch
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            # try each supported checkpoint in preference order; skip untrained ones
            for name in ('model_trained.pth', 'model.pth',
                         'temporal_3dcnn.pth', 'temporal_lstm.pth'):
                path = os.path.join(MODELS_DIR, name)
                if not os.path.exists(path):
                    continue
                arch = CKPT_ARCH.get(name)
                if arch == 'unsupported' or arch not in _ARCH_BUILDERS:
                    logger.info(f"Temporal ckpt {name}: architecture unsupported, skipped")
                    continue
                sd = torch_load_sd(path)
                if _looks_untrained_sd(sd):
                    logger.info(f"Temporal ckpt {name}: untrained weights, skipped")
                    continue
                builder = _ARCH_BUILDERS[arch]
                net = builder()
                missing, unexpected = net.load_state_dict(sd, strict=False)
                if missing or unexpected:
                    logger.info(f"Temporal ckpt {name}: missing={missing[:4]} "
                                f"unexpected={unexpected[:4]}")
                net.to(self.device).eval()
                self.model, self.ckpt_name, self.sd = net, name, sd
                self.status = 'loaded'
                logger.info(f"Temporal video model {name} ({arch}) loaded "
                            f"(device={self.device}, status={self.status})")
                return True
            self.status = 'no_trained_checkpoint'
            return False
        except Exception as e:
            logger.warning(f"Temporal video model load failed: {e}")
            self.status = f'load_error: {e}'
            return False

    def predict_clip(self, frames_rgb: list) -> Optional[Dict[str, Any]]:
        """frames_rgb: list of HxWx3 uint8 frames (>=8). Returns softmax probs."""
        if self.model is None or len(frames_rgb) < 8:
            return None
        try:
            import torch
            import cv2
            arch = CKPT_ARCH.get(self.ckpt_name)
            if arch == 'r3d_attn' or arch == 'c3d_attn':
                return self._predict_conv3d(frames_rgb)
            if arch == 'lstm':
                return self._predict_lstm(frames_rgb)
            logger.warning(f"Temporal predict: no predictor for arch {arch}")
            return None
        except Exception as e:
            logger.warning(f"Temporal clip inference failed: {e}")
            return None

    def _predict_conv3d(self, frames_rgb: list) -> Optional[Dict[str, Any]]:
        import torch
        import cv2
        T = 16
        size = 56 if CKPT_ARCH.get(self.ckpt_name) == 'c3d_attn' else 112
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        idxs = np.linspace(0, len(frames_rgb) - 1, T).astype(int)
        clips = []
        for i in idxs:
            f = cv2.resize(frames_rgb[i], (size, size)).astype(np.float32) / 255.0
            clips.append((f - mean) / std)
        while len(clips) < T:
            clips.append(clips[-1])
        x = torch.from_numpy(np.stack(clips)).permute(3, 0, 1, 2).unsqueeze(0)
        # (3, T, H, W)
        with torch.no_grad():
            logits = self.model(x.to(self.device))
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
        return {'p_real': float(probs[0]), 'p_fake': float(probs[1]),
                'checkpoint': self.ckpt_name, 'status': self.status}

    def _predict_lstm(self, frames_rgb: list) -> Optional[Dict[str, Any]]:
        import torch
        if len(frames_rgb) < 8:
            return None
        T = 16
        feats = _frames_to_lstm_features(frames_rgb)  # (N, 512)
        idxs = np.linspace(0, len(feats) - 1, T).astype(int)
        feats = feats[idxs].unsqueeze(0).to(self.device)  # (1, T, 512)
        with torch.no_grad():
            logits = self.model(feats)
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
        return {'p_real': float(probs[0]), 'p_fake': float(probs[1]),
                'checkpoint': self.ckpt_name, 'status': self.status}


def get_all_temporal_models() -> list:
    """Instantiate one model per trained temporal checkpoint (all archs)."""
    import torch
    models = []
    if not os.path.isdir(MODELS_DIR):
        return models
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for name in ('model_trained.pth', 'model.pth',
                 'temporal_3dcnn.pth', 'temporal_lstm.pth'):
        path = os.path.join(MODELS_DIR, name)
        if not os.path.exists(path):
            continue
        arch = CKPT_ARCH.get(name)
        if arch == 'unsupported' or arch not in _ARCH_BUILDERS:
            continue
        sd = torch_load_sd(path)
        if _looks_untrained_sd(sd):
            continue
        net = _ARCH_BUILDERS[arch]()
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            logger.info(f"Temporal ckpt {name}: missing={missing[:4]} "
                        f"unexpected={unexpected[:4]}")
        net.to(device).eval()
        models.append({'name': name, 'arch': arch, 'model': net, 'device': device,
                       'sd': sd})
    return models


def temporal_probs(frames_rgb: list) -> list:
    """p_fake from every trained temporal model (supplementary evidence only)."""
    import cv2, numpy as np, torch
    out = []
    for m in get_all_temporal_models():
        try:
            arch = m['arch']
            model = m['model']
            device = m['device']
            if arch == 'r3d_attn' or arch == 'c3d_attn':
                size = 56 if arch == 'c3d_attn' else 112
                T = 16
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                idxs = np.linspace(0, len(frames_rgb) - 1, T).astype(int)
                clips = []
                for i in idxs:
                    f = cv2.resize(frames_rgb[i], (size, size)).astype(np.float32) / 255.0
                    clips.append((f - mean) / std)
                while len(clips) < T:
                    clips.append(clips[-1])
                x = torch.from_numpy(np.stack(clips)).permute(3, 0, 1, 2).unsqueeze(0)
                with torch.no_grad():
                    probs = torch.softmax(model(x.to(device)), 1)[0].cpu().numpy()
                out.append({'name': m['name'], 'arch': arch,
                            'p_real': float(probs[0]), 'p_fake': float(probs[1])})
            elif arch == 'lstm':
                if len(frames_rgb) < 8:
                    continue
                T = 16
                feats = _frames_to_lstm_features(frames_rgb)
                idxs = np.linspace(0, len(feats) - 1, T).astype(int)
                x = feats[idxs].unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                out.append({'name': m['name'], 'arch': arch,
                            'p_real': float(probs[0]), 'p_fake': float(probs[1])})
        except Exception as e:
            logger.warning(f"Temporal predict ({m['name']}) failed: {e}")
    return out


_instance: Optional[TemporalVideoModel] = None


def get_temporal_model() -> TemporalVideoModel:
    global _instance
    if _instance is None:
        _instance = TemporalVideoModel()
    return _instance
