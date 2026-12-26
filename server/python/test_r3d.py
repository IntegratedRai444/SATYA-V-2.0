"""Reconstruct R3D-18-truncated + temporal-attention model from video/model.pth and test it."""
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
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch))
        else:
            self.shortcut = None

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
        # x: (B, C, T, H, W) -> per-frame GAP -> (B,T,C) -> SE-style temporal weights
        B, C, T = x.shape[0], x.shape[1], x.shape[2]
        f = x.mean(dim=(3, 4))                      # (B,C,T)
        f = f.permute(0, 2, 1)                      # (B,T,C)
        w = torch.sigmoid(self.mlp(f))              # (B,T,C)
        w = w.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # (B,C,T,1,1)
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
            nn.Dropout(0.3),
            nn.Linear(256, 512),      # 1
            nn.BatchNorm1d(512),      # 2
            nn.ReLU(inplace=True),    # 3
            nn.Dropout(0.3),          # 4
            nn.Linear(512, 2),        # 5
        )

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.temporal_attn(x)
        x = x.mean(dim=(2, 3))        # GAP over H,W -> (B,C)
        return self.classifier(x)


def main():
    m = R3DVideoNet()
    sd = torch.load('/mnt/e/SATYA-V-2.0/models/video/model.pth', map_location='cpu', weights_only=False)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print('missing:', missing)
    print('unexpected:', unexpected)
    m.eval()

    # quick sanity: random clip forward
    x = torch.randn(1, 3, 16, 112, 112)
    with torch.no_grad():
        out = m(x)
    print('logits', out)

if __name__ == '__main__':
    main()
