"""Small residual encoder, bounded global attention and high-resolution terrain decoder."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dw = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.pw = nn.Sequential(nn.Conv2d(width, width * 2, 1), nn.GELU(),
                                nn.Conv2d(width * 2, width, 1))
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x):
        return x + self.pw(self.dw(self.norm(x))) * 0.3


class Net(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Conv2d(45, width, 3, padding=1)
        self.blocks = nn.Sequential(Block(width), Block(width))
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.hour = nn.Embedding(24, width)
        self.gate = nn.Sequential(nn.Linear(width + 1, width), nn.Sigmoid())
        self.decoder = nn.Sequential(nn.Conv2d(width + 9 + 4 + 4, width, 3, padding=1),
                                     nn.GELU(), Block(width))
        self.thermo = nn.Conv2d(width, 2, 1)
        self.wind = nn.Conv2d(width, 2, 1)
        for head in (self.thermo, self.wind):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, features, static, grid, base, dynamic, h):
        b = features.shape[0]
        f = self.blocks(self.stem(features))
        f = F.interpolate(f, size=(18, 9), mode='bilinear', align_corners=True)
        seq = f.flatten(2).transpose(1, 2)
        seq = seq + self.attn(seq, seq, seq, need_weights=False)[0]
        f = seq.transpose(1, 2).reshape(b, -1, 18, 9)
        f = F.grid_sample(f, grid.expand(b, -1, -1, -1), mode='bilinear',
                          padding_mode='border', align_corners=True)
        utc = self.hour(h)
        g = self.gate(torch.cat((utc, (h == 0).float()[:, None]), 1))
        f = f * g[:, :, None, None]
        decoded = self.decoder(torch.cat((f, static.expand(b, -1, -1, -1), dynamic,
                                          base.permute(0, 3, 1, 2)), 1))
        return torch.cat((self.thermo(decoded), self.wind(decoded)), 1).permute(0, 2, 3, 1)
