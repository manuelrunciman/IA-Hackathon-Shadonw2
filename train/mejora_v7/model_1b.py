"""FASE 1B: multiscale residual U-Net with a local 18x9 attention neck."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.pw = nn.Sequential(nn.Conv2d(channels, 2 * channels, 1), nn.GELU(),
                                nn.Conv2d(2 * channels, channels, 1))

    def forward(self, x):
        return x + self.pw(self.dw(self.norm(x))) * .3


class Net1B(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.map = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.stem = nn.Sequential(nn.Conv2d(45, width, 3, padding=1), Block(width), Block(width))
        self.down = nn.Sequential(nn.Conv2d(width, 2*width, 3, stride=2, padding=1),
                                  Block(2*width), Block(2*width))
        self.neck = nn.Sequential(nn.Conv2d(2*width, 4*width, 3, padding=1),
                                  Block(4*width), Block(4*width), Block(4*width), Block(4*width))
        self.attn_norm = nn.LayerNorm(4*width)
        self.attn = nn.MultiheadAttention(4*width, 8, batch_first=True)
        self.up = nn.Sequential(nn.Conv2d(4*width+2*width, 2*width, 3, padding=1),
                                Block(2*width))
        # Static, learned static, physical/dynamic, train-only climatology, encoder skip.
        self.decode = nn.Sequential(nn.Conv2d(2*width+width+9+8+4+4+4, width, 3, padding=1),
                                    Block(width), Block(width))
        self.hour = nn.Embedding(24, width)
        self.utc_gate = nn.Sequential(nn.Linear(width+1, 2*width), nn.Sigmoid())
        self.thermo = nn.Conv2d(width, 2, 1)
        self.uv = nn.Conv2d(width, 2, 1)
        for layer in (self.thermo, self.uv):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features, static, grid, base, dynamic, hour, clim, mu, sd, denom):
        n = len(features)
        low = self.stem(features)
        mid = self.down(low)
        neck = F.interpolate(self.neck(mid), size=(18, 9), mode='bilinear', align_corners=True)
        seq = neck.flatten(2).transpose(1, 2)
        norm = self.attn_norm(seq)
        neck = (seq + self.attn(norm, norm, norm, need_weights=False)[0]).transpose(1, 2).reshape(n, -1, 18, 9)
        # The GFS latitude array descends while the WRF latitude array ascends;
        # grid_sample uses the physical grid, not array-row correspondence.
        sampled = F.grid_sample(neck, grid.expand(n, -1, -1, -1), padding_mode='border', align_corners=True)
        skip_mid = F.interpolate(mid, size=(70, 35), mode='bilinear', align_corners=True)
        decoded = self.up(torch.cat((sampled, skip_mid), 1))
        gate = self.utc_gate(torch.cat((self.hour(hour), (hour == 0).float()[:, None]), 1))
        decoded = decoded * gate[:, :, None, None]
        low = F.interpolate(low, size=(70, 35), mode='bilinear', align_corners=True)
        base_norm = (base - mu) / sd
        clim_delta = (clim[hour] - base) / denom
        decoded = self.decode(torch.cat((decoded, low, static.expand(n, -1, -1, -1),
                                         self.map.expand(n, -1, -1, -1), dynamic,
                                         base_norm.permute(0, 3, 1, 2),
                                         clim_delta.permute(0, 3, 1, 2)), 1))
        return torch.cat((self.thermo(decoded), self.uv(decoded)), 1).permute(0, 2, 3, 1)
