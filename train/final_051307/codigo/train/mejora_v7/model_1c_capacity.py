"""1B-sized encoder/attention plus a genuine 70x35 dilated residual path."""
import torch
from torch import nn
from torch.nn import functional as F
from features_1c import CHANNELS
from model_1b import Block
from model_1c import Block as DilatedBlock


class Net1CCapacity(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.map = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.stem = nn.Sequential(nn.Conv2d(CHANNELS, width, 3, padding=1), Block(width), Block(width))
        self.down = nn.Sequential(nn.Conv2d(width, 2*width, 3, stride=2, padding=1),
                                  Block(2*width), Block(2*width))
        self.neck = nn.Sequential(nn.Conv2d(2*width, 4*width, 3, padding=1),
                                  *(Block(4*width) for _ in range(4)))
        self.attn_norm = nn.LayerNorm(4*width)
        self.attn = nn.MultiheadAttention(4*width, 8, batch_first=True)
        self.up = nn.Sequential(nn.Conv2d(6*width, 2*width, 3, padding=1), Block(2*width))
        # High-resolution features include the physics and static geometry before dilation.
        self.high_input = nn.Conv2d(width+9+8+4+4+4, width, 3, padding=1)
        self.high = nn.Sequential(*(DilatedBlock(width, d) for d in (1, 2, 4, 8)))
        self.decode = nn.Sequential(nn.Conv2d(4*width+9+8+4+4+4, width, 3, padding=1),
                                    Block(width), Block(width))
        self.hour = nn.Embedding(24, width)
        self.utc_gate = nn.Sequential(nn.Linear(width+1, 2*width), nn.Sigmoid())
        self.thermo = nn.Conv2d(width, 2, 1)
        self.uv = nn.Conv2d(width, 2, 1)
        for head in (self.thermo, self.uv):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, features, static, grid, base, dynamic, hour, clim, mu, sd, denom):
        n = len(features)
        low = self.stem(features)
        mid = self.down(low)
        neck = F.interpolate(self.neck(mid), size=(18, 9), mode='bilinear', align_corners=True)
        seq = neck.flatten(2).transpose(1, 2)
        norm = self.attn_norm(seq)
        neck = (seq + self.attn(norm, norm, norm, need_weights=False)[0]).transpose(1, 2).reshape(n, -1, 18, 9)
        sampled = F.grid_sample(neck, grid.expand(n, -1, -1, -1),
                                padding_mode='border', align_corners=True)
        skip_mid = F.interpolate(mid, size=(70, 35), mode='bilinear', align_corners=True)
        low_high = F.interpolate(low, size=(70, 35), mode='bilinear', align_corners=True)
        base_norm = ((base - mu) / sd).permute(0, 3, 1, 2)
        clim_delta = ((clim[hour] - base) / denom).permute(0, 3, 1, 2)
        physical = (static.expand(n, -1, -1, -1), self.map.expand(n, -1, -1, -1),
                    dynamic, base_norm, clim_delta)
        high = self.high(self.high_input(torch.cat((low_high, *physical), 1)))
        decoded = self.up(torch.cat((sampled, skip_mid), 1))
        gate = self.utc_gate(torch.cat((self.hour(hour), (hour == 0).float()[:, None]), 1))
        decoded = self.decode(torch.cat((decoded * gate[:, :, None, None], high, low_high, *physical), 1))
        return torch.cat((self.thermo(decoded), self.uv(decoded)), 1).permute(0, 2, 3, 1)
