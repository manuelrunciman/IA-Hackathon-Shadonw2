"""Compact residual ConvNeXt U-Net on the 1B physical baseline."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.dw = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.pw = nn.Sequential(nn.Conv2d(width, 4*width, 1), nn.GELU(),
                                nn.Conv2d(4*width, width, 1))

    def forward(self, x):
        return x + .3*self.pw(self.dw(self.norm(x)))


class Net(nn.Module):
    def __init__(self, width=56):
        super().__init__()
        self.map = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.stem = nn.Sequential(nn.Conv2d(80, width, 3, padding=1), Block(width), Block(width))
        self.down = nn.Sequential(nn.Conv2d(width, 2*width, 3, stride=2, padding=1),
                                  Block(2*width), Block(2*width))
        self.neck = nn.Sequential(nn.Conv2d(2*width, 4*width, 3, padding=1),
                                  Block(4*width), Block(4*width), Block(4*width))
        self.up = nn.Sequential(nn.Conv2d(6*width, 2*width, 3, padding=1), Block(2*width))
        self.decode = nn.Sequential(nn.Conv2d(3*width+35, width, 3, padding=1),
                                    Block(width), Block(width))
        self.hour = nn.Embedding(24, width)
        self.gate = nn.Sequential(nn.Linear(width+1, 2*width), nn.Sigmoid())
        self.head = nn.Conv2d(width, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, feat, stat, grid, base, dynamic, wind, hour, clim, mu, sd, denom):
        n = len(feat)
        low = self.stem(feat)
        mid = self.down(low)
        neck = self.neck(mid)
        sampled = F.grid_sample(neck, grid.expand(n, -1, -1, -1),
                                padding_mode='border', align_corners=True)
        skip = F.interpolate(mid, size=(70, 35), mode='bilinear', align_corners=True)
        decoded = self.up(torch.cat((sampled, skip), 1))
        gate = self.gate(torch.cat((self.hour(hour), (hour == 0).float()[:, None]), 1))
        decoded = decoded * gate[:, :, None, None]
        low = F.interpolate(low, size=(70, 35), mode='bilinear', align_corners=True)
        bn = ((base-mu)/sd).permute(0, 3, 1, 2)
        cn = ((clim[hour]-base)/denom).permute(0, 3, 1, 2)
        decoded = self.decode(torch.cat((decoded, low, stat.expand(n, -1, -1, -1),
                                         self.map.expand(n, -1, -1, -1), dynamic,
                                         wind, bn, cn), 1))
        # Head and physical residual arithmetic remain FP32, not autocast FP16.
        with torch.amp.autocast('cuda', enabled=False):
            return self.head(decoded.float()).permute(0, 2, 3, 1)
