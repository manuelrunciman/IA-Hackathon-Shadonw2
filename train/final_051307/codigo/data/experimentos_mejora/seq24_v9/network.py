"""Shared hourly U-Net, two spatial skips and nonperiodic dilated temporal neck."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.dw = nn.Conv2d(c, c, 5, padding=2, groups=c)
        self.pw = nn.Sequential(nn.Conv2d(c, 2*c, 1), nn.GELU(), nn.Conv2d(2*c, c, 1))

    def forward(self, x):
        return x + .3*self.pw(self.dw(self.norm(x)))


class Temporal(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(c, c, 3, dilation=d, groups=c) for d in (1, 2, 4, 8))
        self.mix = nn.Conv1d(c, c, 1)

    def forward(self, x):
        # x: 24,C,H,W. Each spatial position is an independent 24-hour series.
        h, w = x.shape[-2:]
        z = x.permute(2, 3, 1, 0).reshape(h*w, x.shape[1], 24)
        for conv, d in zip(self.layers, (1, 2, 4, 8)):
            z = z + .2*F.gelu(conv(F.pad(z, (d, d), mode='replicate')))
        return self.mix(z).reshape(h, w, x.shape[1], 24).permute(3, 2, 0, 1)


class Net(nn.Module):
    def __init__(self, width=64, checkpointing=False):
        super().__init__()
        c = width
        self.checkpointing = checkpointing
        self.stem = nn.Sequential(nn.Conv2d(7, c, 3, padding=1), Block(c), Block(c))
        self.down1 = nn.Sequential(nn.Conv2d(c, 2*c, 3, 2, 1), Block(2*c), Block(2*c))
        self.down2 = nn.Sequential(nn.Conv2d(2*c, 4*c, 3, 2, 1), Block(4*c), Block(4*c))
        self.temporal = Temporal(4*c)
        self.up1 = nn.Sequential(nn.Conv2d(6*c, 2*c, 3, padding=1), Block(2*c), Block(2*c))
        self.up2 = nn.Sequential(nn.Conv2d(3*c, c, 3, padding=1), Block(c), Block(c))
        self.fine = nn.Sequential(nn.Conv2d(c+6+4, c, 3, padding=1), Block(c), Block(c))
        self.head = nn.Conv2d(c, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def stage(self, module, *args):
        if self.checkpointing and self.training:
            return checkpoint(lambda *xs: module(torch.cat(xs, 1) if len(xs) > 1 else xs[0]),
                              *args, use_reentrant=False)
        return module(torch.cat(args, 1) if len(args) > 1 else args[0])

    def forward(self, coarse, base, static, grid):
        assert coarse.shape == (24, 7, 17, 13) and base.shape == (24, 4, 70, 35)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            low = self.stage(self.stem, coarse)
            mid = self.stage(self.down1, low)
            neck = self.stage(self.down2, mid)
            neck = self.stage(self.temporal, neck)
            midout = self.stage(self.up1, F.interpolate(neck, size=mid.shape[-2:], mode='bilinear', align_corners=False), mid)
            lowout = self.stage(self.up2, F.interpolate(midout, size=low.shape[-2:], mode='bilinear', align_corners=False), low)
            fine = F.grid_sample(lowout, grid.expand(24, -1, -1, -1),
                                 align_corners=True, padding_mode='border')
            fine = self.stage(self.fine, fine, static.expand(24, -1, -1, -1),
                              (base/torch.tensor((100., 300., 20., 20.), device=base.device)[None, :, None, None]))
        with torch.amp.autocast('cuda', enabled=False):
            delta = self.head(fine.float())
            td = base[:, 0] + delta[:, 0]
            temp = base[:, 1] + delta[:, 1]
            # Magnus in log space, preventing overflow when dew point approaches dry limit.
            tdc, tc = td-273.15, temp-273.15
            log_rh = 17.62*tdc/(243.12+tdc).clamp(min=1.) - 17.62*tc/(243.12+tc).clamp(min=1.)
            rh = (100.*torch.exp(log_rh.clamp(-20., 0.))).clamp(0., 100.)
            return torch.stack((rh, temp, base[:, 2]+delta[:, 2], base[:, 3]+delta[:, 3]), 1)
