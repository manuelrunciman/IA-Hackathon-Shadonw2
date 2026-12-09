"""Four multiscale real-FFT residual blocks; FP32 spectral math and head."""
import torch
from torch import nn
from torch.nn import functional as F


class Spectral(nn.Module):
    def __init__(self, width=56, modes=6):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(2, width, width, modes, modes, 2) * .002)

    def forward(self, x):
        with torch.amp.autocast('cuda', enabled=False):
            z = F.pad(x.float(), (2, 2, 2, 2), mode='reflect')
            spectrum = torch.fft.rfft2(z, norm='ortho')
            out = torch.zeros_like(spectrum)
            m = min(self.modes, spectrum.shape[-2] // 2)
            n = min(self.modes, spectrum.shape[-1])
            weight = torch.view_as_complex(self.weight.contiguous())
            out[:, :, :m, :n] = torch.einsum('bcxy,cdxy->bdxy', spectrum[:, :, :m, :n], weight[0, :, :, :m, :n])
            out[:, :, -m:, :n] = torch.einsum('bcxy,cdxy->bdxy', spectrum[:, :, -m:, :n], weight[1, :, :, :m, :n])
            return torch.fft.irfft2(out, s=z.shape[-2:], norm='ortho')[..., 2:-2, 2:-2].to(x.dtype)


class Block(nn.Module):
    def __init__(self, width=56):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.fft = Spectral(width)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.gate = nn.Conv2d(width, width, 1)

    def forward(self, x):
        z = self.norm(x)
        return x + .25 * F.gelu(self.fft(z) + self.local(z) * torch.sigmoid(self.gate(z)))


class Net(nn.Module):
    def __init__(self, width=56):
        super().__init__()
        self.stem = nn.Conv2d(80, width, 3, padding=1)
        self.low = Block(width)
        self.mid = Block(width)
        self.fuse = nn.Conv2d(2*width+27, width, 3, padding=1)
        self.high = nn.Sequential(Block(width), Block(width))
        self.hour = nn.Embedding(24, width)
        self.gate00 = nn.Linear(width+1, width)
        self.head = nn.Conv2d(width, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, feat, stat, grid, base, dynamic, wind, hour, clim, mu, sd, denom):
        n = len(feat)
        low = self.low(self.stem(feat))
        mid = self.mid(F.avg_pool2d(low, 2, ceil_mode=True))
        low = F.grid_sample(low, grid.expand(n, -1, -1, -1), padding_mode='border', align_corners=True)
        mid = F.interpolate(mid, size=(70, 35), mode='bilinear', align_corners=True)
        bn = ((base-mu)/sd).permute(0, 3, 1, 2)
        cn = ((clim[hour]-base)/denom).permute(0, 3, 1, 2)
        z = self.fuse(torch.cat((low, mid, stat.expand(n, -1, -1, -1), dynamic,
                                 wind, bn, cn), 1))
        z = z * torch.sigmoid(self.gate00(torch.cat((self.hour(hour),
                         (hour == 0).float()[:, None]), 1)))[:, :, None, None]
        z = self.high(z)
        with torch.amp.autocast('cuda', enabled=False):
            return self.head(z.float()).permute(0, 2, 3, 1)
