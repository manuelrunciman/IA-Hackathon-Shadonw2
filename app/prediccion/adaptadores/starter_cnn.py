"""Adaptador para la CNN de train/starter_notebook.ipynb.

`Net` es una copia literal de la del notebook oficial. Si tu modelo final tiene otra
arquitectura, NO edites este archivo: crea otro adaptador con una clase Predictor
(mismo __init__ y __call__) y apúntalo en models/modelo.json.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, grid, dem, w=64):
        super().__init__()
        # grid y dem son constantes fuera del state_dict (en el notebook son globales)
        self.register_buffer("grid", grid, persistent=False)
        self.register_buffer("dem", dem, persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, 4, 1))

    def forward(self, x, h):                     # x: (B,3,17,13,4), h: (B,) hora UTC
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


class Predictor:
    def __init__(self, pesos, normalizacion, est):
        glat, glon = est["gfs_lats"], est["gfs_lons"]
        lat, lon = np.meshgrid(est["wrf_lats"], est["wrf_lons"], indexing="ij")
        gy = (lat - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (lon - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
        d = est["dem"].astype(np.float32)
        dem = torch.tensor((d - d.mean()) / d.std(), dtype=torch.float32)[None, None]
        self.net = Net(grid, dem)
        self.net.load_state_dict(torch.load(pesos, map_location="cpu", weights_only=True))  # estricto
        self.net.eval()
        with np.load(normalizacion) as z:
            self.mu_x, self.sd_x = z["mu_x"], z["sd_x"]
            self.clim = torch.tensor(z["clim"], dtype=torch.float32)        # (24,70,35,4)
            self.anom_sd = torch.tensor(z["anom_sd"], dtype=torch.float32)  # (4,)

    def __call__(self, Xw, tiempos, lote=128):
        horas = torch.tensor([int(t[-2:]) for t in tiempos], dtype=torch.long)
        out = []
        with torch.no_grad():
            for s in range(0, len(Xw), lote):
                x = torch.tensor((Xw[s:s + lote] - self.mu_x) / self.sd_x, dtype=torch.float32)
                h = horas[s:s + lote]
                out.append((self.clim[h] + self.net(x, h.float()) * self.anom_sd).numpy())
        return np.concatenate(out)
