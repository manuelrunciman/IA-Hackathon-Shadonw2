"""
shadonw · Modelo en la app (T05): cargar los pesos de models/ y predecir IGUAL que el notebook.

    from modelo import cargar
    m = cargar(static=dict(np.load("data/static.npz")))        # una vez al arrancar la app
    Y, tiempos = m.predecir(X, times)                          # X, times = get_gfs_forecast(...)
    # Y: (N, 70, 35, 4)  RH %, T K, U m/s, V m/s · fila 0 = SUR

`models/model_final.pt` lo guarda train/submission_notebook.ipynb y trae:
    states  : pesos de la red, uno por semilla (se promedian, como en la submission)
    cfg     : hiperparámetros (width, dil, base, use_clim, ...)
    lags    : horas del GFS que entran (Gracia [2, 1, 0]; E1 [2, 1, 0, -1, -2])
    MU, SD, YMU, YSD, CLIM, ASD, RSD, LAPSE, DD : normalización y física calculadas en el entrenamiento

IMPORTANTE: las clases Block y Net son copia exacta del notebook. Si el notebook cambia la
arquitectura, hay que cambiarla aquí también (si no, load_state_dict falla).
"""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from config import PESOS


# ---------------------------------------------------------------------------
# Contexto: todo lo que el notebook tenía como variables globales
# ---------------------------------------------------------------------------
class Contexto:
    def __init__(self, ck, static, dev="cpu"):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.cfg, self.lags = ck["cfg"], list(ck.get("lags", [2, 1, 0]))
        self.T0 = self.lags.index(0)
        for k in ("MU", "SD", "CLIM", "ASD", "RSD", "YMU", "YSD", "LAPSE", "DD"):
            setattr(self, k, ck[k].to(dev).float())

        glat, glon = static["gfs_lats"], static["gfs_lons"]
        wlat, wlon = static["wrf_lats"], static["wrf_lons"]
        LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        self.GRID = t(np.stack([gx, gy], -1)[None])                  # (1,70,35,2)

        dem = static["dem"]
        dn = (dem - dem.mean()) / dem.std()
        rel = dem - gaussian_filter(dem, 3); rel = rel / rel.std()
        g0, g1 = np.gradient(dn); g0 = g0 / g0.std(); g1 = g1 / g1.std()
        rel1 = dem - gaussian_filter(dem, 1); rel1 = rel1 / rel1.std()
        rel8 = dem - gaussian_filter(dem, 8); rel8 = rel8 / rel8.std()
        self.STAT = t(np.stack([dn, rel, g0, g1, rel1, rel8]))[None]  # (1,6,70,35)
        self.G0, self.G1 = t(g0)[None, None], t(g1)[None, None]

    def interp(self, x):                 # (B,17,13,4) -> (B,70,35,4) bilineal
        f = x.permute(0, 3, 1, 2)
        f = F.grid_sample(f, self.GRID.expand(x.shape[0], -1, -1, -1), mode="bilinear",
                          align_corners=True, padding_mode="border")
        return f.permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# Red: copia del notebook (los globals pasan a self.c)
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(s, w, d):
        super().__init__()
        s.n1 = nn.GroupNorm(8, w); s.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d)
        s.n2 = nn.GroupNorm(8, w); s.c2 = nn.Conv2d(w, w, 3, padding=1)

    def forward(s, x):
        return x + s.c2(F.gelu(s.n2(s.c1(F.gelu(s.n1(x))))))


class Net(nn.Module):
    def __init__(s, c, w=64):
        super().__init__()
        s.__dict__["c"] = c              # contexto fuera de state_dict
        nl = len(c.lags)
        s.enc = nn.Sequential(nn.Conv2d(4 * nl + 2, w, 3, padding=1), nn.GELU(),
                              nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        s.head = nn.Conv2d(w + 26, w, 3, padding=1)
        s.blocks = nn.Sequential(*[Block(w, d) for d in c.cfg["dil"]])
        s.out = nn.Conv2d(w, 4, 1)

    def forward(s, w, h):                # w físico (B,len(lags),17,13,4), h long (B,)
        c, B, nl = s.c, w.shape[0], len(s.c.lags)
        x = ((w - c.MU) / c.SD).permute(0, 1, 4, 2, 3).reshape(B, 4 * nl, 17, 13)
        ang = 2 * math.pi * h.float() / 24
        hh = torch.stack([ang.sin(), ang.cos()], 1)[..., None, None]
        f = s.enc(torch.cat([x, hh.expand(B, 2, 17, 13)], 1))
        f = F.grid_sample(f, c.GRID.expand(B, -1, -1, -1), align_corners=True)
        ig = ((c.interp(w[:, c.T0]) - c.YMU) / c.YSD).permute(0, 3, 1, 2)
        cl = ((c.CLIM[h] - c.YMU) / c.YSD).permute(0, 3, 1, 2) * c.cfg.get("use_clim", 1)
        iw = c.interp(w[:, c.T0])[..., 2:4].permute(0, 3, 1, 2)
        up = (iw[:, :1] * c.G1 + iw[:, 1:] * c.G0) / 3
        cr = (-iw[:, :1] * c.G0 + iw[:, 1:] * c.G1) / 3
        z = torch.cat([f, c.STAT.expand(B, -1, -1, -1), cl, ig, up, cr,
                       s.static.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        return s.out(s.blocks(s.head(z))).permute(0, 2, 3, 1)


def phys(c, model, w, h):                # salida de la red -> unidades físicas
    out = model(w, h)
    if c.cfg["base"] == "gfs":
        base = c.interp(w[:, c.T0])
        corr = torch.zeros_like(base); corr[..., 1] = c.LAPSE[h][:, None, None] * c.DD
        return base + corr + out * c.RSD
    return c.CLIM[h] + out * c.ASD


# ---------------------------------------------------------------------------
# Preparación del GFS (igual que windows() del notebook)
# ---------------------------------------------------------------------------
def ventanas(X, times, lags):
    """(H,17,13,4) -> (H,len(lags),17,13,4). Si falta una hora de la ventana, se usa la hora t."""
    ts = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag))
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def horas_utc(times):
    return np.array([int(str(k)[-2:]) for k in times])


class Modelo:
    def __init__(self, ck, static, dev="cpu", version=None):
        self.c = Contexto(ck, static, dev)
        self.dev = dev
        self.version = version
        self.redes = []
        for sd in ck["states"]:
            net = Net(self.c, self.c.cfg["width"]).to(dev)
            net.load_state_dict(sd)
            self.redes.append(net.eval())

    @torch.no_grad()
    def predecir_ventanas(self, W, H, bs=64):
        """W: (N,len(lags),17,13,4) físico · H: (N,) hora UTC -> (N,70,35,4)"""
        W = torch.as_tensor(W, dtype=torch.float32, device=self.dev)
        H = torch.as_tensor(H, dtype=torch.long, device=self.dev)
        out = []
        for s in range(0, len(W), bs):
            w, h = W[s:s + bs], H[s:s + bs]
            out.append(torch.stack([phys(self.c, m, w, h) for m in self.redes]).mean(0).cpu())
        P = torch.cat(out).numpy()
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        return P

    def predecir(self, X, times):
        """X: (H,17,13,4) de get_gfs_forecast, times 'YYYYMMDDHH' UTC -> (Y (H,70,35,4), times)"""
        W = ventanas(X, times, self.c.lags)
        return self.predecir_ventanas(W, horas_utc(times)), np.asarray(times)


def cargar(static, ruta=PESOS, dev="cpu", version=None):
    """Lee model_final.pt y arma las redes listas para predecir."""
    ck = torch.load(ruta, map_location=dev, weights_only=False)
    return Modelo(ck, static, dev, version)
