"""Inferencia de checkpoints verificados de los notebooks originales del equipo."""

from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.n1 = nn.GroupNorm(8, width)
        self.c1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.n2 = nn.GroupNorm(8, width)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(x))))))


class Net(nn.Module):
    def __init__(self, cfg, tensors):
        super().__init__()
        self.cfg = cfg
        self.tensors = tensors
        width = cfg["width"]
        self.enc = nn.Sequential(
            nn.Conv2d(14, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.head = nn.Conv2d(width + (26 if cfg.get("rh_phys") else 22) + 2 * bool(cfg.get("doy")), width, 3, padding=1)
        self.blocks = nn.Sequential(*(Block(width, d) for d in cfg["dil"]))
        self.out = nn.Conv2d(width, 4, 1)

    def forward(self, w, h, doy=None):
        t = self.tensors
        batch = w.shape[0]
        x = ((w - t["MU"]) / t["SD"]).permute(0, 1, 4, 2, 3).reshape(batch, 12, 17, 13)
        ang = 2 * torch.pi * h.float() / 24
        hh = torch.stack([ang.sin(), ang.cos()], 1)[..., None, None]
        f = self.enc(torch.cat([x, hh.expand(batch, 2, 17, 13)], 1))
        f = F.grid_sample(f, t["GRID"].expand(batch, -1, -1, -1), align_corners=True)
        ig = ((self.interpolate(w[:, 2]) - t["YMU"]) / t["YSD"]).permute(0, 3, 1, 2)
        cl = ((t["CLIM"][h] - t["YMU"]) / t["YSD"]).permute(0, 3, 1, 2) * self.cfg.get("use_clim", 1)
        features = [f, t["STAT"].expand(batch, -1, -1, -1), cl, ig]
        if self.cfg.get("rh_phys"):
            iw = self.interpolate(w[:, 2])[..., 2:4].permute(0, 3, 1, 2)
            features += [(iw[:, :1] * t["G1"] + iw[:, 1:] * t["G0"]) / 3,
                         (-iw[:, :1] * t["G0"] + iw[:, 1:] * t["G1"]) / 3]
        z = torch.cat(features + [self.static.expand(batch, -1, -1, -1),
                                  hh.expand(batch, 2, 70, 35)], 1)
        if self.cfg.get("doy"):
            if doy is None:
                raise ValueError("Falta el día del año para el experimento estacional")
            angle = 2 * torch.pi * doy.float() / 365.25
            seasonal = torch.stack([angle.sin(), angle.cos()], 1)[..., None, None]
            z = torch.cat([z, seasonal.expand(batch, 2, 70, 35)], 1)
        return self.out(self.blocks(self.head(z))).permute(0, 2, 3, 1)

    def interpolate(self, x):
        grid = self.tensors["GRID"].expand(x.shape[0], -1, -1, -1)
        f = F.grid_sample(x.permute(0, 3, 1, 2), grid, mode="bilinear",
                          align_corners=True, padding_mode="border")
        return f.permute(0, 2, 3, 1)


class ModeloDownscaling:
    def __init__(self, checkpoint, static):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # weights_only impide que un checkpoint ejecute objetos Python arbitrarios al cargarlo.
        saved = torch.load(Path(checkpoint), map_location=self.device, weights_only=True)
        self.cfg = saved["cfg"]
        if len(saved["states"]) != len(self.cfg["seeds"]):
            raise ValueError("El número de redes no coincide con las semillas del checkpoint")
        to_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)
        self.tensors = {name: saved[name].to(self.device) for name in
                        ("MU", "SD", "CLIM", "ASD", "RSD", "YMU", "YSD", "LAPSE", "DD")}
        glat, glon = static["gfs_lats"], static["gfs_lons"]
        lat, lon = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
        gy = (lat - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (lon - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        self.tensors["GRID"] = to_t(np.stack([gx, gy], -1)[None])

        dem = static["dem"]
        dn = (dem - dem.mean()) / dem.std()
        rel = dem - gaussian_filter(dem, 3)
        rel = rel / rel.std()
        g0, g1 = np.gradient(dn)
        g0, g1 = g0 / g0.std(), g1 / g1.std()
        stat = [dn, rel, g0, g1]
        if self.cfg.get("rh_phys"):
            for radius in (1, 8):
                fine = dem - gaussian_filter(dem, radius)
                stat.append(fine / fine.std())
            self.tensors["G0"] = to_t(g0)[None, None]
            self.tensors["G1"] = to_t(g1)[None, None]
        self.tensors["STAT"] = to_t(np.stack(stat))[None]
        self.models = []
        for state in saved["states"]:
            model = Net(self.cfg, self.tensors).to(self.device)
            model.load_state_dict(state)
            self.models.append(model.eval())

    @torch.inference_mode()
    def predecir(self, windows, times, batch_size=64):
        if windows.ndim != 5 or windows.shape[1:] != (3, 17, 13, 4):
            raise ValueError("Se esperan ventanas (N, 3, 17, 13, 4)")
        if len(times) != len(windows) or not len(times):
            raise ValueError("Cada ventana necesita su hora UTC")
        out = []
        for start in range(0, len(windows), batch_size):
            w = torch.as_tensor(windows[start:start + batch_size], dtype=torch.float32, device=self.device)
            h = torch.as_tensor([int(str(t)[-2:]) for t in times[start:start + batch_size]],
                                 dtype=torch.long, device=self.device)
            doy = (torch.as_tensor([datetime.strptime(str(t), "%Y%m%d%H").timetuple().tm_yday - 1
                                    for t in times[start:start + batch_size]], device=self.device)
                   if self.cfg.get("doy") else None)
            predictions = []
            for model in self.models:
                anomaly = model(w, h, doy)
                if self.cfg["base"] == "gfs":
                    base = model.interpolate(w[:, 2])
                    corr = torch.zeros_like(base)
                    corr[..., 1] = self.tensors["LAPSE"][h][:, None, None] * self.tensors["DD"]
                    predictions.append(base + corr + anomaly * self.tensors["RSD"])
                else:
                    predictions.append(self.tensors["CLIM"][h] + anomaly * self.tensors["ASD"])
            out.append(torch.stack(predictions).mean(0).cpu())
        result = torch.cat(out).numpy()
        result[..., 0] = np.clip(result[..., 0], 0, 100)
        return result
