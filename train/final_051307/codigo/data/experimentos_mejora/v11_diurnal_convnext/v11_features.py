"""GFS-only context; no WRF targets or future labels enter any feature."""
from datetime import datetime, timedelta

import numpy as np
import torch
from torch.nn import functional as F


def build(x, times, mu, sd):
    dates = [datetime.strptime(t, '%Y%m%d%H') for t in times]
    pos = {t: i for i, t in enumerate(dates)}
    assert len(pos) == len(dates) and all(a < b for a, b in zip(dates, dates[1:]))
    extra = np.zeros((len(x), 35, 17, 13), dtype=np.float32)
    for i, t in enumerate(dates):
        layers = []
        for shift in (-12, -6, 6, 12):
            j = pos.get(t + timedelta(hours=shift))
            if j is None:
                layers.extend([np.zeros((17, 13), np.float32) for _ in range(6)])
            else:
                layers.extend(((x[j]-mu)/sd).transpose(2, 0, 1))
                layers.extend((np.ones((17, 13), np.float32),
                               np.full((17, 13), shift/12, np.float32)))
        day = [pos[t.replace(hour=h)] for h in range(24) if t.replace(hour=h) in pos]
        values = x[day, ..., :2]
        for op in (np.mean, np.min, np.max):
            v = op(values, axis=0)
            layers.extend(((v-mu[:2])/sd[:2]).transpose(2, 0, 1))
        layers.extend(((np.max(values, axis=0)-np.min(values, axis=0))/sd[:2]).transpose(2, 0, 1))
        rh = np.clip(x[i, ..., 0].astype(np.float32), .01, 100)
        c = x[i, ..., 1].astype(np.float32)-np.float32(273.15)
        gamma = np.log(rh/100) + 17.62*c/(243.12+c)
        td = 243.12*gamma/(17.62-gamma)
        vpd = 6.112*np.exp(17.62*c/(243.12+c))*(1-rh/100)
        past = [pos[t-timedelta(hours=h)] for h in range(49) if t-timedelta(hours=h) in pos]
        # Retrospective drought uses only the observed GFS RH, never future WRF labels.
        drought = np.mean((100-np.clip(x[past, ..., 0], 0, 100))/100, axis=0)
        layers.extend((td/30, vpd/20, drought.astype(np.float32)))
        assert len(layers) == 35
        extra[i] = np.stack(layers)
    assert np.isfinite(extra).all()
    return extra


def wind_features(x, grid, stat):
    with torch.amp.autocast('cuda', enabled=False):
        coarse = F.grid_sample(x.float().permute(0, 3, 1, 2),
                               grid.expand(len(x), -1, -1, -1),
                               padding_mode='border', align_corners=True)
        u, v = coarse[:, 2], coarse[:, 3]
        north, east = stat[0, 5], stat[0, 6]
        norm = torch.hypot(north, east).clamp_min(1e-4)
        upslope = (u*east+v*north)/norm
        cross = (v*east-u*north)/norm
        # WRF rows ascend northward; columns ascend eastward.
        dy = torch.gradient(v, dim=1)[0]
        dx = torch.gradient(u, dim=2)[0]
        vort = torch.gradient(v, dim=2)[0]-torch.gradient(u, dim=1)[0]
        return torch.stack((upslope/10, cross/10, torch.hypot(u, v)/10,
                            (dx+dy)/5, vort/5, upslope*stat[0, 1]/10), 1)
