"""Hourly, orientation-aware features; only observed timestamps are used."""
from datetime import datetime, timedelta

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

OFFSETS = (-3, -1, 0, 1, 3)


def hours(times):
    return [datetime.strptime(str(t), "%Y%m%d%H") for t in times]


def make_features(x, times, train_mask):
    dates = hours(times)
    assert len(set(dates)) == len(dates) and all(a < b for a, b in zip(dates, dates[1:]))
    assert np.isfinite(x).all()
    pos = {t: i for i, t in enumerate(dates)}
    mu = x[train_mask].mean((0, 1, 2), dtype=np.float64).astype('float32')
    sd = np.maximum(x[train_mask].std((0, 1, 2), dtype=np.float64), 1e-5).astype('float32')
    out = np.empty((len(x), 45, 17, 13), dtype=np.float32)
    for i, t in enumerate(dates):
        layers = []
        for offset in OFFSETS:
            j = pos.get(t + timedelta(hours=offset))
            layers.extend(((x[i if j is None else j] - mu) / sd).transpose(2, 0, 1))
            layers.append(np.full((17, 13), float(j is not None), dtype=np.float32))
            layers.append(np.full((17, 13), offset / 3 if j is not None else 0, dtype=np.float32))
        # Inclusive retrospective windows; missing timestamps do not get invented.
        for span in (24, 48):
            indices = [pos[t - timedelta(hours=h)] for h in range(span + 1)
                       if t - timedelta(hours=h) in pos]
            values = x[indices, ..., :2]
            layers.extend(((values.mean(0) - mu[:2]) / sd[:2]).transpose(2, 0, 1))
            layers.extend((values.std(0) / sd[:2]).transpose(2, 0, 1))
        rh, temp, u, v = x[i].transpose(2, 0, 1)
        tc = temp - 273.15
        gamma = np.log(np.maximum(rh, 0.01) / 100) + 17.62 * tc / (243.12 + tc)
        dew = 243.12 * gamma / (17.62 - gamma)
        vpd = 6.112 * np.exp(17.62 * tc / (243.12 + tc)) * (1 - rh / 100)
        layers.extend(((dew - tc) / 20, vpd / 20))
        # Row 0 north: the east derivative is axis 1, north is -axis 0.
        for field, scale in ((rh, 50), (temp, 10)):
            north, east = np.gradient(field)
            layers.extend((east / scale, -north / scale))
        layers.append(np.hypot(u, v) / 10)
        assert len(layers) == out.shape[1]
        out[i] = np.stack(layers)
    return out, mu, sd


def static_features(st):
    dem = st['dem'].astype(np.float32)
    assert dem.shape == (70, 35) and st['wrf_lats'][0] < st['wrf_lats'][-1]
    assert st['gfs_lats'][0] > st['gfs_lats'][-1]
    north, east = np.gradient(dem, float(np.mean(np.diff(st['wrf_lats'])))*111_000,
                              float(np.mean(np.diff(st['wrf_lons'])))*111_000*np.cos(np.deg2rad(st['wrf_lats'].mean())))
    terrain = [(dem - dem.mean()) / max(dem.std(), 1),
               *( (dem - gaussian_filter(dem, s)) / (500 if s == 2 else 1000) for s in (2, 6)),
               (dem - uniform_filter(dem, 9, mode='nearest')) / 500,
               np.hypot(north, east), north, east]
    lon = np.broadcast_to((st['wrf_lons'][None, :] - st['wrf_lons'].mean()) / 2, dem.shape)
    lat = np.broadcast_to((st['wrf_lats'][:, None] - st['wrf_lats'].mean()) / 2, dem.shape)
    return np.stack([*terrain, lon, lat]).astype(np.float32)
