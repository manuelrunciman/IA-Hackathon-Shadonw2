"""Wind-only additions to the unchanged 73-column historical feature matrix."""
from datetime import datetime, timedelta

import numpy as np
import torch
from torch.nn.functional import grid_sample


def wind_features(pred, x, times, static, ids, inherited, names):
    assert inherited.shape == (len(ids) * 2450, 73) and len(names) == 73
    assert pred.shape == (len(ids), 70, 35, 4)
    coarse = np.stack(np.meshgrid(static['wrf_lons'], static['wrf_lats']), -1)
    gx = (coarse[..., 0] - static['gfs_lons'][0]) / (static['gfs_lons'][-1] - static['gfs_lons'][0]) * 2 - 1
    gy = (coarse[..., 1] - static['gfs_lats'][0]) / (static['gfs_lats'][-1] - static['gfs_lats'][0]) * 2 - 1
    grid = torch.from_numpy(np.stack((gx, gy), -1)[None].astype('float32'))

    def interp(indices):
        a = torch.from_numpy(np.ascontiguousarray(x[indices], dtype='float32')).permute(0, 3, 1, 2)
        return grid_sample(a, grid.expand(len(indices), -1, -1, -1), align_corners=True,
                           padding_mode='border').permute(0, 2, 3, 1).numpy()

    gfs = interp(ids)
    north, east = np.gradient(static['dem'].astype('float32'))
    fields = []
    added = []

    def add(name, value):
        assert np.asarray(value).shape == pred.shape[:3]
        added.append(name)
        fields.append(np.asarray(value, dtype='float32'))

    for label, source in (('pred', pred), ('gfs', gfs)):
        u, v = source[..., 2], source[..., 3]
        add(f'wind_{label}_upslope', u * east + v * north)
        add(f'wind_{label}_cross_slope', -u * north + v * east)
    for kind in ('upslope', 'cross_slope'):
        add(f'wind_diff_{kind}', fields[0 if kind == 'upslope' else 1] - fields[2 if kind == 'upslope' else 3])
    p_speed = np.hypot(pred[..., 2], pred[..., 3])
    g_speed = np.hypot(gfs[..., 2], gfs[..., 3])
    add('wind_pred_speed', p_speed)
    add('wind_gfs_speed', g_speed)
    add('wind_diff_speed', p_speed - g_speed)

    def derivative(arr, axis):
        padding = ((0, 0), (1, 1) if axis == 1 else (0, 0), (1, 1) if axis == 2 else (0, 0))
        z = np.pad(arr, padding, mode='edge')
        if axis == 1:
            return (z[:, 2:, :] - z[:, :-2, :]) * .5
        return (z[:, :, 2:] - z[:, :, :-2]) * .5

    for label, source in (('pred', pred), ('gfs', gfs)):
        u, v = source[..., 2], source[..., 3]
        add(f'wind_{label}_divergence', derivative(u, 2) + derivative(v, 1))
        add(f'wind_{label}_vorticity', derivative(v, 2) - derivative(u, 1))

    lookup = {t: k for k, t in enumerate(times)}
    assert len(lookup) == len(times)
    for offset in (-6, 6):
        indices, mask = [], []
        for i in ids:
            t = datetime.strptime(times[i], '%Y%m%d%H')
            step = 1 if offset > 0 else -1
            route = [(t + timedelta(hours=step * k)).strftime('%Y%m%d%H') for k in range(1, 7)]
            ok = all(stamp in lookup for stamp in route)
            indices.append(lookup[route[-1]] if ok else i)
            mask.append(ok)
        mask = np.asarray(mask, dtype='float32')
        add(f'wind_gfs_mask_{offset}', np.broadcast_to(mask[:, None, None], pred.shape[:3]))
        shifted = interp(np.asarray(indices))
        for j, var in ((2, 'U'), (3, 'V')):
            add(f'wind_gfs_delta_{offset}_{var}', (shifted[..., j] - gfs[..., j]) * mask[:, None, None])
    result = np.concatenate((inherited, np.stack(fields, axis=-1).reshape(-1, len(fields))), axis=1)
    assert len(added) == len(set(added)) == 19 and np.isfinite(result).all()
    assert np.array_equal(result[:, :73], inherited)
    return result, names + added
