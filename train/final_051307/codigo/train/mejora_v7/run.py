"""Phase 1 only: train two fixed-seed samplers and compare VAL3 OOF locally."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F

from features import make_features, static_features
from model import Net

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/experimentos_mejora'
OLD = ROOT / 'data/experimentos/scheduler_v6_cmp_20261202/bs32'
VARS = ('RH', 'T', 'U', 'V')
CUT = '2024061600'
SEED = 20261203


def metrics(pred, target, denom, select=None):
    if select is not None:
        pred, target = pred[select], target[select]
    rmse = np.sqrt(np.mean((pred.astype('float64') - target.astype('float64')) ** 2, axis=(0, 1, 2)))
    return dict(score=float(1 - np.mean(rmse / denom)), rmse=dict(zip(VARS, rmse.tolist())))


def seed_all():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False


class Data:
    def __init__(self):
        with np.load(ROOT / 'data/train.npz') as tr, np.load(ROOT / 'data/static.npz') as st:
            self.x = tr['X'].copy()
            self.y = tr['Y'].copy()
            self.times = tr['times'].astype(str)
            self.train = self.times < CUT
            self.val = (self.times >= CUT) & (np.array([int(t[-2:]) for t in self.times]) % 3 == 0)
            self.vi = np.flatnonzero(self.val)
            self.ti = np.flatnonzero(self.train)
            assert len(self.vi) == 112 and self.y.shape[1:] == (70, 35, 4)
            assert self.x.shape[1:] == (17, 13, 4)
            assert np.isfinite(self.y).all() and np.isfinite(self.x).all()
            self.h = np.array([int(t[-2:]) for t in self.times], dtype=np.int64)
            self.feat, self.mu, self.sd = make_features(self.x, self.times, self.train)
            stat = static_features(st)
            self.stat = torch.from_numpy(stat[None]).cuda()
            self.dem_anom = torch.from_numpy((st['dem'] - gaussian_filter(st['dem'], 4)).astype('float32')).cuda()
            lat, lon = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
            gy = (lat - st['gfs_lats'][0]) / (st['gfs_lats'][-1] - st['gfs_lats'][0]) * 2 - 1
            gx = (lon - st['gfs_lons'][0]) / (st['gfs_lons'][-1] - st['gfs_lons'][0]) * 2 - 1
            self.grid = torch.from_numpy(np.stack((gx, gy), -1)[None].astype('float32')).cuda()
        self.clim = np.stack([self.y[self.train & (self.h == k)].mean(0, dtype=np.float64)
                              for k in range(24)]).astype('float32')
        assert np.isfinite(self.clim).all()
        self.truth = self.y[self.vi]
        self.denom = np.sqrt(np.mean((self.clim[self.h[self.vi]].astype('float64') - self.truth) ** 2,
                                     axis=(0, 1, 2)))
        assert np.all(self.denom > 0)
        self.train_denom = np.sqrt(np.mean((self.clim[self.h[self.train]].astype('float64')
                                           - self.y[self.train].astype('float64')) ** 2,
                                           axis=(0, 1, 2)))
        assert np.all(self.train_denom > 0)
        # Constant unit scale fitted on training only, never on VAL3 labels.
        self.scale = torch.from_numpy(np.maximum(np.std(self.y[self.train] - self.clim[self.h[self.train]],
                                                       axis=(0, 1, 2)), 1e-3)).cuda()
        self.baseline = metrics(self.clim[self.h[self.vi]], self.truth, self.denom)

    def batch(self, ids, with_y=True):
        f = torch.from_numpy(self.feat[ids]).cuda()
        x = torch.from_numpy(self.x[ids]).cuda()
        y = torch.from_numpy(self.y[ids]).cuda() if with_y else None
        h = torch.from_numpy(self.h[ids]).cuda()
        return f, x, y, h

    def physical(self, x, h):
        # Physical baseline and all loss arithmetic must stay fp32 under AMP.
        with torch.amp.autocast('cuda', enabled=False):
            coarse = F.grid_sample(x.permute(0, 3, 1, 2).float(), self.grid.expand(len(x), -1, -1, -1),
                                   align_corners=True, padding_mode='border').permute(0, 2, 3, 1)
            base = coarse.clone()
            original = coarse[..., 1]
            corrected = original - getattr(self, 'lapse', 0.0065) * self.dem_anom[None]
            def es(t):
                c = t - 273.15
                return 6.112 * torch.exp(17.62 * c / (243.12 + c))
            base[..., 0] = torch.clamp(coarse[..., 0] * es(original) / es(corrected), 0, 100)
            base[..., 1] = corrected
            north, east = self.stat[0, 5], self.stat[0, 6]
            angle = h.float() * (2 * torch.pi / 24)
            ins = north[None] * torch.cos(angle)[:, None, None] + east[None] * torch.sin(angle)[:, None, None]
            wind = base[..., 2] * east + base[..., 3] * north
            dynamic = torch.stack((ins, wind, torch.sin(angle)[:, None, None].expand_as(ins),
                                   torch.cos(angle)[:, None, None].expand_as(ins)), 1)
            return base, dynamic


@torch.no_grad()
def predict(model, d):
    model.eval()
    result = []
    for ids in np.array_split(d.vi, (len(d.vi) + 15)//16):
        f, x, _, h = d.batch(ids, with_y=False)
        base, dynamic = d.physical(x, h)
        with torch.amp.autocast('cuda'):
            residual = model(f, d.stat, d.grid, base, dynamic, h)
        pred = base + residual.float() * d.scale
        pred[..., 0].clamp_(0, 100)
        result.append(pred.cpu().numpy())
    return np.concatenate(result)


def train_one(d, label, epochs, preflight=False, width=32):
    seed_all()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Net(width).cuda()
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler('cuda')
    rng = np.random.default_rng(SEED)
    best = np.full(4, np.inf)
    best_epoch = np.zeros(4, dtype=int)
    best_pred = np.empty_like(d.truth)
    log = []
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        order = d.ti if label == 'A' else np.concatenate((d.ti,
            d.ti[np.array([int(t[4:6]) in (5, 6) for t in d.times[d.ti]])]))
        order = rng.permutation(order)
        for ids in (order[i:i+16] for i in range(0, len(order), 16)):
            f, x, y, h = d.batch(ids)
            base, dynamic = d.physical(x, h)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                residual = model(f, d.stat, d.grid, base, dynamic, h)
            pred = base + residual.float() * d.scale
            # RMSE across samples and pixels, per variable; exactly the competition reduction.
            loss = torch.sqrt((pred - y).square().mean((0, 1, 2)) + 1e-12).div(
                torch.as_tensor(d.train_denom, dtype=torch.float32, device='cuda')).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for p, q in zip(model.parameters(), ema.parameters()):
                    q.lerp_(p, .005)
                for p, q in zip(model.buffers(), ema.buffers()):
                    q.copy_(p)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        if allocated >= 3.4 or reserved >= 3.4:
            raise RuntimeError(f'VRAM exceeded cap: allocated={allocated:.3f} reserved={reserved:.3f} GiB')
        if preflight:
            result = dict(epoch_seconds=elapsed, peak_allocated_GiB=allocated,
                          peak_reserved_GiB=reserved, estimated_96_epochs_minutes=elapsed*96/60)
            (OUT / 'preflight.json').write_text(json.dumps(result, indent=2))
            print('PREFLIGHT', json.dumps(result), flush=True)
            del model, ema, opt
            torch.cuda.empty_cache()
            return elapsed
        pv = predict(ema, d)
        score = metrics(pv, d.truth, d.denom)
        current = np.array(list(score['rmse'].values()))
        for j, var in enumerate(VARS):
            if current[j] < best[j]:
                best[j] = current[j]
                best_epoch[j] = epoch
                best_pred[..., j] = pv[..., j]
                torch.save(dict(epoch=epoch, variable=var, model=ema.state_dict(), width=width,
                                seed=SEED, mu=d.mu, sd=d.sd, scale=d.scale.cpu(),
                                split=CUT), OUT / f'{label}_best_{var}.pt')
        row = dict(epoch=epoch, elapsed_seconds=elapsed, val=score,
                   peak_allocated_GiB=allocated, peak_reserved_GiB=reserved)
        log.append(row)
        if epoch == 1 or epoch % 24 == 0 or epoch == epochs:
            print(label, json.dumps(row), flush=True)
        (OUT / f'{label}_epochs.json').write_text(json.dumps(log, indent=2))
    assert np.isfinite(best_pred).all()
    np.save(OUT / f'{label}_VAL3.npy', best_pred)
    info = dict(label=label, best_epoch=dict(zip(VARS, best_epoch.tolist())),
                val=metrics(best_pred, d.truth, d.denom),
                blocks={'00': metrics(best_pred, d.truth, d.denom, d.h[d.vi] == 0),
                        '03-21': metrics(best_pred, d.truth, d.denom, d.h[d.vi] != 0)})
    (OUT / f'{label}_report.json').write_text(json.dumps(info, indent=2))
    del model, ema, opt
    torch.cuda.empty_cache()
    return info


def comparisons(d, winner, directory=OUT):
    config = json.loads((OLD / 'config.json').read_text())
    assert config['split'] == CUT and config['hours'] == len(d.vi)
    source = ROOT / 'data/kaggle_bances_v3/notebook4245203b04.ipynb'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == config['original_sha256']
    original = []
    for name, seeds in (('A_unet96', (0, 1)), ('A_dil128', (10, 11)),
                        ('S_noclim', (20, 21)), ('L_ctx_long', (30, 31))):
        for seed in seeds:
            arr = np.load(OLD / f'original_{name}_s{seed}.npy', allow_pickle=False)
            assert arr.shape == d.truth.shape and np.isfinite(arr).all()
            original.append(arr.astype(np.float64))
    original = np.stack(original)
    weights = np.repeat(np.array(config['variable_weights'], dtype=np.float64)/2, 2, axis=0)
    assert np.allclose(weights.sum(axis=0), 1)
    baseline = np.einsum('mnhwv,mv->nhwv', original, weights)
    baseline[..., 0] = np.clip(baseline[..., 0], 0, 100)
    new = np.load(directory / f'{winner}_VAL3.npy', allow_pickle=False).astype(np.float64)
    assert new.shape == baseline.shape
    def summary(p):
        return dict(overall=metrics(p, d.truth, d.denom),
                    utc00=metrics(p, d.truth, d.denom, d.h[d.vi] == 0),
                    utc03_21=metrics(p, d.truth, d.denom, d.h[d.vi] != 0))
    correlation = {}
    for i, var in enumerate(VARS):
        e = (new[..., i] - d.truth[..., i]).ravel()
        correlation[var] = {}
        for j, old in enumerate(original):
            ref = (old[..., i] - d.truth[..., i]).ravel()
            correlation[var][f'original_{j}'] = float(np.corrcoef(e, ref)[0, 1])
    result = dict(new=summary(new), baseline=summary(baseline),
                  mixtures={str(w): summary((1-w)*baseline + w*new) for w in (.1, .2, .3)},
                   residual_correlations_conditional=correlation,
                   provenance='Original script uses np.flatnonzero(val & hour%3==0); source SHA and shapes verified; direct WRF orientation beats flipped. NPY files do not embed timestamps or source digests: exact correspondence cannot be independently proved, so correlations and mixtures are conditional on script provenance.',
                  original_names=[f'original_{name}_s{seed}' for name, seeds in
                                  (('A_unet96',(0,1)),('A_dil128',(10,11)),('S_noclim',(20,21)),('L_ctx_long',(30,31))) for seed in seeds])
    (directory / 'comparison.json').write_text(json.dumps(result, indent=2))
    print('COMPARISON', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--compare-only', action='store_true')
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    assert OUT.is_dir() and args.epochs > 0
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5 * 2**30
    d = Data()
    print('DATA', json.dumps(dict(train=int(d.train.sum()), val3=len(d.vi),
                    baseline=d.baseline, denominator_val3=d.denom.tolist(),
                    denominator_training=d.train_denom.tolist(),
                    first=d.times[d.vi[0]], last=d.times[d.vi[-1]])), flush=True)
    if args.preflight:
        train_one(d, 'A', 1, preflight=True)
        return
    if args.compare_only:
        winner = json.loads((OUT / 'selection.json').read_text())['winner']
        assert winner in ('A', 'B')
        comparisons(d, winner)
        return
    a = train_one(d, 'A', args.epochs)
    b = train_one(d, 'B', args.epochs)
    winner = 'B' if b['val']['score'] > a['val']['score'] else 'A'
    (OUT / 'selection.json').write_text(json.dumps(dict(winner=winner, A=a, B=b,
        caution='Per-variable epochs and sampler winner chosen on VAL3; no independent holdout.'), indent=2))
    comparisons(d, winner)


if __name__ == '__main__':
    main()
