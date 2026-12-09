"""Seed-42 phase 1: chronological internal selection, frozen full-preVAL3 refit, single VAL3 diagnostic."""
import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'train/mejora_v7'))
from run import CUT, Data, VARS, metrics  # noqa: E402
from v11_features import build, wind_features
from v11_model import Net
from features import make_features, static_features

SEED = 42
EPOCHS = 22
BATCH = 16
HOLD = '2024060200'
REFS = {'1B': ROOT/'data/experimentos_mejora/1B/uniform1',
        'FNO': ROOT/'data/experimentos_mejora/fno_spectral_v1/fp32_head_v2',
        'strong_v8': ROOT/'data/experimentos_mejora/strong_v8'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Dataset(Data):
    def __init__(self, full=False):
        with np.load(ROOT/'data/train.npz', allow_pickle=False) as tr, \
                np.load(ROOT/'data/static.npz', allow_pickle=False) as st:
            self.x = tr['X'].copy()
            self.y = tr['Y'].copy()
            self.times = tr['times'].astype(str)
            self.h = np.array([int(t[-2:]) for t in self.times], np.int64)
            self.train = self.times < (CUT if full else HOLD)
            self.ti = np.flatnonzero(self.train)
            self.vi = np.flatnonzero((self.times >= (CUT if full else HOLD)) &
                                     (self.times < '2024070100' if full else self.times < CUT) &
                                     (self.h % 3 == 0))
            assert len(self.ti) > 0 and len(self.vi) == 112
            assert self.times[self.vi[0]] == (CUT if full else HOLD)
            assert self.times[self.vi[-1]] == ('2024063021' if full else '2024061521')
            assert not np.intersect1d(self.ti, self.vi).size
            assert np.isfinite(self.x).all() and np.isfinite(self.y).all()
            basic, self.mu, self.sd = make_features(self.x, self.times, self.train)
            self.feat = np.concatenate((basic, build(self.x, self.times, self.mu, self.sd)), 1)
            assert self.feat.shape == (len(self.times), 80, 17, 13)
            self.stat = torch.from_numpy(static_features(st)[None]).cuda()
            self.dem_anom = torch.from_numpy((st['dem']-gaussian_filter(st['dem'], 4)).astype('float32')).cuda()
            lat, lon = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
            gy = (lat-st['gfs_lats'][0])/(st['gfs_lats'][-1]-st['gfs_lats'][0])*2-1
            gx = (lon-st['gfs_lons'][0])/(st['gfs_lons'][-1]-st['gfs_lons'][0])*2-1
            self.grid = torch.from_numpy(np.stack((gx, gy), -1)[None].astype('float32')).cuda()
        self.clim = np.stack([self.y[self.train & (self.h == k)].mean(0, dtype=np.float64)
                              for k in range(24)]).astype('float32')
        self.truth = self.y[self.vi]
        self.train_denom = np.sqrt(np.mean((self.clim[self.h[self.train]].astype('float64')-
                                            self.y[self.train].astype('float64'))**2, axis=(0, 1, 2)))
        self.denom = np.sqrt(np.mean((self.clim[self.h[self.vi]].astype('float64')-
                                      self.truth.astype('float64'))**2, axis=(0, 1, 2)))
        assert np.isfinite(self.clim).all() and np.all(self.train_denom > 0) and np.all(self.denom > 0)
        self.scale = torch.from_numpy(np.maximum(np.std(self.y[self.train]-self.clim[self.h[self.train]],
                                                       axis=(0, 1, 2)), 1e-3)).cuda()
        self.clim_gpu = torch.from_numpy(self.clim).cuda()
        self.mu_gpu = torch.from_numpy(self.mu).cuda()
        self.sd_gpu = torch.from_numpy(self.sd).cuda()
        self.denom_gpu = torch.as_tensor(self.train_denom, dtype=torch.float32, device='cuda')


def forward(net, d, ids, labels=True):
    feat, x, y, hour = d.batch(ids, with_y=labels)
    base, dynamic = d.physical(x, hour)
    wind = wind_features(x, d.grid, d.stat)
    with torch.amp.autocast('cuda', dtype=torch.float16):
        residual = net(feat, d.stat, d.grid, base, dynamic, wind, hour, d.clim_gpu,
                       d.mu_gpu, d.sd_gpu, d.denom_gpu)
    with torch.amp.autocast('cuda', enabled=False):
        pred = base + residual*d.scale
    return pred, base, y


@torch.no_grad()
def predict(net, d):
    net.eval()
    return np.concatenate([forward(net, d, d.vi[i:i+BATCH], False)[0].cpu().numpy()
                           for i in range(0, len(d.vi), BATCH)])


def seed():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def init(d, epochs):
    seed()
    net = Net().cuda()
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    steps = (len(d.ti)+BATCH-1)//BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=steps*epochs)
    scaler = torch.amp.GradScaler('cuda')
    return net, ema, opt, schedule, scaler, steps


def epoch(net, ema, opt, schedule, scaler, d, rng, step):
    net.train()
    losses = []
    order = rng.permutation(d.ti)
    for offset in range(0, len(d.ti), BATCH):
        ids = order[offset:offset+BATCH]
        pred, _, y = forward(net, d, ids)
        with torch.amp.autocast('cuda', enabled=False):
            loss = torch.sqrt((((pred-y)/d.denom_gpu)**2).mean((0, 1, 2))+1e-6).mean()
        assert bool(torch.isfinite(loss)) and bool(torch.isfinite(pred).all())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        old = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        assert scaler.get_scale() >= old, 'skipped AMP step'
        schedule.step()
        step += 1
        decay = min(.995, (1+step)/(10+step))
        with torch.no_grad():
            for p, q in zip(net.parameters(), ema.parameters()):
                q.lerp_(p, 1-decay)
            for p, q in zip(net.buffers(), ema.buffers()):
                q.copy_(p)
        losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_reserved()/2**30
    assert peak < 2.5, f'VRAM >=2.5GiB: {peak}'
    return step, float(np.mean(losses)), peak


def training(d, epochs, name, select=False):
    net, ema, opt, schedule, scaler, steps = init(d, EPOCHS if select else max(epochs.values()))
    rng = np.random.default_rng(SEED)
    best = np.full(4, np.inf)
    chosen = np.zeros(4, dtype=int)
    history = []
    step = 0
    with torch.no_grad():
        p, base, _ = forward(net, d, d.ti[:BATCH])
        assert torch.equal(p, base), 'zero residual must reproduce physical baseline'
    for e in range(1, (EPOCHS if select else max(epochs.values()))+1):
        start = time.monotonic()
        step, loss, peak = epoch(net, ema, opt, schedule, scaler, d, rng, step)
        row = dict(epoch=e, steps=step, loss=loss, peak_reserved_GiB=peak,
                   seconds=time.monotonic()-start)
        if select:
            pv = predict(ema, d)
            scores = metrics(pv, d.truth, d.denom)
            row['holdout'] = scores
            for j, var in enumerate(VARS):
                r = scores['rmse'][var]
                if r < best[j]:
                    best[j], chosen[j] = r, e
        history.append(row)
        (HERE/f'{name}_epochs.json').write_text(json.dumps(history, indent=2))
        print(name, json.dumps(row), flush=True)
        if not select:
            for j, var in enumerate(VARS):
                if e == epochs[var]:
                    torch.save(dict(model=ema.state_dict(), epoch=e, seed=SEED, variable=var,
                                    data_sha256=sha(ROOT/'data/train.npz')),
                               HERE/f'best_{var}.pt')
    assert step == steps*(EPOCHS if select else max(epochs.values()))
    del net, ema, opt, schedule, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return dict(zip(VARS, chosen.tolist())) if select else dict(steps=step, peak_reserved_GiB=peak)


def references(d):
    result = {}
    manifest = {}
    for name, folder in REFS.items():
        ids = np.load(folder/'VAL3_times.npy', allow_pickle=False).astype(str)
        arr = np.load(folder/'VAL3.npy', allow_pickle=False)
        assert np.array_equal(ids, d.times[d.vi]) and arr.shape == d.truth.shape and np.isfinite(arr).all(), name
        result[name] = arr.astype('float64')
        manifest[name] = dict(times_sha256=sha(folder/'VAL3_times.npy'),
                              predictions_sha256=sha(folder/'VAL3.npy'))
    historical = json.loads((REFS['strong_v8']/'report.json').read_text())
    assert np.allclose(d.denom, historical['val3_denominators'], rtol=0, atol=1e-9)
    for name, expected in [('1B', .37081160636992005), ('strong_v8', .35632455957845477)]:
        assert abs(metrics(result[name], d.truth, d.denom)['score']-expected) < 1e-8
    assert abs(metrics(.8*result['1B']+.2*result['FNO'], d.truth, d.denom)['score']-
               .37575824125120516) < 1e-8, 'historical denominator/order mismatch'
    assert sha(ROOT/'data/train.npz') == json.loads((REFS['1B']/'config.json').read_text())['dataset_sha256']
    return result, manifest


def evaluate(d, manifest):
    refs, current = references(d)
    assert current == manifest
    pred = np.empty_like(d.truth)
    chosen = json.loads((HERE/'selection.json').read_text())['best_epoch']
    for j, var in enumerate(VARS):
        ck = torch.load(HERE/f'best_{var}.pt', map_location='cuda', weights_only=False)
        assert ck['epoch'] == chosen[var] and ck['seed'] == SEED
        net = Net().cuda()
        net.load_state_dict(ck['model'])
        pred[..., j] = predict(net, d)[..., j]
        del net, ck
        gc.collect()
        torch.cuda.empty_cache()
    np.save(HERE/'VAL3.npy', pred)
    np.save(HERE/'VAL3_times.npy', d.times[d.vi])
    base = .8*refs['1B']+.2*refs['FNO']
    scope = dict(global_=np.ones(len(d.vi), bool), utc00=d.h[d.vi] == 0,
                 utc03_21=d.h[d.vi] != 0)
    assert [int(v.sum()) for v in scope.values()] == [112, 14, 98]
    variants = dict(E_base=base, v11=pred, blend_90_10=.9*base+.1*pred,
                    blend_85_15=.85*base+.15*pred, B_1B=refs['1B'], strong_v8=refs['strong_v8'])
    table = {k: {s: metrics(p, d.truth, d.denom, m) for s, m in scope.items()}
             for k, p in variants.items()}
    correlations = {name: {var: float(np.corrcoef((pred[..., j]-d.truth[..., j]).ravel(),
                                                     (arr[..., j]-d.truth[..., j]).ravel())[0, 1])
                           for j, var in enumerate(VARS)} for name, arr in refs.items()}
    gates = {}
    for name in ('blend_90_10', 'blend_85_15'):
        gates[name] = dict(all_four_global_rmse_improve=all(
            table[name]['global_']['rmse'][var] < table['E_base']['global_']['rmse'][var] for var in VARS),
            all_four_utc00_rmse_no_degrade=all(
                table[name]['utc00']['rmse'][var] <= table['E_base']['utc00']['rmse'][var] for var in VARS),
            global_score_gain_above_0025=(table[name]['global_']['score']-
                                          table['E_base']['global_']['score']) > .0025)
    report = dict(seed=SEED, denominator=d.denom.tolist(), counts={k: int(v.sum()) for k, v in scope.items()},
                  table=table, pearson_residual=correlations, gates=gates,
                  recommend_phaseB=any(all(g.values()) for g in gates.values()),
                  evidence=manifest, val3_sha256=sha(HERE/'VAL3.npy'),
                  caveat='VAL3 was explored by prior experiments; not an independent test or Kaggle result.')
    (HERE/'report.json').write_text(json.dumps(report, indent=2))
    print('REPORT', json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('preflight', 'train'))
    args = parser.parse_args()
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1' and torch.cuda.is_available()
    assert torch.cuda.get_device_name(0).startswith('NVIDIA GeForce RTX 3050')
    assert not (HERE/'report.json').exists() and not (HERE/'VAL3.npy').exists()
    if args.stage == 'preflight':
        assert not (HERE/'preflight.json').exists()
        d = Dataset()
        count = sum(p.numel() for p in Net().parameters())
        assert 2_000_000 <= count <= 3_000_000, count
        assert d.times[d.ti[-1]] < HOLD and d.times[d.vi[-1]] < CUT
        net, ema, opt, schedule, scaler, steps = init(d, EPOCHS)
        with torch.no_grad():
            p, b, _ = forward(net, d, d.ti[:BATCH])
            assert torch.equal(p, b)
        start = time.monotonic()
        step, loss, peak = epoch(net, ema, opt, schedule, scaler, d, np.random.default_rng(SEED), 0)
        assert step == steps and steps*EPOCHS > 3000
        row = dict(seed=SEED, parameters=count, train_rows=len(d.ti), holdout_rows=len(d.vi),
                   steps_per_epoch=steps, total_steps=steps*EPOCHS, first_holdout=d.times[d.vi[0]],
                   last_holdout=d.times[d.vi[-1]], peak_reserved_GiB=peak,
                   peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                   finite_grads=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters()),
                   loss=loss, seconds=time.monotonic()-start,
                   training_denominator=d.train_denom.tolist(), dataset_sha256=sha(ROOT/'data/train.npz'))
        assert row['finite_grads'] and row['peak_allocated_GiB'] < 2.5
        (HERE/'preflight.json').write_text(json.dumps(row, indent=2))
        print('PREFLIGHT', json.dumps(row), flush=True)
        del net, ema, opt, schedule, scaler, d
        gc.collect()
        torch.cuda.empty_cache()
    else:
        assert not (HERE/'selection.json').exists() and not (HERE/'holdout_epochs.json').exists()
        pre = json.loads((HERE/'preflight.json').read_text())
        assert pre['dataset_sha256'] == sha(ROOT/'data/train.npz') and pre['total_steps'] > 3000
        d = Dataset()
        assert len(d.ti) == pre['train_rows'] and np.allclose(d.train_denom, pre['training_denominator'])
        chosen = training(d, EPOCHS, 'holdout', select=True)
        assert min(chosen.values()) > 0
        (HERE/'selection.json').write_text(json.dumps(dict(best_epoch=chosen, seed=SEED,
            selection='Internal chronological 2024060200..2024061521; VAL3 never used'), indent=2))
        del d
        gc.collect()
        torch.cuda.empty_cache()
        d = Dataset(full=True)
        refs, manifest = references(d)
        del refs
        training(d, chosen, 'refit')
        evaluate(d, manifest)


if __name__ == '__main__':
    main()
