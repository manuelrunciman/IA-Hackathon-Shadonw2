"""FASE 3: full-train 1B EMA snapshots and four ID-aligned, audited submissions."""
import copy
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from features import make_features, static_features
from model_1b import Net1B
from phase1b import BATCH, EPOCHS, WIDTH, forward, setup
from run import Data, ROOT, VARS

DEST = ROOT / 'data/experimentos_mejora/fase3'
SEEDS = (42, 101, 202)
EPOCH = dict(RH=16, T=13, U=15, V=13)
COLS = ['id', *VARS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FullData(Data):
    def __init__(self, chosen_times):
        with np.load(ROOT/'data/train.npz', allow_pickle=False) as tr, \
             np.load(ROOT/'data/test.npz', allow_pickle=False) as te, \
             np.load(ROOT/'data/static.npz', allow_pickle=False) as st:
            train_x, self.y = tr['X'].copy(), tr['Y'].copy()
            train_times, test_times = tr['times'].astype(str), te['times'].astype(str)
            self.x = np.concatenate((train_x, te['X']))
            self.times = np.concatenate((train_times, test_times))
            assert train_x.shape == (2935, 17, 13, 4) and self.y.shape == (2935, 70, 35, 4)
            assert te['X'].shape == (792, 17, 13, 4) and tuple(st['vars']) == VARS
            assert np.isfinite(self.x).all() and np.isfinite(self.y).all()
            self.ti = np.arange(len(train_x))
            self.vi = len(train_x) + np.searchsorted(test_times, chosen_times)
            assert np.array_equal(self.times[self.vi], chosen_times)
            train_mask = np.arange(len(self.x)) < len(train_x)
            self.feat, self.mu, self.sd = make_features(self.x, self.times, train_mask)
            self.h = np.asarray([int(t[-2:]) for t in self.times], dtype=np.int64)
            self.stat = torch.from_numpy(static_features(st)[None]).cuda()
            self.dem_anom = torch.from_numpy(
                (st['dem']-gaussian_filter(st['dem'], 4)).astype('float32')).cuda()
            lat, lon = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
            gy = (lat-st['gfs_lats'][0])/(st['gfs_lats'][-1]-st['gfs_lats'][0])*2-1
            gx = (lon-st['gfs_lons'][0])/(st['gfs_lons'][-1]-st['gfs_lons'][0])*2-1
            self.grid = torch.from_numpy(np.stack((gx, gy), -1)[None].astype('float32')).cuda()
        self.clim = np.stack([self.y[self.h[self.ti] == k].mean(0, dtype=np.float64)
                              for k in range(24)]).astype('float32')
        self.train_denom = np.sqrt(np.mean((self.clim[self.h[self.ti]].astype('float64') -
                                            self.y.astype('float64'))**2, axis=(0, 1, 2)))
        self.scale = torch.from_numpy(np.maximum(np.std(self.y-self.clim[self.h[self.ti]],
                                                        axis=(0, 1, 2)), 1e-3)).cuda()
        assert np.isfinite(self.feat).all() and np.isfinite(self.clim).all()
        assert np.all(self.train_denom > 0) and self.feat.shape == (3727, 45, 17, 13)
        setup(self)


def inputs():
    sample_path = ROOT/'data/sample_submission.csv'
    mix_path = ROOT/'data/blend_inputs/mix32_0.70.csv'
    sample, mix = pd.read_csv(sample_path), pd.read_csv(mix_path)
    assert sample.columns.tolist() == mix.columns.tolist() == COLS
    assert len(sample) == len(mix) == 646800
    assert sample.id.is_unique and mix.id.is_unique and sample.id.equals(mix.id)
    assert np.isfinite(mix[list(VARS)].to_numpy(dtype='float64')).all()
    with np.load(ROOT/'data/test.npz', allow_pickle=False) as te:
        times = te['times'].astype(str)
    assert len(set(times)) == 792 and np.all(times[:-1] < times[1:])
    selected = times[np.asarray([int(t[-2:]) % 3 == 0 for t in times])]
    assert len(selected) == 264 and len(sample) == len(selected)*70*35
    suffix = [f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)]
    ids = sample.id.to_numpy()
    for i, t in enumerate(selected):
        assert np.array_equal(ids[i*2450:(i+1)*2450], [t+s for s in suffix]), t
    # Explicit boundary and time-grid checks: no synthetic hourly rows.
    assert selected[0] == times[0] and selected[-1] == times[-3]
    return sample, mix, selected, dict(sample_sha256=digest(sample_path),
                                        mix_sha256=digest(mix_path))


def train(d, seed, config):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Net1B(WIDTH).cuda()
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    steps = (len(d.ti)+BATCH-1)//BATCH
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=steps*EPOCHS)
    scaler = torch.amp.GradScaler('cuda')
    rng = np.random.default_rng(seed)
    log = []
    step = 0
    started = time.monotonic()
    for epoch in range(1, EPOCHS+1):
        t0 = time.monotonic()
        model.train()
        losses = []
        order = rng.permutation(d.ti)
        for offset in range(0, len(order), BATCH):
            pred, y = forward(model, d, order[offset:offset+BATCH])
            with torch.amp.autocast('cuda', enabled=False):
                loss = torch.sqrt((((pred-y)/d.denom_gpu)**2).mean((0, 1, 2))+1e-6).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Nonfinite loss seed={seed} epoch={epoch}')
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old_scale:
                raise RuntimeError(f'AMP skipped update seed={seed} epoch={epoch}')
            scheduler.step()
            step += 1
            decay = min(.995, (1+step)/(10+step))
            with torch.no_grad():
                for p, q in zip(model.parameters(), ema.parameters()):
                    q.lerp_(p, 1-decay)
                for p, q in zip(model.buffers(), ema.buffers()):
                    q.copy_(p)
            losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        row = dict(epoch=epoch, steps=step, seconds=time.monotonic()-t0,
                   train_loss_mean=float(np.mean(losses)), lr=scheduler.get_last_lr()[0],
                   peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        if max(row['peak_allocated_GiB'], row['peak_reserved_GiB']) >= 3.4:
            raise RuntimeError(f'VRAM cap exceeded: {row}')
        for var in VARS:
            if epoch == EPOCH[var]:
                path = DEST/f'seed{seed}_{var}_ema.pt'
                assert not path.exists()
                torch.save(dict(seed=seed, epoch=epoch, variable=var, ema_step=step,
                                model=ema.state_dict(), mu=d.mu, sd=d.sd, clim=d.clim,
                                scale=d.scale.cpu(), train_denom=d.train_denom,
                                config=config), path)
        log.append(row)
        (DEST/f'seed{seed}_epochs.json').write_text(json.dumps(log, indent=2))
        print('TRAIN', seed, json.dumps(row), flush=True)
    assert step == steps*EPOCHS
    elapsed = time.monotonic()-started
    del model, ema, opt, scheduler, scaler
    torch.cuda.empty_cache()
    return dict(seed=seed, seconds=elapsed, peak_allocated_GiB=row['peak_allocated_GiB'],
                peak_reserved_GiB=row['peak_reserved_GiB'], steps=step)


@torch.no_grad()
def inference(d, config):
    result = np.zeros((len(d.vi), 70, 35, 4), dtype='float64')
    snapshots = {}
    for j, var in enumerate(VARS):
        for seed in SEEDS:
            path = DEST/f'seed{seed}_{var}_ema.pt'
            ck = torch.load(path, map_location='cpu', weights_only=False)
            assert (ck['variable'], ck['seed'], ck['epoch'], ck['ema_step']) == (
                var, seed, EPOCH[var], EPOCH[var]*config['steps_per_epoch'])
            assert json.loads(json.dumps(ck['config'])) == json.loads(json.dumps(config))
            assert np.array_equal(ck['mu'], d.mu)
            assert np.array_equal(ck['sd'], d.sd) and np.array_equal(ck['clim'], d.clim)
            assert np.array_equal(ck['train_denom'], d.train_denom)
            assert torch.equal(ck['scale'], d.scale.cpu())
            model = Net1B(WIDTH).cuda()
            model.load_state_dict(ck['model'], strict=True)
            model.eval()
            chunks = []
            for offset in range(0, len(d.vi), BATCH):
                ids = d.vi[offset:offset+BATCH]
                assert len(ids) and np.array_equal(d.times[ids], d.times[d.vi][offset:offset+BATCH])
                chunks.append(forward(model, d, ids, False)[0][..., j].cpu().numpy())
            predicted = np.concatenate(chunks).astype('float64')
            assert predicted.shape == result[..., j].shape and np.isfinite(predicted).all()
            result[..., j] += predicted/len(SEEDS)
            snapshots[f'{seed}_{var}'] = dict(epoch=ck['epoch'], ema_step=ck['ema_step'],
                                                sha256=digest(path))
            del model, ck
            torch.cuda.empty_cache()
    assert np.isfinite(result).all()
    return result.reshape(-1, 4), snapshots


def comparison(new, old, mask):
    result = {}
    for j, var in enumerate(VARS):
        a, b = new[mask, j], old[mask, j]
        diff = a-b
        result[var] = dict(pearson=float(np.corrcoef(a, b)[0, 1]),
                           signed_mean=float(diff.mean()), rms=float(np.sqrt(np.mean(diff**2))),
                           v7_range=[float(a.min()), float(a.max())],
                           mix32_range=[float(b.min()), float(b.max())])
    return result


def export(sample, mix, predictions, selected, config, runs, snapshots, sources, start):
    old = mix[list(VARS)].to_numpy(dtype='float64')
    hour = np.repeat(np.asarray([int(t[-2:]) for t in selected]), 2450)
    assert hour.shape == (len(sample),) and set(hour) == set(range(0, 24, 3))
    weights = {'pred_v7_1b_solo.csv': np.ones(4),
               'blend_mix32_85_v7_15.csv': np.full(4, .15),
               'blend_mix32_75_v7_25.csv': np.full(4, .25),
               'blend_mix32_v7_por_var.csv': np.asarray([.30, .20, .15, .10])}
    results = {}
    written = []
    try:
        for name, w in weights.items():
            values = old*(1-w) + predictions*w
            values[:, 0] = np.clip(values[:, 0], 0, 100)
            assert np.isfinite(values).all()
            frame = pd.DataFrame(values, columns=list(VARS))
            frame.insert(0, 'id', sample.id)
            path = DEST/name
            assert not path.exists()
            frame.to_csv(path, index=False, float_format='%.3f')
            written.append(path)
            check = pd.read_csv(path)
            assert check.columns.tolist() == COLS and len(check) == 646800
            assert check.id.is_unique and check.id.equals(sample.id)
            nums = check[list(VARS)].to_numpy(dtype='float64')
            assert np.isfinite(nums).all() and ((nums[:, 0] >= 0) & (nums[:, 0] <= 100)).all()
            # Decimal formatting and np.round can choose opposite sides of an exact half-tie.
            assert np.allclose(nums, values, atol=.0005001, rtol=0)
            results[name] = dict(sha256=digest(path), rows=len(check),
                                 rh_floor_045=int(np.count_nonzero(nums[:, 0] == .45)),
                                 min=check[list(VARS)].min().to_dict(),
                                 max=check[list(VARS)].max().to_dict())
        with np.load(ROOT/'data/train.npz', allow_pickle=False) as tr:
            y = tr['Y']
            historical = dict(global_range={v: [float(y[..., j].min()), float(y[..., j].max())]
                                            for j, v in enumerate(VARS)},
                              U_37_01=[float(y[:, 37, 1, 2].min()), float(y[:, 37, 1, 2].max())],
                              V_15_08=[float(y[:, 15, 8, 3].min()), float(y[:, 15, 8, 3].max())])
        positions = {'U_37_01': (37, 1, 2), 'V_15_08': (15, 8, 3)}
        extremes = {}
        for key, (r, c, j) in positions.items():
            ix = np.arange(len(selected))*2450+r*35+c
            extremes[key] = dict(mix32=[float(old[ix, j].min()), float(old[ix, j].max())],
                                 v7=[float(predictions[ix, j].min()), float(predictions[ix, j].max())],
                                 blends={name: [float(pd.read_csv(DEST/name, usecols=[VARS[j]])[VARS[j]].iloc[ix].min()),
                                                float(pd.read_csv(DEST/name, usecols=[VARS[j]])[VARS[j]].iloc[ix].max())]
                                         for name in list(weights)[1:]})
        solo = pd.read_csv(DEST/'pred_v7_1b_solo.csv', usecols=list(VARS)).to_numpy(dtype='float64')
        report = dict(config=config, sources=sources, runs=runs, checkpoints=snapshots,
                      csv=results, mix32_rh_floor_045=int(np.count_nonzero(old[:, 0] == .45)),
                      comparison=dict(overall=comparison(solo, old, slice(None)),
                                      utc00=comparison(solo, old, hour == 0),
                                      utc03_21=comparison(solo, old, hour != 0)),
                      historical_wrf_train=historical, point_extremes=extremes,
                      wall_seconds=time.monotonic()-start,
                      limitation='No final-model VAL3/test labels or Kaggle score; historical WRF range is not test ground truth.')
        (DEST/'report.json').write_text(json.dumps(report, indent=2))
        print('REPORT', json.dumps(report), flush=True)
    except BaseException:
        for path in written:
            path.unlink()
        raise


def audit(sample, mix, selected, predictions, snapshots):
    """Independently reread real CSV bytes; never rewrite or regenerate submissions."""
    report_path = DEST/'report.json'
    report = json.loads(report_path.read_text())
    assert report['checkpoints'] == snapshots
    weights = {'pred_v7_1b_solo.csv': np.ones(4),
               'blend_mix32_85_v7_15.csv': np.full(4, .15),
               'blend_mix32_75_v7_25.csv': np.full(4, .25),
               'blend_mix32_v7_por_var.csv': np.array([.30, .20, .15, .10])}
    assert set(report['csv']) == set(weights)
    old = mix[list(VARS)].to_numpy(dtype='float64')
    for name, w in weights.items():
        path = DEST/name
        assert digest(path) == report['csv'][name]['sha256']
        frame = pd.read_csv(path)
        assert frame.columns.tolist() == COLS and len(frame) == 646800
        assert frame.id.is_unique and frame.id.equals(sample.id)
        observed = frame[list(VARS)].to_numpy(dtype='float64')
        expected = old*(1-w)+predictions*w
        expected[:, 0] = np.clip(expected[:, 0], 0, 100)
        assert np.isfinite(observed).all() and np.all((observed[:, 0] >= 0) & (observed[:, 0] <= 100))
        assert np.allclose(observed, expected, atol=.0005001, rtol=0), name
        assert report['csv'][name]['rh_floor_045'] == int(np.count_nonzero(observed[:, 0] == .45))
        print('AUDIT', name, len(frame), digest(path), flush=True)
    solo = pd.read_csv(DEST/'pred_v7_1b_solo.csv', usecols=list(VARS)).to_numpy(dtype='float64')
    hour = np.repeat(np.asarray([int(t[-2:]) for t in selected]), 2450)
    report['comparison'] = dict(overall=comparison(solo, old, slice(None)),
                                utc00=comparison(solo, old, hour == 0),
                                utc03_21=comparison(solo, old, hour != 0))
    for key, (r, c, j) in {'U_37_01': (37, 1, 2), 'V_15_08': (15, 8, 3)}.items():
        ix = np.arange(len(selected))*2450+r*35+c
        report['point_extremes'][key]['v7'] = [float(solo[ix, j].min()), float(solo[ix, j].max())]
    report['comparison_basis'] = 'CSV solo clipped RH and rounded to 3 decimals vs input mix32 CSV; each block parsed from exact ID time.'
    report['audit'] = 'Four complete CSVs independently reread, ID/time/shape/finite/RH/weight/SHA and checkpoint provenance checked.'
    report['export_resume_wall_seconds'] = report.pop('wall_seconds', report.get('export_resume_wall_seconds'))
    report['training_seconds_sum'] = sum(run['seconds'] for run in report['runs'])
    report_path.write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-export', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    assert not (args.audit_only and args.resume_export)
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5*2**30
    assert DEST.exists() == (args.resume_export or args.audit_only), f'Unexpected output directory state: {DEST}'
    sample, mix, selected, sources = inputs()
    d = FullData(selected)
    config = dict(phase='3', architecture='Net1B', sampling='uniform', seeds=SEEDS,
                  target_epochs=EPOCH, epochs=EPOCHS, batch_size=BATCH, num_workers=0,
                  width=WIDTH, steps_per_epoch=(len(d.ti)+BATCH-1)//BATCH,
                  total_steps=((len(d.ti)+BATCH-1)//BATCH)*EPOCHS,
                  optimizer='AdamW', scheduler='OneCycleLR', max_lr=.001,
                  ema='min(.995,(1+step)/(10+step)) after successful step',
                  train_rows=len(d.ti), test_rows=792, inferred_hours=len(d.vi),
                  train_denom=d.train_denom.tolist(), train_sha256=digest(ROOT/'data/train.npz'),
                  test_sha256=digest(ROOT/'data/test.npz'),
                  static_sha256=digest(ROOT/'data/static.npz'),
                  source_sha256={n: digest(ROOT/'train/mejora_v7'/n)
                                 for n in ('features.py', 'run.py', 'phase1b.py', 'model_1b.py')})
    if args.resume_export or args.audit_only:
        assert json.loads((DEST/'config.json').read_text()) == json.loads(json.dumps(config))
        runs = []
        for seed in SEEDS:
            log = json.loads((DEST/f'seed{seed}_epochs.json').read_text())
            assert len(log) == EPOCHS and [r['epoch'] for r in log] == list(range(1, EPOCHS+1))
            assert log[-1]['steps'] == config['total_steps']
            runs.append(dict(seed=seed, seconds=sum(r['seconds'] for r in log),
                             peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in log),
                             peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in log),
                             steps=log[-1]['steps']))
    else:
        DEST.mkdir(parents=False, exist_ok=False)
        (DEST/'config.json').write_text(json.dumps(config, indent=2))
        runs = [train(d, seed, config) for seed in SEEDS]
    predictions, snapshots = inference(d, config)
    assert predictions.shape == (len(sample), 4)
    if args.audit_only:
        audit(sample, mix, selected, predictions, snapshots)
    else:
        export(sample, mix, predictions, selected, config, runs, snapshots, sources, started)
        audit(sample, mix, selected, predictions, snapshots)


if __name__ == '__main__':
    main()
