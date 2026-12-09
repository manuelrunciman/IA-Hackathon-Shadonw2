"""Gate-protected full-train five-seed v11; no submission candidates here."""
import copy
import gc
import json
import os
import time

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import torch

import phase1 as p
from v11_features import build

SEEDS = (42, 101, 202, 303, 404)
EPOCH = {'RH': 16, 'T': 13, 'U': 15, 'V': 14}
DEST = p.HERE


def data():
    from phase3 import FullData, inputs
    sample, _, selected, _ = inputs()
    d = FullData(selected)
    assert len(d.ti) == 2935 and len(d.vi) == 264
    extra = build(d.x, d.times, d.mu, d.sd)
    extra[d.ti] = build(d.x[d.ti], d.times[d.ti], d.mu, d.sd)
    d.feat = np.concatenate((d.feat, extra), axis=1)
    assert d.feat.dtype == np.float32 and d.feat.shape == (3727, 80, 17, 13)
    return d, sample


def train(d):
    for seed in SEEDS:
        for v in p.VARS:
            assert not (DEST/f'phaseb_s{seed}_{v}.pt').exists()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net = p.Net().cuda()
        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        steps = (len(d.ti)+p.BATCH-1)//p.BATCH
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=22*steps)
        scaler = torch.amp.GradScaler('cuda')
        rng = np.random.default_rng(seed)
        history = []
        step = 0
        assert steps == 184 and schedule.total_steps == 4048
        for e in range(1, 23):
            start = time.monotonic()
            step, loss, peak = p.epoch(net, ema, opt, schedule, scaler, d, rng, step)
            allocated = torch.cuda.max_memory_allocated()/2**30
            assert step == e*steps and np.isfinite(loss) and np.isfinite(peak) and np.isfinite(allocated)
            row = dict(epoch=e, steps=step, loss=loss, lr=schedule.get_last_lr()[0],
                       peak_allocated_GiB=allocated, peak_reserved_GiB=peak,
                       seconds=time.monotonic()-start)
            history.append(row)
            (DEST/f'phaseb_s{seed}_epochs.json').write_text(json.dumps(history, indent=2))
            for var in p.VARS:
                if e == EPOCH[var]:
                    torch.save(dict(model=ema.state_dict(), epoch=e, seed=seed, variable=var,
                                    steps_per_epoch=steps, total_steps=schedule.total_steps,
                                    train_sha256=p.sha(p.ROOT/'data/train.npz'),
                                    test_sha256=p.sha(p.ROOT/'data/test.npz'),
                                    static_sha256=p.sha(p.ROOT/'data/static.npz'),
                                    mu=d.mu, sd=d.sd, clim=d.clim, scale=d.scale.cpu(),
                                    train_denom=d.train_denom), DEST/f'phaseb_s{seed}_{var}.pt')
            print('PHASEB', seed, json.dumps(row), flush=True)
        assert step == 4048
        del net, ema, opt, schedule, scaler
        gc.collect()
        torch.cuda.empty_cache()


def export(d, sample):
    from phase3 import digest
    assert not (DEST/'phaseb_mean.npz').exists() and not (DEST/'phaseb_mean.csv').exists()
    assert len(sample) == 646800
    predictions = np.empty((len(d.vi), 70, 35, 5, 4), np.float32)
    checks = {}
    for i, seed in enumerate(SEEDS):
        history = json.loads((DEST/f'phaseb_s{seed}_epochs.json').read_text())
        assert len(history) == 22 and history[-1]['steps'] == 4048
        for j, var in enumerate(p.VARS):
            path = DEST/f'phaseb_s{seed}_{var}.pt'
            ck = torch.load(path, map_location='cpu', weights_only=False)
            assert (ck['seed'], ck['variable'], ck['epoch'], ck['steps_per_epoch'], ck['total_steps']) == (
                seed, var, EPOCH[var], 184, 4048)
            for name in ('mu', 'sd', 'clim', 'train_denom'):
                assert np.array_equal(ck[name], getattr(d, name)), name
            assert torch.equal(ck['scale'], d.scale.cpu())
            net = p.Net().cuda().eval()
            net.load_state_dict(ck['model'], strict=True)
            predictions[..., i, j] = p.predict(net, d)[..., j]
            checks[f'{seed}_{var}'] = digest(path)
            del net, ck
            gc.collect()
            torch.cuda.empty_cache()
    assert len(checks) == 20 and np.isfinite(predictions).all()
    mean = predictions.astype('float64').mean(axis=3).astype('float32')
    assert mean.shape == (264, 70, 35, 4) and np.isfinite(mean).all()
    np.savez(DEST/'phaseb_mean.npz', predictions=mean, times=d.times[d.vi])
    import pandas as pd
    frame = pd.DataFrame(mean.reshape(-1, 4), columns=p.VARS)
    frame.insert(0, 'id', sample.id)
    frame.to_csv(DEST/'phaseb_mean.csv', index=False, float_format='%.3f')
    report = dict(seeds=SEEDS, epochs=EPOCH, checkpoints=checks,
                  train_sha256=p.sha(p.ROOT/'data/train.npz'), test_sha256=p.sha(p.ROOT/'data/test.npz'),
                  npz_sha256=digest(DEST/'phaseb_mean.npz'), csv_sha256=digest(DEST/'phaseb_mean.csv'),
                  peak_reserved_GiB=max(json.loads((DEST/f'phaseb_s{s}_epochs.json').read_text())[e]['peak_reserved_GiB']
                                        for s in SEEDS for e in range(22)))
    (DEST/'phaseb_report.json').write_text(json.dumps(report, indent=2))
    print('PHASEB_EXPORT', json.dumps(report), flush=True)


def main():
    gate = json.loads((DEST/'fixed_report.json').read_text())
    assert gate['pass_gate'] and gate['scheduler_total_steps'] == 3586 and gate['trained_steps'] == 2608
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0).startswith('NVIDIA GeForce RTX 3050')
    d, sample = data()
    train(d)
    export(d, sample)


if __name__ == '__main__':
    main()
