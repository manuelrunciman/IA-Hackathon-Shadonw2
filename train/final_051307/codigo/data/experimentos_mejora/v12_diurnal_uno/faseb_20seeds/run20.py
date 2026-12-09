"""Extend the frozen v12 experiment; never write outside this directory."""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TEN = HERE.parent / 'faseb_10seeds'
sys.path.insert(0, str(TEN))
import pipeline as old

ROOT, P = old.ROOT, old.P
SEEDS = (1010, 1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919)
ALL = old.ALL + SEEDS
CK = HERE / 'checkpoints'
VARS = P.VARS


def save(name, obj):
    path = HERE / name
    assert not path.exists(), path
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def historical():
    old.check()
    m = json.loads((TEN / 'manifest.json').read_text())
    first = json.loads((old.OLD / 'manifest.json').read_text())
    assert len(m['checkpoints']) == 40 and len(first['checkpoints']) == 20
    assert set(m['checkpoints']) == {f'{s}_{v}' for s in old.ALL for v in VARS}
    assert all(m['checkpoints'][k] == value for k, value in first['checkpoints'].items())
    for k, item in m['checkpoints'].items():
        assert old.sha(ROOT / item['path']) == item['sha256'], k
    for folder, manifest, name in ((old.OLD, first, 'pred_v12_5seeds_solo.npz'),
                                   (TEN, m, 'pred_v12_10seeds_solo.npz')):
        assert old.sha(folder / name) == manifest['npz_sha256']
    return m


def gate():
    m = historical()
    d, _ = old.data()
    table = np.empty((264, 70, 35, 10, 4), dtype=np.float32)
    for i, seed in enumerate(old.ALL):
        for j, var in enumerate(VARS):
            table[..., i, j] = old.infer_one(ROOT / m['checkpoints'][f'{seed}_{var}']['path'], seed, var, d)
            print('GATE_INFER', seed, var, flush=True)
    mean = table.astype('float64').mean(axis=3).astype('float32')
    with np.load(TEN / 'pred_v12_10seeds_solo.npz', allow_pickle=False) as f:
        expected = f['predictions']
        assert np.array_equal(f['times'].astype(str), d.times[d.vi].astype(str))
    diff = float(np.max(np.abs(mean.astype('float64') - expected.astype('float64'))))
    assert diff == 0, diff
    save('gate.json', {'checkpoints_verified': 40, 'mean10_maxdiff': diff,
                       'manifest10_sha256': old.sha(TEN / 'manifest.json'), 'npz10_sha256': m['npz_sha256']})
    print('GATE_PASS', diff, flush=True)


def require_gate():
    m = historical()
    g = json.loads((HERE / 'gate.json').read_text())
    assert (g['checkpoints_verified'], g['mean10_maxdiff'], g['manifest10_sha256'], g['npz10_sha256']) == (
        40, 0, old.sha(TEN / 'manifest.json'), m['npz_sha256'])
    return m


def train():
    require_gate()
    assert CK.is_dir() and torch.cuda.get_device_name(0).startswith('NVIDIA GeForce RTX 3050')
    d, _ = old.data()
    assert len(d.ti) == 2935 and d.feat.shape[1] == 80
    train_hash = old.sha(ROOT / 'data/train.npz')
    for seed in SEEDS:
        if (HERE / f'seed_{seed}_epochs.json').exists():
            history = json.loads((HERE / f'seed_{seed}_epochs.json').read_text())
            assert len(history) == 13 and history[-1]['steps'] == 2392
            for var in VARS:
                path = CK / f'seed_{seed}_{var}.pt'
                ck = torch.load(path, map_location='cpu', weights_only=True)
                assert (ck['seed'], ck['epoch'], ck['variable'], ck['train_sha256']) == (seed, old.EPOCHS[var], var, train_hash)
            print('SKIP_VERIFIED', seed, flush=True)
            continue
        assert not any((CK / f'seed_{seed}_{v}.pt').exists() for v in VARS)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
        net = old.original.v12.Net().cuda()
        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        steps = (len(d.ti) + P.BATCH - 1) // P.BATCH
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=22 * steps)
        scaler = torch.amp.GradScaler('cuda')
        assert steps == 184 and schedule.total_steps == 4048
        rng = np.random.default_rng(seed)
        history = []
        started = time.monotonic()
        step = 0
        for epoch in range(1, 14):
            clock = time.monotonic()
            step, loss, peak = P.epoch(net, ema, opt, schedule, scaler, d, rng, step)
            allocated = torch.cuda.max_memory_allocated() / 2**30
            assert step == epoch * 184 and np.isfinite(loss) and np.isfinite(peak) and np.isfinite(allocated) and peak < 2
            for var in VARS:
                if old.EPOCHS[var] == epoch:
                    torch.save(dict(model=ema.state_dict(), epoch=epoch, seed=seed, variable=var,
                                    total_steps=4048, steps_per_epoch=184, train_sha256=train_hash),
                               CK / f'seed_{seed}_{var}.pt')
            history.append({'epoch': epoch, 'steps': step, 'loss': loss, 'peak_reserved_GiB': peak,
                            'peak_allocated_GiB': allocated, 'seconds': time.monotonic() - clock})
            print('TRAIN', seed, epoch, step, loss, peak, flush=True)
        assert step == 2392
        save(f'seed_{seed}_epochs.json', history)
        print('SEED_DONE', seed, time.monotonic() - started, flush=True)
        del net, ema, opt, schedule, scaler
        old.original.cleanup()
    save('training_report.json', {str(seed): {'epochs': 13, 'steps': 2392,
          'peak_reserved_GiB': max(e['peak_reserved_GiB'] for e in json.loads((HERE / f'seed_{seed}_epochs.json').read_text()))}
          for seed in SEEDS})


def infer():
    m = require_gate()
    assert len(json.loads((HERE / 'training_report.json').read_text())) == 10
    assert not (HERE / 'pred_v12_20seeds_solo.npz').exists()
    d, sample = old.data()
    table = np.empty((264, 70, 35, 20, 4), np.float32)
    hashes = dict(m['checkpoints'])
    for i, seed in enumerate(ALL):
        for j, var in enumerate(VARS):
            path = ROOT / m['checkpoints'][f'{seed}_{var}']['path'] if seed in old.ALL else CK / f'seed_{seed}_{var}.pt'
            table[..., i, j] = old.infer_one(path, seed, var, d)
            if seed in SEEDS:
                hashes[f'{seed}_{var}'] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': old.sha(path)}
            print('INFER', seed, var, flush=True)
    assert len(hashes) == 80 and np.isfinite(table).all()
    mean = table.astype('float64').mean(axis=3).astype('float32')
    np.savez(HERE / 'pred_v12_20seeds_solo.npz', predictions=mean, times=d.times[d.vi])
    import pandas as pd
    frame = pd.DataFrame(mean.reshape(-1, 4), columns=VARS)
    frame.insert(0, 'id', sample.id)
    frame.to_csv(HERE / 'pred_v12_20seeds_solo.csv', index=False, float_format='%.3f')
    save('manifest.json', {'checkpoints': hashes, 'npz_sha256': old.sha(HERE / 'pred_v12_20seeds_solo.npz'),
         'csv_sha256': old.sha(HERE / 'pred_v12_20seeds_solo.csv'),
         'dispersion_mean': dict(zip(VARS, table.std(axis=3).mean(axis=(0, 1, 2)).tolist()))})
    print('INFER_PASS', flush=True)


if __name__ == '__main__':
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1' and sys.dont_write_bytecode
    assert len(sys.argv) == 2 and sys.argv[1] in ('gate', 'train', 'infer')
    globals()[sys.argv[1]]()
