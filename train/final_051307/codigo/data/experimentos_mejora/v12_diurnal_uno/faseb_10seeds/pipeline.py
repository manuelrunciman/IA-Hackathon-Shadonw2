"""Extension of the frozen five-seed spectral experiment; writes only here."""
import copy
import csv
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V12 = HERE.parent
OLD = V12 / 'faseb_5seeds'
ROOT = HERE.parents[3]
sys.path.insert(0, str(OLD))
import run_phaseb as original

P = original.P
SEEDS = (505, 606, 707, 808, 909)
ALL = original.SEEDS + SEEDS
EPOCHS = original.EPOCHS
CK = HERE / 'checkpoints'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def check():
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1' and sys.dont_write_bytecode
    original.check()
    manifest = json.loads((OLD / 'manifest.json').read_text())
    assert len(manifest['checkpoints']) == 20
    for key, entry in manifest['checkpoints'].items():
        assert sha(ROOT / entry['path']) == entry['sha256'], key
    assert sha(OLD / 'pred_v12_5seeds_solo.npz') == manifest['npz_sha256']
    return manifest


def infer_one(path, seed, var, d):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    assert (ck['seed'], ck['epoch'], ck['variable'], ck['steps_per_epoch'], ck['total_steps'], ck['train_sha256']) == (
        seed, EPOCHS[var], var, 184, 4048, sha(ROOT / 'data/train.npz'))
    net = original.v12.Net().cuda().eval()
    net.load_state_dict(ck['model'], strict=True)
    value = P.predict(net, d)[..., P.VARS.index(var)]
    assert np.isfinite(value).all()
    del net, ck
    original.cleanup()
    return value


def data():
    d, sample = original.source.data()
    original.verify_masks(d)
    assert len(d.ti) == 2935 and len(d.vi) == 264 and d.feat.shape[1] == 80
    return d, sample


def gate():
    manifest = check()
    d, _ = data()
    table = np.empty((264, 70, 35, 5, 4), np.float32)
    for i, seed in enumerate(original.SEEDS):
        for j, var in enumerate(P.VARS):
            table[..., i, j] = infer_one(OLD / 'checkpoints' / f'seed_{seed}_{var}.pt', seed, var, d)
            print('GATE_INFER', seed, var, flush=True)
    mean = table.astype('float64').mean(axis=3).astype('float32')
    with np.load(OLD / 'pred_v12_5seeds_solo.npz', allow_pickle=False) as f:
        expected = f['predictions']
        assert np.array_equal(f['times'].astype(str), d.times[d.vi].astype(str))
    diff = float(np.max(np.abs(mean.astype('float64') - expected.astype('float64'))))
    assert diff == 0, diff
    write('gate.json', {'original_checkpoints': 20, 'mean_maxdiff': diff,
                        'source_manifest_sha256': sha(OLD / 'manifest.json'),
                        'source_npz_sha256': manifest['npz_sha256']})
    print('GATE_PASS', diff, flush=True)
    del d, table
    original.cleanup()


def train():
    check()
    assert json.loads((HERE / 'gate.json').read_text())['mean_maxdiff'] == 0
    assert CK.is_dir()
    d, _ = data()
    results = {}
    for seed in SEEDS:
        assert not (HERE / f'seed_{seed}_epochs.json').exists()
        assert all(not (CK / f'seed_{seed}_{v}.pt').exists() for v in P.VARS)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
        net = original.v12.Net().cuda()
        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        steps = (len(d.ti) + P.BATCH - 1) // P.BATCH
        scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=22 * steps)
        scaler = torch.amp.GradScaler('cuda')
        assert steps == 184 and scheduler.total_steps == 4048
        rng = np.random.default_rng(seed)
        history = []
        started = time.monotonic()
        step = 0
        for epoch in range(1, 14):
            clock = time.monotonic()
            step, loss, peak = P.epoch(net, ema, opt, scheduler, scaler, d, rng, step)
            allocated = torch.cuda.max_memory_allocated() / 2**30
            assert step == epoch * 184 and np.isfinite(loss) and np.isfinite(peak) and np.isfinite(allocated) and peak < 2
            for var in P.VARS:
                if EPOCHS[var] == epoch:
                    torch.save(dict(model=ema.state_dict(), epoch=epoch, seed=seed, variable=var,
                                    total_steps=4048, steps_per_epoch=184, train_sha256=sha(ROOT / 'data/train.npz')),
                               CK / f'seed_{seed}_{var}.pt')
            history.append({'epoch': epoch, 'steps': step, 'loss': loss,
                            'peak_reserved_GiB': peak, 'peak_allocated_GiB': allocated,
                            'seconds': time.monotonic() - clock})
            write(f'seed_{seed}_epochs.json', history)
            print('TRAIN', seed, epoch, step, loss, peak, flush=True)
        assert step == 2392
        results[str(seed)] = {'seconds': time.monotonic() - started,
                              'peak_reserved_GiB': max(r['peak_reserved_GiB'] for r in history)}
        del net, ema, opt, scheduler, scaler
        original.cleanup()
    write('training_report.json', results)
    del d
    original.cleanup()


def infer():
    manifest = check()
    assert json.loads((HERE / 'gate.json').read_text())['mean_maxdiff'] == 0
    assert len(json.loads((HERE / 'training_report.json').read_text())) == 5
    assert not (HERE / 'pred_v12_10seeds_solo.npz').exists()
    d, sample = data()
    table = np.empty((264, 70, 35, 10, 4), np.float32)
    hashes = dict(manifest['checkpoints'])
    for i, seed in enumerate(ALL):
        if seed in SEEDS:
            history = json.loads((HERE / f'seed_{seed}_epochs.json').read_text())
            assert len(history) == 13 and history[-1]['steps'] == 2392
        for j, var in enumerate(P.VARS):
            path = (OLD if seed in original.SEEDS else HERE) / 'checkpoints' / f'seed_{seed}_{var}.pt'
            assert sha(path) == (hashes[f'{seed}_{var}']['sha256'] if seed in original.SEEDS else sha(path))
            table[..., i, j] = infer_one(path, seed, var, d)
            if seed in SEEDS:
                hashes[f'{seed}_{var}'] = {'path': str(path.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha(path)}
            print('INFER', seed, var, flush=True)
    assert len(hashes) == 40 and np.isfinite(table).all()
    mean = table.astype('float64').mean(axis=3).astype('float32')
    np.savez(HERE / 'pred_v12_10seeds_solo.npz', predictions=mean, times=d.times[d.vi])
    import pandas as pd
    frame = pd.DataFrame(mean.reshape(-1, 4), columns=P.VARS)
    frame.insert(0, 'id', sample.id)
    frame.to_csv(HERE / 'pred_v12_10seeds_solo.csv', index=False, float_format='%.3f')
    write('manifest.json', {'checkpoints': hashes,
         'npz_sha256': sha(HERE / 'pred_v12_10seeds_solo.npz'),
         'csv_sha256': sha(HERE / 'pred_v12_10seeds_solo.csv'),
         'dispersion_mean': dict(zip(P.VARS, table.std(axis=3).mean(axis=(0, 1, 2)).tolist()))})
    print('INFER_PASS', flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('gate', 'train', 'infer')
    globals()[sys.argv[1]]()
