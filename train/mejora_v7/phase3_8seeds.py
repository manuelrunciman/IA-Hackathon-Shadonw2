"""Extend the fitted-lapse FASE 3 without changing its three source runs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy._core.multiarray import _reconstruct

import phase3
from phase3_fitted_lapse import fit_lapse

OLD = phase3.ROOT / 'data/experimentos_mejora/fase3'
DEST = phase3.ROOT / 'data/experimentos_mejora/fase3_8seeds'
NEW = (303, 404, 505, 606, 707)
SEEDS = (42, 101, 202, *NEW)
WEIGHTS = {
    'pred_v7_1b_8seeds_solo.csv': np.ones(4),
    'blend_mix32_v7_8s_viento_fuerte.csv': np.array([.12, .18, .25, .25]),
    'blend_mix32_v7_8s_viento_plus.csv': np.array([.12, .20, .28, .28]),
    'blend_mix32_80_v7_8s_20.csv': np.full(4, .20),
}
SAFE_NUMPY = [_reconstruct, np.ndarray, np.dtype, np.dtypes.Float32DType,
              np.dtypes.Float64DType]


def checkpoint(path, seed, var, config, d, expected_hash=None):
    assert path.is_file() and (expected_hash is None or phase3.digest(path) == expected_hash), path
    with torch.serialization.safe_globals(SAFE_NUMPY):
        ck = torch.load(path, map_location='cpu', weights_only=True)
    assert (ck['seed'], ck['variable'], ck['epoch'], ck['ema_step']) == (
        seed, var, phase3.EPOCH[var], phase3.EPOCH[var]*config['steps_per_epoch']), path
    assert json.loads(json.dumps(ck['config'])) == json.loads(json.dumps(config)), path
    for key in ('mu', 'sd', 'clim', 'train_denom'):
        assert np.array_equal(ck[key], getattr(d, key)), (path, key)
    assert torch.equal(ck['scale'], d.scale.cpu()), path
    model = phase3.Net1B(phase3.WIDTH)
    model.load_state_dict(ck['model'], strict=True)
    del model
    return ck


def preflight():
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5*2**30
    assert OLD.is_dir()
    old = json.loads((OLD/'config.json').read_text())
    report = json.loads((OLD/'report.json').read_text())
    assert report['config'] == old and old['phase'] == '3-fitted-lapse'
    assert old['seeds'] == list(SEEDS[:3]) and old['target_epochs'] == phase3.EPOCH
    assert old['architecture'] == 'Net1B' and old['sampling'] == 'uniform'
    assert (old['epochs'], old['batch_size'], old['num_workers'], old['width'],
            old['steps_per_epoch'], old['total_steps']) == (22, 16, 0, 64, 184, 4048)
    assert (old['optimizer'], old['scheduler'], old['max_lr'], old['ema']) == (
        'AdamW', 'OneCycleLR', .001, 'min(.995,(1+step)/(10+step)) after successful step')
    assert (old['train_rows'], old['test_rows'], old['inferred_hours']) == (2935, 792, 264)
    for name, digest in old['source_sha256'].items():
        assert phase3.digest(phase3.ROOT/'train/mejora_v7'/name) == digest, name
    for name in ('train', 'test', 'static'):
        assert phase3.digest(phase3.ROOT/f'data/{name}.npz') == old[f'{name}_sha256'], name
    sample, mix, selected, sources = phase3.inputs()
    assert sources == report['sources']
    assert phase3.digest(OLD/'pred_v7_1b_solo.csv') == report['csv']['pred_v7_1b_solo.csv']['sha256']
    d = phase3.FullData(selected)
    fit = fit_lapse(d)
    assert fit['lapse_K_per_m'] == old['lapse_fit']['lapse_K_per_m'], 'Train-only lapse changed'
    assert np.array_equal(d.train_denom, np.asarray(old['train_denom'])), 'Train denominator changed'
    d.lapse = fit['lapse_K_per_m']
    assert len(report['checkpoints']) == 12
    for seed in SEEDS[:3]:
        log = json.loads((OLD/f'seed{seed}_epochs.json').read_text())
        assert len(log) == 22 and [r['epoch'] for r in log] == list(range(1, 23))
        assert log[-1]['steps'] == old['total_steps']
        for var in phase3.VARS:
            path = OLD/f'seed{seed}_{var}_ema.pt'
            ck = checkpoint(path, seed, var, old, d, report['checkpoints'][f'{seed}_{var}']['sha256'])
            assert report['checkpoints'][f'{seed}_{var}']['epoch'] == ck['epoch']
            assert report['checkpoints'][f'{seed}_{var}']['ema_step'] == ck['ema_step']
            del ck
    config = dict(old, phase='3-fitted-lapse-8seeds', seeds=list(SEEDS),
                  source_sha256=dict(old['source_sha256'],
                                     phase3_8seeds_py=phase3.digest(Path(__file__))))
    print('PREFLIGHT_OK', json.dumps(dict(source_checkpoint_count=12,
        fitted_lapse=d.lapse, train_denom=d.train_denom.tolist(), source_hashes=old['source_sha256'])), flush=True)
    return sample, mix, selected, sources, d, old, config


def train(d, config):
    assert not DEST.exists(), f'Refusing to overwrite existing output: {DEST}'
    DEST.mkdir(exist_ok=False)
    (DEST/'config.json').write_text(json.dumps(config, indent=2))
    phase3.DEST = DEST
    return [phase3.train(d, seed, config) for seed in NEW]


@torch.no_grad()
def infer(d, old, config):
    result = np.zeros((len(d.vi), 70, 35, 4), dtype=np.float64)
    snapshots = {}
    report = json.loads((OLD/'report.json').read_text())
    for j, var in enumerate(phase3.VARS):
        for seed in SEEDS:
            path = (OLD if seed in SEEDS[:3] else DEST)/f'seed{seed}_{var}_ema.pt'
            ck = checkpoint(path, seed, var, old if seed in SEEDS[:3] else config, d,
                            report['checkpoints'][f'{seed}_{var}']['sha256'] if seed in SEEDS[:3] else None)
            model = phase3.Net1B(phase3.WIDTH).cuda().eval()
            model.load_state_dict(ck['model'], strict=True)
            chunks = []
            for offset in range(0, len(d.vi), phase3.BATCH):
                ids = d.vi[offset:offset+phase3.BATCH]
                chunks.append(phase3.forward(model, d, ids, False)[0][..., j].cpu().numpy())
            pred = np.concatenate(chunks).astype(np.float64)
            assert pred.shape == result[..., j].shape and np.isfinite(pred).all()
            result[..., j] += pred / len(SEEDS)
            snapshots[f'{seed}_{var}'] = dict(epoch=ck['epoch'], ema_step=ck['ema_step'],
                                                sha256=phase3.digest(path), source='fase3' if seed in SEEDS[:3] else 'fase3_8seeds')
            del ck, model, pred, chunks
            torch.cuda.empty_cache()
    assert len(snapshots) == 32 and np.isfinite(result).all()
    return result.reshape(-1, 4), snapshots


def audit(sample, mix, prediction, snapshots, sources, config, runs, start):
    old = mix[list(phase3.VARS)].to_numpy(dtype='float64')
    ref3 = pd.read_csv(OLD/'pred_v7_1b_solo.csv')
    assert ref3.columns.tolist() == phase3.COLS and ref3.id.equals(sample.id)
    compare = {'mix32': old, 'fase3_3seeds': ref3[list(phase3.VARS)].to_numpy('float64')}
    observed = {}
    for name, weight in WEIGHTS.items():
        path = DEST/name
        frame = pd.read_csv(path)
        assert frame.columns.tolist() == phase3.COLS and len(frame) == 646800
        assert frame.id.is_unique and frame.id.equals(sample.id)
        nums = frame[list(phase3.VARS)].to_numpy('float64')
        expected = old*(1-weight) + prediction*weight
        expected[:, 0] = np.clip(expected[:, 0], 0, 100)
        assert np.isfinite(nums).all() and np.all((nums[:, 0] >= 0) & (nums[:, 0] <= 100))
        assert np.allclose(nums, expected, atol=.0005001, rtol=0), name
        observed[name] = dict(sha256=phase3.digest(path), rows=len(frame),
                              rh_eq_045=int(np.count_nonzero(nums[:, 0] == .45)))
    solo = pd.read_csv(DEST/'pred_v7_1b_8seeds_solo.csv', usecols=list(phase3.VARS)).to_numpy('float64')
    comparison = {key: {var: dict(pearson=float(np.corrcoef(solo[:, j], ref[:, j])[0, 1]),
                                   signed_mean_8s_minus_reference=float((solo[:, j]-ref[:, j]).mean()),
                                   rms=float(np.sqrt(np.mean((solo[:, j]-ref[:, j])**2))))
                         for j, var in enumerate(phase3.VARS)} for key, ref in compare.items()}
    historical = json.loads((OLD/'report.json').read_text())['historical_wrf_train']
    points = {}
    for key, (r, c, j) in {'U_37_01': (37, 1, 2), 'V_15_08': (15, 8, 3)}.items():
        ix = np.arange(264)*2450 + r*35+c
        points[key] = dict(historical_train=historical[key],
                           mix32=[float(old[ix, j].min()), float(old[ix, j].max())],
                           outputs={name: [float(pd.read_csv(DEST/name, usecols=[phase3.VARS[j]])[phase3.VARS[j]].iloc[ix].min()),
                                           float(pd.read_csv(DEST/name, usecols=[phase3.VARS[j]])[phase3.VARS[j]].iloc[ix].max())]
                                    for name in WEIGHTS})
    result = dict(config=config, sources=sources, checkpoints=snapshots, runs=runs,
                  csv=observed, comparison=comparison, historical_train=historical,
                  points=points, mix32_rh_eq_045=int(np.count_nonzero(old[:, 0] == .45)),
                  wall_seconds=time.monotonic()-start,
                  limitation='No new Kaggle score or holdout labels; historical train extremes do not establish test accuracy.')
    (DEST/'report.json').write_text(json.dumps(result, indent=2))
    print('AUDIT_OK', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('preflight', 'train', 'export'))
    action = parser.parse_args().action
    start = time.monotonic()
    sample, mix, selected, sources, d, old, config = preflight()
    if action == 'preflight':
        assert not DEST.exists(), 'Output exists before training'
        return
    if action == 'train':
        train(d, config)
        return
    assert DEST.is_dir() and json.loads((DEST/'config.json').read_text()) == config
    runs = []
    for seed in NEW:
        log = json.loads((DEST/f'seed{seed}_epochs.json').read_text())
        assert len(log) == 22 and [r['epoch'] for r in log] == list(range(1, 23))
        assert log[-1]['steps'] == config['total_steps']
        runs.append(dict(seed=seed, seconds=sum(r['seconds'] for r in log),
                         peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in log),
                         peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in log)))
    assert all((DEST/f'seed{s}_{v}_ema.pt').is_file() for s in NEW for v in phase3.VARS)
    assert not any((DEST/name).exists() for name in WEIGHTS)
    prediction, snapshots = infer(d, old, config)
    assert prediction.shape == (len(sample), 4)
    old_values = mix[list(phase3.VARS)].to_numpy('float64')
    for name, weight in WEIGHTS.items():
        values = old_values*(1-weight) + prediction*weight
        values[:, 0] = np.clip(values[:, 0], 0, 100)
        frame = pd.DataFrame(values, columns=list(phase3.VARS))
        frame.insert(0, 'id', sample.id)
        frame.to_csv(DEST/name, index=False, float_format='%.3f')
    audit(sample, mix, prediction, snapshots, sources, config, runs, start)


if __name__ == '__main__':
    main()
