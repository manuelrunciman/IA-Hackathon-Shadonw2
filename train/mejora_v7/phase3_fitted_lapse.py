"""Train-only lapse fit, isolated rerun, then promote verified FASE 3 artifacts."""
import json
import os
import shutil
import time

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import phase3

ROOT_DEST = phase3.DEST
STAGE = ROOT_DEST/'_staging_fitted_lapse'
PREVIOUS = ROOT_DEST/'previous_fixed_lapse_0065'
CSV_NAMES = ('pred_v7_1b_solo.csv', 'blend_mix32_85_v7_15.csv',
             'blend_mix32_75_v7_25.csv', 'blend_mix32_v7_por_var.csv')


def fit_lapse(d):
    """Unweighted, train-pixel least squares; DD is DEM minus smoothed DEM in metres."""
    dd = d.dem_anom.cpu().numpy().astype('float64')
    summed = np.zeros_like(dd)
    squared = 0.
    for offset in range(0, len(d.ti), 64):
        ids = d.ti[offset:offset+64]
        xt = torch.from_numpy(d.x[ids, ..., 1]).cuda()[:, None]
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            interp = F.grid_sample(xt, d.grid.expand(len(ids), -1, -1, -1),
                                   align_corners=True, padding_mode='border')[:, 0].cpu().numpy()
        residual = interp.astype('float64')-d.y[ids, ..., 1].astype('float64')
        summed += residual.sum(0, dtype='float64')
        squared += np.sum(residual**2, dtype='float64')
    n = len(d.ti)
    cross = float(np.sum(dd*summed))
    dd2 = float(np.sum(dd**2))
    assert n == 2935 and dd.shape == (70, 35) and dd2 > 0
    slope = cross/(n*dd2)  # Preserve original T_base = T_interp - LAPSE*DD, no intercept.
    centered = float(np.sum((dd-dd.mean())*(summed/n-summed.mean()/n)) /
                     np.sum((dd-dd.mean())**2))
    intercept = float(summed.mean()/n - centered*dd.mean())

    def rmse(lapse):
        return float(np.sqrt((squared-2*lapse*cross+n*lapse*lapse*dd2)/(n*dd.size)))

    result = dict(lapse_K_per_m=float(slope), lapse_K_per_km=float(slope*1000),
                  centered_lapse_K_per_m=centered, centered_intercept_K=intercept,
                  dd_metres_minmax=[float(dd.min()), float(dd.max())],
                  dd_metres_mean=float(dd.mean()), dd_metres_sd=float(dd.std()),
                  base_train_T_rmse_fixed_0065_K=rmse(.0065),
                  base_train_T_rmse_fitted_K=rmse(slope),
                  formula='T_base = T_grid_sample - lapse_K_per_m * (DEM - gaussian_filter(DEM, 4))',
                  regression='No-intercept least squares across all 2935 train hours and 2450 cells; centered regression and intercept reported as diagnostic only. No test Y.')
    print('FIT', json.dumps(result), flush=True)
    assert np.isfinite(list(result[k] for k in ('lapse_K_per_m', 'centered_lapse_K_per_m',
                                                'centered_intercept_K', 'base_train_T_rmse_fitted_K'))).all()
    assert 0.001 <= slope <= 0.01, 'Effective lapse outside a plausible 1..10 K/km range'
    assert abs(slope-centered) < 1e-6, 'Centered and uncentered slopes disagree'
    assert rmse(slope) < rmse(.0065), 'Train T base RMSE did not improve'
    return result


def original_files():
    assert ROOT_DEST.is_dir() and not STAGE.exists() and not PREVIOUS.exists()
    names = {'config.json', 'report.json', *(f'seed{s}_epochs.json' for s in phase3.SEEDS),
             *(f'seed{s}_{v}_ema.pt' for s in phase3.SEEDS for v in phase3.VARS), *CSV_NAMES}
    assert {p.name for p in ROOT_DEST.iterdir()} == names
    old_report = json.loads((ROOT_DEST/'report.json').read_text())
    assert old_report['config']['train_rows'] == 2935 and len(old_report['checkpoints']) == 12
    assert all(phase3.digest(ROOT_DEST/n) == old_report['csv'][n]['sha256'] for n in CSV_NAMES)
    return names, old_report


def diagnostics(sample, mix, previous_report, fit):
    report_path = STAGE/'report.json'
    report = json.loads(report_path.read_text())
    old_range = previous_report['historical_wrf_train']['global_range']
    differences, exceedances = {}, {}
    for name in CSV_NAMES:
        before = pd.read_csv(ROOT_DEST/name)
        after = pd.read_csv(STAGE/name)
        assert before.id.equals(sample.id) and after.id.equals(sample.id)
        a, b = after[list(phase3.VARS)].to_numpy('float64'), before[list(phase3.VARS)].to_numpy('float64')
        diff = a-b
        differences[name] = {var: dict(mean_fitted_minus_fixed=float(diff[:, j].mean()),
                                       rms_difference=float(np.sqrt(np.mean(diff[:, j]**2))))
                             for j, var in enumerate(phase3.VARS)}
        exceedances[name] = {var: dict(below=int(np.count_nonzero(a[:, j] < old_range[var][0])),
                                       above=int(np.count_nonzero(a[:, j] > old_range[var][1])))
                             for j, var in enumerate(phase3.VARS)}
    report['previous_fixed_lapse_0065_sha256'] = previous_report['csv']
    report['difference_vs_previous_csv'] = differences
    report['wrf_train_global_range_exceedance_counts'] = exceedances
    report['lapse_fit'] = fit
    report['physical_baseline_change'] = 'Same 1B base_fn formula, grid, DEM anomaly and RH physics; its fixed 0.0065 K/m replaced by train-only fitted lapse. No independent validation score.'
    report_path.write_text(json.dumps(report, indent=2))


def publish(names):
    """Archive before replacement; every staged CSV was verified before atomic file promotion."""
    report = json.loads((STAGE/'report.json').read_text())
    assert all(phase3.digest(STAGE/n) == report['csv'][n]['sha256'] for n in CSV_NAMES)
    assert {p.name for p in STAGE.iterdir()} == names
    PREVIOUS.mkdir(exist_ok=False)
    old_digests = {}
    for name in sorted(names):
        source, dest = ROOT_DEST/name, PREVIOUS/name
        old_digests[name] = phase3.digest(source)
        shutil.copy2(source, dest)
        assert phase3.digest(dest) == old_digests[name]
    (PREVIOUS/'manifest.json').write_text(json.dumps(dict(lapse_K_per_m=.0065,
        source='run.py original fixed coefficient; archived before replacement',
        original_sha256=old_digests), indent=2))
    for name in sorted(names-{'report.json'}):
        os.replace(STAGE/name, ROOT_DEST/name)
    os.replace(STAGE/'report.json', ROOT_DEST/'report.json')
    STAGE.rmdir()
    assert all(phase3.digest(ROOT_DEST/n) == report['csv'][n]['sha256'] for n in CSV_NAMES)
    print('PUBLISHED', json.dumps({n: report['csv'][n]['sha256'] for n in CSV_NAMES}), flush=True)


def main():
    start = time.monotonic()
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5*2**30
    names, previous_report = original_files()
    sample, mix, selected, sources = phase3.inputs()
    d = phase3.FullData(selected)
    fit = fit_lapse(d)
    d.lapse = fit['lapse_K_per_m']
    # Stage ALL files inside fase3. Previous root outputs are untouched until full validation.
    STAGE.mkdir(exist_ok=False)
    phase3.DEST = STAGE
    config = dict(phase='3-fitted-lapse', architecture='Net1B', sampling='uniform',
                  seeds=phase3.SEEDS, target_epochs=phase3.EPOCH, epochs=phase3.EPOCHS,
                  batch_size=phase3.BATCH, num_workers=0, width=phase3.WIDTH,
                  steps_per_epoch=(len(d.ti)+phase3.BATCH-1)//phase3.BATCH,
                  total_steps=((len(d.ti)+phase3.BATCH-1)//phase3.BATCH)*phase3.EPOCHS,
                  optimizer='AdamW', scheduler='OneCycleLR', max_lr=.001,
                  ema='min(.995,(1+step)/(10+step)) after successful step',
                  train_rows=len(d.ti), test_rows=792, inferred_hours=len(d.vi),
                  train_denom=d.train_denom.tolist(), lapse_fit=fit,
                  train_sha256=phase3.digest(phase3.ROOT/'data/train.npz'),
                  test_sha256=phase3.digest(phase3.ROOT/'data/test.npz'),
                  static_sha256=phase3.digest(phase3.ROOT/'data/static.npz'),
                  source_sha256={n: phase3.digest(phase3.ROOT/'train/mejora_v7'/n)
                                 for n in ('features.py', 'run.py', 'phase1b.py', 'model_1b.py',
                                           'phase3.py', 'phase3_fitted_lapse.py')})
    (STAGE/'config.json').write_text(json.dumps(config, indent=2))
    try:
        runs = [phase3.train(d, seed, config) for seed in phase3.SEEDS]
        prediction, snapshots = phase3.inference(d, config)
        assert prediction.shape == (len(sample), 4)
        phase3.export(sample, mix, prediction, selected, config, runs, snapshots, sources, start)
        phase3.audit(sample, mix, selected, prediction, snapshots)
        diagnostics(sample, mix, previous_report, fit)
    except BaseException:
        # Never leave an unverified or partial CSV in the staging area.
        for name in CSV_NAMES:
            (STAGE/name).unlink(missing_ok=True)
        raise
    publish(names)


if __name__ == '__main__':
    main()
