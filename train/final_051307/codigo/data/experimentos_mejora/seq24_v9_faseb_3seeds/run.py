"""Seq24 v9 full-complete-day refit; immutable inputs, no Kaggle operations."""
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = HERE.parent / 'seq24_v9'
sys.path.insert(0, str(SRC))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from data import Days
from network import Net
from run import setup, epoch, seed_everything

import importlib.util
ENS = HERE.parent / 'lgbm_stacker_v2_ens422'
spec = importlib.util.spec_from_file_location('frozen_ens_seq', ENS / 'run.py')
ens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ens)
ref = ens.ref
PHASE = HERE.parent / '1c_capacity_faseb_3seeds'
OLD = SRC / 'retrained_ema.pt'
BENCH = PHASE / 'blend_051034_1cfaseb3_v2ens422.csv'
SEEDS = (42, 1024, 2026)
EPOCHS = 48
OUTPUTS = ('blend_051034_1c3_seq24_2_v2ens422.csv',
           'blend_051034_1c3_seq24_4_v2ens422.csv')


def prepare_full(d):
    from datetime import datetime
    days = sorted(d.groups)
    assert len(days) == 114 and str(days[0]) == '2024-02-18' and str(days[-1]) == '2024-06-30'
    assert all(len(d.groups[day]) == 24 for day in days)
    val = [day for day in days if datetime(2024, 6, 16).date() <= day <= datetime(2024, 6, 30).date()]
    assert len(val) == 14 and str(val[0]) == '2024-06-16' and str(val[-1]) == '2024-06-30'
    assert datetime(2024, 6, 22).date() not in days
    d.train_days = days
    d.train_ids = np.concatenate([d.groups[day] for day in days])
    assert len(d.train_ids) == 2736 and np.isfinite(d.y[d.train_ids]).all()
    d.mu = d.x[d.train_ids].mean((0, 1, 2), dtype=np.float64).astype('float32')
    d.sd = np.maximum(d.x[d.train_ids].std((0, 1, 2), dtype=np.float64), 1e-4).astype('float32')
    d.yscale = np.maximum(d.y[d.train_ids].std((0, 1, 2), dtype=np.float64), 1e-3).astype('float32')
    numerator = denominator = 0.
    for i in range(0, len(d.train_ids), 24):
        ids = d.train_ids[i:i+24]
        sampled = F.grid_sample(torch.from_numpy(d.x[ids, ..., 1:2]).permute(0, 3, 1, 2),
                                d.grid.expand(len(ids), -1, -1, -1), align_corners=True,
                                padding_mode='border')[:, 0].numpy()
        numerator += np.sum((d.y[ids, ..., 1]-sampled)*d.terrain, dtype=np.float64)
        denominator += len(ids)*np.sum(d.terrain**2, dtype=np.float64)
    d.lapse = float(np.clip(-numerator/denominator, 0., .02))
    return days


@torch.no_grad()
def infer(d, model, x, times):
    model.eval()
    dates = [t[:8] for t in times]
    days = list(dict.fromkeys(dates))
    assert len(days) == 33 and len(times) == 792
    assert all(sum(s == day for s in dates) == 24 for day in days)
    assert not any(day == '20240731' for day in days)
    result = []
    for day in days:
        indices = np.flatnonzero(np.asarray(dates) == day)
        assert [int(times[i][-2:]) for i in indices] == list(range(24))
        coarse, base = d.inputs(torch.from_numpy(x[indices]).cuda())
        p = model(coarse, base, d.static.cuda(), d.grid.cuda())
        result.append(p[::3].permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(result).astype('float32')


def export(path, ids, values, rh=None):
    with path.open('x', encoding='utf-8', newline='') as out:
        w = csv.writer(out)
        w.writerow(ref.COLS)
        for i, id_ in enumerate(ids):
            w.writerow((id_, f'{values[i, 0]:.3f}' if rh is None else rh[i],
                        *(f'{values[i, j]:.3f}' for j in (1, 2, 3))))


def metrics(pred, target):
    diff = pred.astype('float64')-target.astype('float64')
    return {'signed': dict(zip(ref.COLS[1:], diff.mean(axis=0).tolist())),
            'rmse_diff': dict(zip(ref.COLS[1:], np.sqrt(np.mean(diff**2, axis=0)).tolist())),
            'pearson': dict(zip(ref.COLS[1:], [float(np.corrcoef(pred[:, j], target[:, j])[0, 1]) for j in range(4)]))}


def main():
    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_properties(0)
    assert 'RTX 3050' in gpu.name and gpu.total_memory < 5*2**30
    assert ref.sha(ref.P) == ref.EXPECTED_P and ref.sha(ROOT/'data/test.npz') == ref.EXPECTED_TEST
    assert not (HERE/'report.json').exists() and not any((HERE/n).exists() for n in OUTPUTS)
    assert BENCH.is_file(), f'STOP: missing required .51175 reference {BENCH}'
    assert ref.sha(BENCH)
    d = Days('retrain')
    full = prepare_full(d)
    seed_everything(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, ema, opt, scheduler, scaler = setup(42, False, EPOCHS, len(full))
    t0 = time.monotonic()
    step, loss, norms = epoch(d, model, ema, opt, scheduler, scaler,
                              np.random.default_rng(42), full, max_days=2)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_reserved()/2**30
    assert step == 1 and np.isfinite(loss) and all(np.isfinite(norms)) and peak < 3
    pre = dict(train_first=str(full[0]), train_last=str(full[-1]), full_days=len(full),
               full_hours=len(d.train_ids), val3_days=14, val3_missing='2024-06-22',
               gpu=gpu.name, vram_GiB=gpu.total_memory/2**30,
               gpu_optimizer_steps=step, gpu_step_seconds=time.monotonic()-t0,
               gpu_loss=loss, gpu_peak_reserved_GiB=peak, lapse=d.lapse,
               mu=d.mu.tolist(), sd=d.sd.tolist(), yscale=d.yscale.tolist())
    (HERE/'preflight.json').write_text(json.dumps(pre, indent=2), encoding='utf-8')
    print('PREFLIGHT', json.dumps(pre), flush=True)
    del model, ema, opt, scheduler, scaler
    gc.collect(); torch.cuda.empty_cache()
    report = {'preflight': pre, 'epochs': EPOCHS, 'training': {}, 'checkpoints': {},
              'inputs': {'train': ref.sha(ROOT/'data/train.npz'), 'test': ref.sha(ROOT/'data/test.npz'),
                         'P': ref.sha(ref.P), 'benchmark_051175': ref.sha(BENCH)},
              'outputs': {}, 'warning': 'VAL3 included in refit: no independent VAL3 score; no Kaggle submit.'}
    for seed in SEEDS:
        folder = HERE/f'seed_{seed}'
        folder.mkdir(exist_ok=False)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, ema, opt, scheduler, scaler = setup(seed, False, EPOCHS, len(full))
        rng = np.random.default_rng(seed)
        steps = 0
        t0 = time.monotonic()
        for e in range(1, EPOCHS+1):
            steps, loss, _ = epoch(d, model, ema, opt, scheduler, scaler, rng, full, steps)
            assert steps == e*math.ceil(len(full)/2) and np.isfinite(loss)
            if e % 12 == 0:
                print('TRAIN', seed, e, loss, flush=True)
        path = folder/'retrained_ema.pt'
        torch.save(dict(model=ema.state_dict(), epochs=EPOCHS, seed=seed,
                        lapse=d.lapse, mu=d.mu, sd=d.sd, yscale=d.yscale), path)
        report['training'][str(seed)] = {'seconds': time.monotonic()-t0, 'optimizer_steps': steps,
            'last_loss': loss, 'peak_reserved_GiB': torch.cuda.max_memory_reserved()/2**30,
            'peak_allocated_GiB': torch.cuda.max_memory_allocated()/2**30}
        report['checkpoints'][str(seed)] = ref.sha(path)
        assert report['training'][str(seed)]['peak_reserved_GiB'] < 3
        del model, ema, opt, scheduler, scaler
        gc.collect(); torch.cuda.empty_cache()
    with np.load(ROOT/'data/test.npz', allow_pickle=False) as te:
        assert 'Y' not in te.files
        test_times, x = te['times'].astype(str), te['X'].copy()
    selected = np.flatnonzero([int(t[-2:]) % 3 == 0 for t in test_times])
    chosen = test_times[selected]
    assert len(chosen) == 264
    parts = []
    for seed in SEEDS:
        ck = torch.load(HERE/f'seed_{seed}/retrained_ema.pt', map_location='cpu', weights_only=False)
        assert ck['seed'] == seed and ck['epochs'] == 48
        model = Net().cuda().eval()
        model.load_state_dict(ck['model'])
        parts.append(infer(d, model, x, test_times))
        del ck, model
        gc.collect(); torch.cuda.empty_cache()
    seq = np.mean(np.stack(parts), axis=0, dtype=np.float64).astype('float32')
    assert seq.shape == (264,70,35,4) and np.isfinite(seq).all()
    report['seq_rh_clip_count'] = int(np.count_nonzero((seq[...,0]<0)|(seq[...,0]>100)))
    seq[...,0] = np.clip(seq[...,0], 0, 100)
    np.savez(HERE/'pred_seq24_v9_faseb_3seeds.npz', pred=seq, times=chosen)
    sample = pd.read_csv(ref.SAMPLE, dtype=str, keep_default_na=False)
    ids = sample.id.to_numpy()
    suffix = np.array([f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)])
    assert len(ids) == 646800 and sample.id.is_unique and sample.columns.tolist() == ref.COLS
    assert np.array_equal(ids.reshape(264,2450), chosen[:,None]+suffix[None,:])
    parent, p = ref.frame(ref.P, ids)
    export(HERE/'pred_seq24_v9_faseb_3seeds.csv', ids, seq.reshape(-1,4))
    report['pred_sha256'] = {ext: ref.sha(HERE/f'pred_seq24_v9_faseb_3seeds.{ext}') for ext in ('csv','npz')}
    report['vs_P'] = metrics(seq.reshape(-1,4), p)
    old_ck = torch.load(OLD, map_location='cpu', weights_only=False)
    old_d = Days('retrain')
    old_d.mu,old_d.sd,old_d.yscale,old_d.lapse = (old_ck[k] for k in ('mu','sd','yscale','lapse'))
    old_model = Net().cuda().eval(); old_model.load_state_dict(old_ck['model'])
    old_pred = infer(old_d, old_model, x, test_times)
    report['old_vs_P'] = metrics(old_pred.reshape(-1,4),p)
    report['vs_old'] = metrics(seq.reshape(-1,4),old_pred.reshape(-1,4))
    report['old_signed_reference'] = dict(zip(ref.COLS[1:],(-1.4810,.1202,-.0151,-.0879)))
    del old_ck,old_d,old_model,old_pred,parts
    gc.collect();torch.cuda.empty_cache()
    (HERE/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('PRED',json.dumps(report['vs_P']),flush=True)
    booster_phase(report, p, parent, seq, ids, chosen, x, test_times, selected)


def booster_phase(report,p,parent,seq,ids,chosen,x,test_times,selected):
    historical = json.loads((ENS/'report.json').read_text(encoding='utf-8'))
    assert len(historical['models_422']) == 84
    assert all(ref.sha(ENS/'models_422'/name) == meta['sha256'] for name,meta in historical['models_422'].items())
    assert ref.sha(ENS/'blend_051034_v2ens422_a100.csv') == '5586f125fd20ab6f9141f5f54fddbc53cba5fd6eddabd65797043c18cb9cd91c'
    with np.load(PHASE/'pred_1c_capacity_faseb_3seeds.npz',allow_pickle=False) as f:
        phase,times = f['pred'].copy(),f['times'].copy()
    assert ref.sha(PHASE/'pred_1c_capacity_faseb_3seeds.npz') == json.loads((PHASE/'report.json').read_text())['phaseb_npz_sha256']
    assert ref.sha(PHASE/'pred_1c_capacity_faseb_3seeds.csv') == json.loads((PHASE/'report.json').read_text())['phaseb_csv_sha256']
    assert phase.shape == seq.shape and phase.dtype == np.float32 and np.array_equal(times,chosen)
    phase_csv, phase_values = ref.frame(PHASE/'pred_1c_capacity_faseb_3seeds.csv',ids)
    assert np.max(np.abs(phase_values-phase.reshape(-1,4))) <= .00050001
    with np.load(ROOT/'data/static.npz',allow_pickle=False) as f:
        static = {k:f[k] for k in f.files}
    _,historical_values = ref.frame(ENS/'blend_051034_v2ens422_a100.csv',ids)
    _,benchmark = ref.frame(BENCH,ids)
    hours = np.repeat([int(t[-2:]) for t in chosen],2450)
    weeks = np.array([(np.datetime64(f'{t[:4]}-{t[4:6]}-{t[6:8]}')-
                       np.datetime64(f'{chosen[0][:4]}-{chosen[0][4:6]}-{chosen[0][6:8]}')).astype(int)//7+1 for t in chosen])
    import lightgbm as lgb
    for weight,name in ((0.,None),(.02,OUTPUTS[0]),(.04,OUTPUTS[1])):
        full = p.reshape(264,70,35,4).copy() if weight == 0 else ((.97-weight)*p.reshape(264,70,35,4)+.03*phase.astype('float64')+weight*seq.astype('float64'))
        # The .02 case must be .95 P and the .04 case .93 P.
        candidate = full.astype('float32')
        if weight:
            candidate[...,0] = np.clip(candidate[...,0],0,100)
        features,names = ref.v2.features(candidate,x,test_times,static,selected)
        assert names == historical['features'] and len(names) == 73 and features.shape == (646800,73) and np.isfinite(features).all()
        border = {}
        for stamp,direction in (('2024073021',3),('2024080100',-3)):
            k = np.flatnonzero(chosen == stamp)
            assert len(k) == 1
            for prefix in ('pred','gfs'):
                assert np.all(features[k[0]*2450:(k[0]+1)*2450,names.index(f'{prefix}_mask_{direction}')] == 0)
            border[stamp] = dict(absent_neighbor=direction,masks_zero=True)
        correction = np.zeros((646800,3),dtype='float32')
        for regime in ref.REGIMES:
            ix = np.flatnonzero(hours == 0 if regime == '00' else hours != 0)
            for j,var in enumerate(ref.VARS):
                for family,seeds in zip(ens.FAMILIES,ens.SEEDS):
                    for seed in seeds:
                        key = f'{regime}_{var}_{family}_{seed}.txt'
                        meta = historical['models_422'][key]
                        booster = lgb.Booster(model_file=str(ENS/'models_422'/key))
                        assert booster.current_iteration() == meta['iterations']
                        correction[ix,j] += meta['weight']*booster.predict(features[ix],num_threads=8)
                        del booster
                print('BOOSTERS',weight,regime,var,flush=True)
        adjusted = full.reshape(-1,4).copy()
        for regime in ref.REGIMES:
            mask = hours == 0 if regime == '00' else hours != 0
            for j,alpha in enumerate(ens.ALPHA[regime]):
                adjusted[mask,j+1] += alpha*correction[mask,j]
        adjusted[:,0] = np.clip(adjusted[:,0],0,100)
        if weight == 0:
            gate_path = HERE/'gate_a100.csv'
            export(gate_path,ids,adjusted,parent.RH.to_numpy())
            _,actual = ref.frame(gate_path,ids)
            err = float(np.max(np.abs(actual-historical_values)))
            report['gate'] = {'max_abs_three_decimals':err,'sha256':ref.sha(gate_path)}
            (HERE/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            assert err == 0. and report['gate']['sha256'] == ref.sha(ENS/'blend_051034_v2ens422_a100.csv'), 'STOP: P gate mismatch; no candidates'
            print('GATE PASS',report['gate'],flush=True)
            continue
        path=HERE/name
        export(path,ids,adjusted)
        frame,values=ref.frame(path,ids)
        assert np.all((values[:,0]>=0)&(values[:,0]<=100)) and np.isfinite(values).all()
        assert np.max(np.abs(values[:,0]-adjusted[:,0])) <= .00050001
        def delta(base):
            return dict(zip(ref.COLS[1:],np.max(np.abs(values-base),axis=0).tolist()))
        report['outputs'][name]={'sha256':ref.sha(path),'rows':len(frame),'border':border,
            'max_abs_vs_P':delta(p),'max_abs_vs_051175':delta(benchmark),
            'weekly_signed_T':{str(w):float(np.mean(values[np.repeat(weeks==w,2450),1]-benchmark[np.repeat(weeks==w,2450),1])) for w in np.unique(weeks)},
            'weekly_signed_RH':{str(w):float(np.mean(values[np.repeat(weeks==w,2450),0]-benchmark[np.repeat(weeks==w,2450),0])) for w in np.unique(weeks)}}
        (HERE/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print('OUTPUT',name,report['outputs'][name],flush=True)
        del features,correction
        gc.collect()
    print('DONE',flush=True)


if __name__=='__main__':
    main()
