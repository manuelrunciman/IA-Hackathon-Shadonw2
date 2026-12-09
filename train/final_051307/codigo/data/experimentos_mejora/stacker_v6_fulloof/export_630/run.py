"""Frozen V6-Tab CPU refit (518 OOF + 112 VAL3); export only after RH gate."""
import csv
import gc
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
EXP = V6.parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(V6))
from features_v6 import sha, verified, v5

THREE = 'blend_051034_1c3_seq24_4_v6Tab_630.csv'
FIVE = 'blend_051034_1c3_seq24top5_5_v6Tab_630.csv'
NAMES = (THREE, FIVE)
VARS = ('RH', 'T', 'U', 'V')
ALPHA = {'00': (.5625, .75, .75), '03-21': (.45, .6, .45)}


def bundle(path, digest, stamps):
    assert sha(path) == digest, path
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == {'pred', 'times'} and np.array_equal(f['times'].astype(str), stamps)
        result = f['pred'].copy()
    assert result.shape == (264, 70, 35, 4) and result.dtype == np.float32 and np.isfinite(result).all()
    return result


def masks(matrix, names, chosen, timeline, stamps, offsets, prefix, variables):
    present = set(timeline)
    for stamp in stamps:
        ix = np.flatnonzero(chosen == stamp)
        assert len(ix) == 1, stamp
        view = matrix.reshape(264, 2450, -1)[int(ix[0])]
        origin = datetime.strptime(stamp, '%Y%m%d%H')
        for offset in offsets:
            step = 1 if offset > 0 else -1
            valid = all((origin + timedelta(hours=step * i)).strftime('%Y%m%d%H') in present
                        for i in range(1, abs(offset) + 1))
            mask = view[:, names.index(f'{prefix}_mask_{offset}')]
            assert np.all(mask == int(valid)), (stamp, prefix, offset)
            if not valid:
                for var in variables:
                    assert not view[:, names.index(f'{prefix}_delta_{offset}_{var}')].any()


def main():
    assert __debug__ and sys.dont_write_bytecode and os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'
    assert not any((HERE / n).exists() for n in (*NAMES, 'report.json', 'models_630'))
    frozen = json.loads((V6 / 'meta_selection.json').read_text(encoding='utf-8'))
    old = json.loads((EXP / 'stacker_v5_viento_3reg/export_422/report.json').read_text(encoding='utf-8'))
    history = json.loads((EXP / 'lgbm_stacker_v2_ens422/report.json').read_text(encoding='utf-8'))
    assert frozen['status'] == 'frozen_before_val3' and (frozen['fit_hours'], frozen['select_hours']) == (398, 120)
    assert sha(ROOT / 'data/train.npz') == old['inputs']['train'] == history['inputs']['train']
    assert sha(ROOT / 'data/test.npz') == old['inputs']['test']
    assert sha(v5.v4.old.P) == old['inputs']['P']
    pairs, _ = verified()
    assert sum(map(lambda pair: len(pair[0]), pairs)) == 518
    with np.load(ROOT / 'data/train.npz', allow_pickle=False) as f, np.load(ROOT / 'data/static.npz', allow_pickle=False) as static:
        x, y, times = f['X'], f['Y'], f['times'].astype(str)
        st = {name: static[name].copy() for name in static.files}
    indices = np.searchsorted(times, np.concatenate([p[1] for p in pairs]))
    assert len(indices) == 518 and np.array_equal(times[indices], np.concatenate([p[1] for p in pairs]))
    with np.load(ROOT / 'data/test.npz', allow_pickle=False) as f:
        assert 'Y' not in f.files
        tx, test_times = f['X'].copy(), f['times'].astype(str)
    select = np.flatnonzero([int(t[-2:]) % 3 == 0 for t in test_times])
    chosen = test_times[select]
    assert len(chosen) == 264 and not any(t.startswith('20240731') for t in test_times)
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv', dtype=str, keep_default_na=False)
    ids = sample.id.to_numpy()
    suffix = np.array([f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)])
    assert sample.columns.tolist() == ['id', *VARS] and len(ids) == 646800 and sample.id.is_unique
    assert np.array_equal(ids.reshape(264, 2450), chosen[:, None] + suffix[None, :])
    _, p = v5.v4.old.frame(v5.v4.old.P, ids)
    phase = bundle(EXP / '1c_capacity_faseb_3seeds/pred_1c_capacity_faseb_3seeds.npz', old['inputs']['phase'], chosen)
    seq = bundle(EXP / 'seq24_v9_faseb_3seeds/pred_seq24_v9_faseb_3seeds.npz', old['inputs']['seq24'], chosen)
    top_path = EXP / 'top5_seq24_axial/pred_seq24_v9_top5.npz'
    top_report = json.loads((EXP / 'top5_seq24_axial/report.json').read_text(encoding='utf-8'))
    top = bundle(top_path, top_report['top5']['sha256'], chosen)
    baselines = (.93 * p.reshape(264,70,35,4) + .03 * phase.astype('float64') + .04 * seq.astype('float64'),
                 .92 * p.reshape(264,70,35,4) + .03 * phase.astype('float64') + .05 * top.astype('float64'))
    references = (EXP / 'stacker_v5_viento_3reg/export_422/blend_051034_1c3_seq24_4_v5A_422.csv',
                  EXP / 'top5_seq24_axial/blend_051034_1c3_seq24top5_5_v2ens422.csv')
    controls = []
    for raw, path in zip(baselines, references, strict=True):
        assert np.isfinite(raw).all()
        frame, _ = v5.v4.old.frame(path, ids)
        exact = np.fromiter((f'{v:.3f}' for v in np.clip(raw[..., 0], 0, 100).flat), dtype='U16', count=len(ids))
        assert np.array_equal(exact, frame.RH.to_numpy()), f'RH gate failed: {path}'
        controls.append(frame.RH.to_numpy())
    print('GATE RH PASS: 0 textual differences for both bases', flush=True)
    # No train or export is allowed before the historical RH check passes.
    train_predictions = np.concatenate([pair[0] for pair in pairs])
    val = np.flatnonzero((times >= '2024061600') & (np.array([int(t[-2:]) for t in times]) % 3 == 0))
    assert len(val) == 112 and not np.intersect1d(indices, val).size
    val_path = EXP / '1B/uniform1/VAL3.npy'
    assert sha(val_path) == '3b309d60e22d30f12b0197f168ffce20508a7d8f104a3fb9b32894a403d8a987'
    assert np.array_equal(np.load(EXP / '1B/uniform1/VAL3_times.npy', allow_pickle=False).astype(str), times[val])
    fit_predictions = np.concatenate((train_predictions, np.load(val_path, allow_pickle=False)))
    fit_indices = np.concatenate((indices, val))
    labels = (y[fit_indices] - fit_predictions).reshape(-1, 4).astype('float32')
    fit_hours = np.repeat([int(t[-2:]) for t in times[fit_indices]], 2450)
    test_hours = np.repeat([int(t[-2:]) for t in chosen], 2450)
    assert fit_predictions.shape == (630,70,35,4) and np.isfinite(labels).all()
    def make_features(predictions, dates, weather, selected):
        original, names = v5.old.v2.features(predictions, weather, dates, st, selected)
        temp, tn = v5.v4.diurnal(predictions, weather, dates, st, selected, original, names)
        wind, wn = v5.wind.wind_features(predictions, weather, dates, st, selected, original, names)
        assert len(tn) == 107 and len(wn) == 92 and np.array_equal(temp[:, :73], wind[:, :73])
        assert np.isfinite(temp).all() and np.isfinite(wind).all()
        return temp, wind, names, tn, wn
    receipt = json.loads((V6/'features_report.json').read_text(encoding='utf-8'))
    assert sha(V6/'T107.npy') == receipt['files']['T107.npy']
    assert sha(V6/'UV92.npy') == receipt['files']['UV92.npy']
    # OOF features were computed per fold; VAL3 must not supply neighboring predictions to OOF.
    vt, vu, _, tn, wn = make_features(fit_predictions[518:], times, x, val)
    assert (tn,wn) == (receipt['columns']['T107'],receipt['columns']['UV92'])
    fit_t = np.concatenate((np.load(V6/'T107.npy',mmap_mode='r',allow_pickle=False),vt))
    fit_uv = np.concatenate((np.load(V6/'UV92.npy',mmap_mode='r',allow_pickle=False),vu))
    assert fit_t.shape == (630*2450,107) and fit_uv.shape == (630*2450,92)
    features = []
    for raw in baselines:
        base = raw.copy()
        base[..., 0] = np.clip(base[..., 0], 0, 100)
        ft, fu, names, tnames, unames = make_features(base.astype('float32'), test_times, tx, select)
        assert (tnames, unames) == (tn, wn)
        for matrix, nms, prefix, offsets, variables in ((fu, names, 'pred', (-3,3), VARS),
                        (fu, names, 'gfs', (-3,3), VARS), (ft, tn, 'diurnal_gfs', (-6,6,-12,12,-24,24), VARS),
                        (fu, wn, 'wind_gfs', (-6,6), ('U','V'))):
            masks(matrix, nms, chosen, test_times, ('2024070200','2024080421','2024073021','2024080100'), offsets, prefix, variables)
        features.append((ft, fu))
    print('GATE MASKS PASS', flush=True)
    (HERE / 'models_630').mkdir()
    records = {}
    correction = [np.zeros((len(ids), 3), dtype='float32') for _ in NAMES]
    cfg = {**history['config'], 'num_threads':4}
    for regime in ('00', '03-21'):
        fit = np.flatnonzero(fit_hours == 0 if regime == '00' else fit_hours != 0)
        test = np.flatnonzero(test_hours == 0 if regime == '00' else test_hours != 0)
        for j, var in enumerate('TUV', 1):
            key = f'{regime}_{var}'
            choice_path = V6 / f'tab_{key}.json'
            assert sha(choice_path) == frozen['tab_selection_sha256'][key]
            choice = json.loads(choice_path.read_text(encoding='utf-8'))
            assert choice['seeds'] == [41, 73] and abs(sum(choice['weights'].values()) - 1) < 1e-10
            train = fit_t if var == 'T' else fit_uv
            names = tn if var == 'T' else wn
            for family in ('lgbm', 'catboost', 'xgboost'):
                weight = choice['weights'][family] / 2
                if weight == 0:
                    continue
                for seed, rounds in zip((41,73), choice['rounds'][family], strict=True):
                    assert 1 <= rounds <= 800
                    path = HERE / 'models_630' / f'{key}_{family}_{seed}.{dict(lgbm="txt", catboost="cbm", xgboost="json")[family]}'
                    if family == 'lgbm':
                        model = lgb.train(v5.ref.params('l2',seed,cfg), lgb.Dataset(train[fit], label=labels[fit,j], feature_name=names), num_boost_round=rounds)
                        model.save_model(str(path))
                        predict = lambda matrix: model.predict(matrix, num_threads=4)
                    elif family == 'catboost':
                        model = v5.v4.cb_model(seed, rounds, train[fit], labels[fit,j])
                        model.save_model(str(path))
                        predict = lambda matrix: model.predict(matrix)
                    else:
                        model = v5.v4.xgb_model(seed, rounds, train[fit], labels[fit,j])
                        model.save_model(str(path))
                        predict = lambda matrix: model.predict(xgb.DMatrix(matrix, nthread=4))
                    records[path.name] = dict(sha256=sha(path), iterations=rounds, weight=weight, features=len(names), fit_hours=630)
                    for out, (tt, uv) in zip(correction, features, strict=True):
                        out[test,j-1] += np.float32(weight) * predict((tt if var == 'T' else uv)[test]).astype('float32')
                    del model, predict
                    gc.collect()
                    print('REFIT', path.name, flush=True)
    report = dict(inputs=dict(train=sha(ROOT/'data/train.npz'), test=sha(ROOT/'data/test.npz'),
                        selection=sha(V6/'meta_selection.json'), phase=old['inputs']['phase'], seq24=old['inputs']['seq24'],
                        top5=sha(top_path), P=old['inputs']['P']), fit_hours=dict(oof=518,val3=112),
                  models_630=records, outputs={}, gate=dict(RH_text_mismatches=[0,0], masks='passed'),
                  warning='VAL3 labels used in refit; selection/VAL3 previously reused; no independent test or leaderboard score.')
    for name, raw, rh, residual in zip(NAMES, baselines, controls, correction, strict=True):
        result = raw.reshape(-1,4).copy()
        for regime in ALPHA:
            rows = test_hours == 0 if regime == '00' else test_hours != 0
            result[rows,1:] += np.array(ALPHA[regime]) * residual[rows]
        assert np.isfinite(result).all()
        with (HERE / name).open('x', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('id',*VARS))
            for id_, value, uv in zip(ids, rh, result[:,1:], strict=True):
                writer.writerow((id_, value, *(f'{number:.3f}' for number in uv)))
        report['outputs'][name] = dict(sha256=sha(HERE/name), rows=len(ids))
        print('EXPORT', name, report['outputs'][name]['sha256'], flush=True)
    (HERE/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
