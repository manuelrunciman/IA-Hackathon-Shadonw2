"""Apply the frozen 630h/422h stackers to two predeclared v11 bases; never refit."""
import csv
import gc
import json
import os
import sys
from datetime import datetime, timedelta

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

import phase1 as p

EXP = p.ROOT/'data/experimentos_mejora'
V6 = EXP/'stacker_v6_fulloof/export_630'
V5 = EXP/'stacker_v5_viento_3reg/export_422'
sys.path.insert(0, str(V6.parent))
from features_v6 import v5  # noqa: E402

ALPHA = {'00': (.5625, .75, .75), '03-21': (.45, .6, .45)}
BASE = {'4': (.89, .04), '7': (.86, .07)}


def npz(path, digest, stamps, key='pred'):
    assert p.sha(path) == digest, path
    with np.load(path, allow_pickle=False) as f:
        assert np.array_equal(f['times'].astype(str), stamps)
        value = f[key].copy()
    assert value.shape == (264, 70, 35, 4) and value.dtype == np.float32 and np.isfinite(value).all()
    return value


def masks(matrix, names, selected, timeline, prefix, offsets, variables):
    available = set(timeline)
    for stamp in ('2024070200', '2024080421', '2024073021', '2024080100'):
        hour = int(np.flatnonzero(selected == stamp)[0])
        origin = datetime.strptime(stamp, '%Y%m%d%H')
        view = matrix.reshape(264, 2450, -1)[hour]
        for shift in offsets:
            step = 1 if shift > 0 else -1
            valid = all((origin+timedelta(hours=step*i)).strftime('%Y%m%d%H') in available
                        for i in range(1, abs(shift)+1))
            assert np.all(view[:, names.index(f'{prefix}_mask_{shift}')] == int(valid))
            if not valid:
                for var in variables:
                    assert not view[:, names.index(f'{prefix}_delta_{shift}_{var}')].any()


def correction(folder, report, t, uv, hours):
    result = np.zeros((len(hours), 3), np.float32)
    table = report['models_630' if folder == V6 else 'models_422']
    assert len(table) == (24 if folder == V6 else 108)
    for name, meta in table.items():
        path = folder/('models_630' if folder == V6 else 'models_422')/name
        assert p.sha(path) == meta['sha256'] and path.suffix in ('.txt', '.cbm', '.json')
        regime, var = name.split('_')[:2]
        rows = hours == 0 if regime == '00' else hours != 0
        values = (t if var == 'T' else uv)[rows]
        assert values.dtype == np.float32 and values.shape[1] == meta['features']
        if path.suffix == '.txt':
            model = lgb.Booster(model_file=str(path))
            estimate = model.predict(values, num_threads=4)
        elif path.suffix == '.cbm':
            model = cb.CatBoostRegressor()
            model.load_model(str(path))
            estimate = model.predict(values)
        else:
            model = xgb.Booster()
            model.load_model(str(path))
            estimate = model.predict(xgb.DMatrix(values, nthread=4))
        assert np.isfinite(estimate).all()
        result[rows, 'TUV'.index(var)] += np.float32(meta['weight'])*estimate.astype('float32')
        del model, estimate, values
        gc.collect()
        print('APPLY', folder.name, name, flush=True)
    return result


def main():
    assert json.loads((p.HERE/'fixed_report.json').read_text())['pass_gate']
    gate = json.loads((p.HERE/'reproduction_gate.json').read_text())
    assert gate['rows'] == 646800 and gate['serialized_mismatches'] == 0
    b_report = json.loads((p.HERE/'phaseb_report.json').read_text())
    assert len(b_report['checkpoints']) == 20
    r6 = json.loads((V6/'report.json').read_text())
    r5 = json.loads((V5/'report.json').read_text())
    assert r6['inputs']['train'] == r5['inputs']['train'] == b_report['train_sha256'] == p.sha(p.ROOT/'data/train.npz')
    assert r6['inputs']['test'] == r5['inputs']['test'] == b_report['test_sha256'] == p.sha(p.ROOT/'data/test.npz')
    with np.load(p.ROOT/'data/test.npz', allow_pickle=False) as f, \
         np.load(p.ROOT/'data/static.npz', allow_pickle=False) as st:
        assert 'Y' not in f.files
        x, times = f['X'].copy(), f['times'].astype(str)
        static = {k: st[k].copy() for k in st.files}
    indices = np.flatnonzero([int(t[-2:])%3 == 0 for t in times])
    chosen = times[indices]
    sample = pd.read_csv(p.ROOT/'data/sample_submission.csv', dtype=str, keep_default_na=False)
    ids = sample.id.to_numpy()
    assert sample.columns.tolist() == ['id', *p.VARS] and sample.id.is_unique and len(ids) == 646800
    suffix = np.array([f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)])
    assert np.array_equal(ids.reshape(264, 2450), chosen[:, None]+suffix[None, :])
    assert not any(t.startswith('20240731') for t in times)
    frame, original = v5.v4.old.frame(v5.v4.old.P, ids)
    assert p.sha(v5.v4.old.P) == r6['inputs']['P'] == r5['inputs']['P']
    phase = npz(EXP/'1c_capacity_faseb_3seeds/pred_1c_capacity_faseb_3seeds.npz', r6['inputs']['phase'], chosen)
    seq = npz(EXP/'seq24_v9_faseb_3seeds/pred_seq24_v9_faseb_3seeds.npz', r6['inputs']['seq24'], chosen)
    v11 = npz(p.HERE/'phaseb_mean.npz', b_report['npz_sha256'], chosen, 'predictions')
    hours = np.repeat([int(t[-2:]) for t in chosen], 2450)
    assert len(hours) == 646800
    output = {}
    for label, (wp, wv) in BASE.items():
        filename = f'blend_v11_{label}_v6Tab65_v5A35.csv'
        assert not (p.HERE/filename).exists()
        raw = wp*original.reshape(264,70,35,4).astype('float64') + .03*phase.astype('float64') + \
              .04*seq.astype('float64') + wv*v11.astype('float64')
        raw[..., 0] = np.clip(raw[..., 0], 0, 100)
        assert np.isfinite(raw).all()
        pred = raw.astype('float32')
        basic, names = v5.old.v2.features(pred, x, times, static, indices)
        t, tn = v5.v4.diurnal(pred, x, times, static, indices, basic, names)
        uv, un = v5.wind.wind_features(pred, x, times, static, indices, basic, names)
        assert t.shape == (646800, 107) and uv.shape == (646800, 92)
        assert np.isfinite(t).all() and np.isfinite(uv).all()
        assert np.array_equal(t[:, :73], uv[:, :73])
        for matrix, nms, prefix, offsets, variables in (
                (uv, names, 'pred', (-3,3), p.VARS), (uv, names, 'gfs', (-3,3), p.VARS),
                (t, tn, 'diurnal_gfs', (-6,6,-12,12,-24,24), p.VARS),
                (uv, un, 'wind_gfs', (-6,6), ('U','V'))):
            masks(matrix, nms, chosen, times, prefix, offsets, variables)
        v6corr = correction(V6, r6, t, uv, hours)
        v5corr = correction(V5, r5, t, uv, hours)
        combined = raw.reshape(-1, 4).copy()
        for regime, alpha in ALPHA.items():
            rows = hours == 0 if regime == '00' else hours != 0
            combined[rows, 1:] += np.asarray(alpha)*( .65*v6corr[rows]+.35*v5corr[rows])
        combined[:, 0] = np.clip(raw.reshape(-1, 4)[:, 0], 0, 100)
        assert np.isfinite(combined).all()
        with (p.HERE/filename).open('x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(('id', *p.VARS))
            for id_, row in zip(ids, combined, strict=True):
                writer.writerow((id_, *(f'{n:.3f}' for n in row)))
        output[filename] = dict(sha256=p.sha(p.HERE/filename), rows=len(ids))
        print('CANDIDATE', filename, output[filename], flush=True)
        del raw, pred, basic, t, uv, v6corr, v5corr, combined
        gc.collect()
        torch.cuda.empty_cache()
    (p.HERE/'candidates_report.json').write_text(json.dumps(dict(outputs=output, alpha=ALPHA,
        base=BASE, v6_models=len(r6['models_630']), v5_models=len(r5['models_422']),
        warning='No July 31 test rows; no measured test score. Frozen models trained on historical VAL3 labels.'), indent=2))


if __name__ == '__main__':
    main()
