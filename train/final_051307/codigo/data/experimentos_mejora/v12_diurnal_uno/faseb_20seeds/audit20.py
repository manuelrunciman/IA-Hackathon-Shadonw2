"""Independent label-free diagnostics and serialized CSV audit."""
import csv
import json
import math
import re
import sys
from datetime import datetime
from itertools import zip_longest

import numpy as np
import pandas as pd

import run20 as run
from blend20 import NAMES

HERE, ROOT, TEN = run.HERE, run.ROOT, run.TEN
VARS = ('RH', 'T', 'U', 'V')


def diagnostics():
    m = run.require_gate()
    manifest = json.loads((HERE / 'manifest.json').read_text())
    with np.load(HERE / 'pred_v12_20seeds_solo.npz', allow_pickle=False) as f:
        assert run.old.sha(HERE / 'pred_v12_20seeds_solo.npz') == manifest['npz_sha256']
        a, stamps = f['predictions'].copy(), f['times'].astype(str)
    report = json.loads((ROOT / 'data/experimentos_mejora/stacker_v6_fulloof/export_630/report.json').read_text())
    inputs = report['inputs']
    exp = ROOT / 'data/experimentos_mejora'
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv', dtype={'id': str})
    ids = sample.id.to_numpy()
    assert np.array_equal(np.asarray([s[:10] for s in ids[::2450]]), stamps)
    path = exp / 'strong_v8/full_8seeds/blend_051029_strongv8_q2_light.csv'
    assert run.old.sha(path) == inputs['P']
    parent = pd.read_csv(path, dtype={'id': str})
    assert np.array_equal(ids, parent.id.to_numpy())
    p = parent[list(VARS)].to_numpy('float64').reshape(264, 70, 35, 4)

    def load(path, digest, key='pred'):
        assert run.old.sha(path) == digest
        with np.load(path, allow_pickle=False) as f:
            assert np.array_equal(f['times'].astype(str), stamps)
            result = f[key].copy()
        assert result.shape == a.shape and np.isfinite(result).all()
        return result

    phase = load(exp / '1c_capacity_faseb_3seeds/pred_1c_capacity_faseb_3seeds.npz', inputs['phase'])
    seq = load(exp / 'seq24_v9_faseb_3seeds/pred_seq24_v9_faseb_3seeds.npz', inputs['seq24'])
    base = (.93 * p + .03 * phase.astype('float64') + .04 * seq.astype('float64')).astype('float32')
    ten = load(TEN / 'pred_v12_10seeds_solo.npz', m['npz_sha256'], 'predictions')
    weeks = np.asarray([datetime.strptime(t[:8], '%Y%m%d').date().isocalendar().week for t in stamps])

    def compare(ref):
        diff = a.astype('float64') - ref.astype('float64')
        return {var: {'rms_prediction_difference': float(np.sqrt(np.mean(diff[..., j] ** 2))),
                      'signed_mean_global': float(diff[..., j].mean()),
                      'signed_weekly': {str(int(w)): float(diff[weeks == w, ..., j].mean()) for w in np.unique(weeks)}}
                for j, var in enumerate(VARS)}

    run.save('diagnostics.json', {'v12_20s_vs_10s': compare(ten), 'v12_20s_vs_Base3s4': compare(base),
                                  'interseed_std_mean': manifest['dispersion_mean'],
                                  'note': 'Prediction distances without test labels; not a test score.'})


def audit():
    assert json.loads((HERE / 'reproduction_gate.json').read_text())['serialized_mismatches'] == 0
    report = json.loads((HERE / 'candidates_report.json').read_text())
    refs = (TEN / 'blend_v11_5_v12_10s_10_v6Tab65_v5A35.csv',
            HERE.parent / 'blend_v11_6_v12_6_v6Tab65_v5A35.csv')
    for ref in refs:
        assert run.old.sha(ref) == json.loads(ref.with_suffix('.meta.json').read_text())['sha256']
    results = {}
    for name in NAMES:
        file = HERE / name
        assert run.old.sha(file) == report['outputs'][name]['sha256']
        maxdiff, sums = np.zeros(4, dtype='float64'), np.zeros(4, dtype='float64')
        weekly, border = {}, {}
        rhmin, rhmax = math.inf, -math.inf
        with file.open(encoding='utf-8', newline='') as f, refs[0].open(encoding='utf-8', newline='') as g, \
             refs[1].open(encoding='utf-8', newline='') as k, \
             (ROOT / 'data/sample_submission.csv').open(encoding='utf-8', newline='') as h:
            a, b, c, d = (csv.reader(stream) for stream in (f, g, k, h))
            assert next(a) == next(b) == next(c) == next(d) == ['id', *VARS]
            n = 0
            for n, rows in enumerate(zip_longest(a, b, c, d), 1):
                assert n <= 646800 and all(row is not None and len(row) == 5 for row in rows)
                row, ref, other, sample = rows
                assert row[0] == ref[0] == other[0] == sample[0]
                assert all(re.fullmatch(r'-?\d+\.\d{3}', value) for value in row[1:])
                vals = np.asarray([float(v) for v in row[1:]])
                old = np.asarray([float(v) for v in ref[1:]])
                assert np.isfinite(vals).all() and 0 <= vals[0] <= 100
                rhmin, rhmax = min(rhmin, vals[0]), max(rhmax, vals[0])
                delta = vals - old
                maxdiff = np.maximum(maxdiff, np.abs(delta))
                sums += delta
                week = str(datetime.strptime(row[0][:8], '%Y%m%d').date().isocalendar().week)
                agg = weekly.setdefault(week, [np.zeros(4), 0])
                agg[0] += delta
                agg[1] += 1
                if row[0][:10] in ('2024073021', '2024080100'):
                    border.setdefault(row[0][:10], []).append((vals[0], old[0], float(other[1])))
        assert n == 646800 and set(weekly) == {'27', '28', '29', '30', '31'}
        assert all(len(border.get(t, [])) == 2450 for t in ('2024073021', '2024080100'))
        before, after = np.asarray(border['2024073021']), np.asarray(border['2024080100'])
        jumps = np.abs(after - before)
        results[name] = {'sha256': run.old.sha(file), 'rows': n, 'rh_range': [rhmin, rhmax],
                         'maxabsdiff_vs_10s10': dict(zip(VARS, maxdiff.tolist())),
                         'signed_mean_global_vs_10s10': dict(zip(VARS, (sums / n).tolist())),
                         'signed_weekly_RH_T_vs_10s10': {w: {'RH': float(v[0][0] / v[1]), 'T': float(v[0][1] / v[1])}
                                                       for w, v in weekly.items()},
                         'border_excess_RH_jump_gt_0_5_vs_10s10': int(np.count_nonzero(jumps[:, 0] - jumps[:, 1] > .5)),
                          'border_excess_RH_jump_gt_0_5_vs_5s6': int(np.count_nonzero(jumps[:, 0] - jumps[:, 2] > .5)),
                          'border_max_excess_vs_10s10': float(np.max(jumps[:, 0] - jumps[:, 1])),
                          'border_max_excess_vs_5s6': float(np.max(jumps[:, 0] - jumps[:, 2]))}
        print('AUDIT', name, results[name], flush=True)
    (HERE / 'audit_report.json').write_text(json.dumps({
        'outputs': results, 'reference_10s10': {'path': refs[0].relative_to(ROOT).as_posix(),
                                               'sha256': run.old.sha(refs[0])},
        'reference_5s6': {'path': refs[1].relative_to(ROOT).as_posix(),
                         'sha256': run.old.sha(refs[1])},
        'checkpoints_verified': 80, 'reproduction_mismatches': 0,
        'score_note': 'Reported scores have no authenticated file association or new test labels.',
        'border_note': '30 July 21 -> 1 August 00; 31 July has no input rows.'
    }, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for name in NAMES:
        sidecar = (HERE / name).with_suffix('.meta.json')
        meta = json.loads(sidecar.read_text(encoding='utf-8'))
        ref = meta['references']['audit_code']
        assert ref['path'] == (HERE / 'audit20.py').relative_to(ROOT).as_posix()
        assert ref['sha256'] in ('37ffd18cea7dc72b9f2b50ff6e19ab08b8b4f8e53ecdc87f60608817547c7838',
                                 run.old.sha(HERE / 'audit20.py'))
        ref['sha256'] = run.old.sha(HERE / 'audit20.py')
        assert meta['sha256'] == results[name]['sha256']
        sidecar.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('diagnostics', 'audit')
    globals()[sys.argv[1]]()
