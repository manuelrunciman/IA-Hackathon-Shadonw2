"""Check serial reproduction of frozen 10s blend before exporting 20s candidates."""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

import run20 as run

HERE, ROOT, TEN = run.HERE, run.ROOT, run.TEN
sys.path.insert(0, str(run.HERE.parent))
import export_candidates as source

v11, P, EXP = source.v11, source.P, source.EXP
NAMES = ('blend_v11_5_v12_20s_14_v6Tab65_v5A35.csv',
         'blend_v11_5_v12_20s_16_v6Tab65_v5A35.csv')


def main():
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1' and sys.dont_write_bytecode
    manifest = run.require_gate()
    report = json.loads((HERE / 'manifest.json').read_text())
    assert len(report['checkpoints']) == 80
    for entry in report['checkpoints'].values():
        assert run.old.sha(ROOT / entry['path']) == entry['sha256']
    r6 = json.loads((v11.V6 / 'report.json').read_text())
    r5 = json.loads((v11.V5 / 'report.json').read_text())
    assert len(r6['models_630']) == 24 and len(r5['models_422']) == 108
    assert run.old.sha(ROOT / 'data/train.npz') == r6['inputs']['train'] == r5['inputs']['train']
    assert run.old.sha(ROOT / 'data/test.npz') == r6['inputs']['test'] == r5['inputs']['test']
    with np.load(ROOT / 'data/test.npz', allow_pickle=False) as f, np.load(ROOT / 'data/static.npz', allow_pickle=False) as st:
        assert 'Y' not in f.files
        x, times = f['X'].copy(), f['times'].astype(str)
        static = {k: st[k].copy() for k in st.files}
    selected = np.flatnonzero([int(t[-2:]) % 3 == 0 for t in times])
    stamps = times[selected]
    assert len(stamps) == 264 and not any(t.startswith('20240731') for t in times)
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv', dtype=str, keep_default_na=False)
    ids = sample.id.to_numpy()
    assert sample.columns.tolist() == ['id', *P.VARS] and sample.id.is_unique and len(ids) == 646800
    suffix = np.asarray([f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)])
    assert np.array_equal(ids.reshape(264, 2450), stamps[:, None] + suffix[None, :])
    _, parent = v11.v5.v4.old.frame(v11.v5.v4.old.P, ids)
    assert run.old.sha(v11.v5.v4.old.P) == r6['inputs']['P'] == r5['inputs']['P']
    phase = v11.npz(EXP / '1c_capacity_faseb_3seeds/pred_1c_capacity_faseb_3seeds.npz', r6['inputs']['phase'], stamps)
    seq = v11.npz(EXP / 'seq24_v9_faseb_3seeds/pred_seq24_v9_faseb_3seeds.npz', r6['inputs']['seq24'], stamps)
    v11report = json.loads((source.V11 / 'phaseb_report.json').read_text())
    old = v11.npz(source.V11 / 'phaseb_mean.npz', v11report['npz_sha256'], stamps, 'predictions')
    ten = v11.npz(TEN / 'pred_v12_10seeds_solo.npz', manifest['npz_sha256'], stamps, 'predictions')
    twenty = v11.npz(HERE / 'pred_v12_20seeds_solo.npz', report['npz_sha256'], stamps, 'predictions')
    hours = np.repeat([int(t[-2:]) for t in stamps], 2450)
    reference = TEN / 'blend_v11_5_v12_10s_10_v6Tab65_v5A35.csv'
    assert run.old.sha(reference) == json.loads(reference.with_suffix('.meta.json').read_text())['sha256']

    def evaluate(raw):
        raw[..., 0] = np.clip(raw[..., 0], 0, 100)
        pred = raw.astype('float32')
        basic, names = v11.v5.old.v2.features(pred, x, times, static, selected)
        t, tn = v11.v5.v4.diurnal(pred, x, times, static, selected, basic, names)
        uv, un = v11.v5.wind.wind_features(pred, x, times, static, selected, basic, names)
        assert t.shape == (646800, 107) and uv.shape == (646800, 92)
        assert np.isfinite(t).all() and np.isfinite(uv).all() and np.array_equal(t[:, :73], uv[:, :73])
        for matrix, nms, prefix, offsets, variables in (
            (uv, names, 'pred', (-3, 3), P.VARS), (uv, names, 'gfs', (-3, 3), P.VARS),
            (t, tn, 'diurnal_gfs', (-6, 6, -12, 12, -24, 24), P.VARS),
            (uv, un, 'wind_gfs', (-6, 6), ('U', 'V'))):
            v11.masks(matrix, nms, stamps, times, prefix, offsets, variables)
        c6 = v11.correction(v11.V6, r6, t, uv, hours)
        c5 = v11.correction(v11.V5, r5, t, uv, hours)
        result = pred.reshape(-1, 4).astype('float64').copy()
        for regime, alpha in v11.ALPHA.items():
            rows = hours == 0 if regime == '00' else hours != 0
            result[rows, 1:] += np.asarray(alpha) * (.65 * c6[rows] + .35 * c5[rows])
        result[:, 0] = np.clip(result[:, 0], 0, 100)
        assert np.isfinite(result).all()
        return result

    base = parent.reshape(264, 70, 35, 4).astype('float64')
    phase, seq, old, ten, twenty = (a.astype('float64') for a in (phase, seq, old, ten, twenty))
    # Compare both the unrounded computations and exact historical serialization.
    gate = evaluate(.78 * base + .03 * phase + .04 * seq + .05 * old + .10 * ten)
    mismatches = 0
    max_rounding = 0.0
    with reference.open(encoding='utf-8', newline='') as f:
        rows = csv.reader(f)
        assert next(rows) == ['id', *P.VARS]
        for id_, row in zip(ids, rows, strict=True):
            expected = [id_, *(f'{value:.3f}' for value in gate[mismatches])]
            assert row == expected, (id_, row, expected)
            max_rounding = max(max_rounding, *(abs(float(v) - raw) for v, raw in zip(row[1:], gate[mismatches])))
            mismatches += 1
    assert mismatches == 646800 and max_rounding <= .000501
    run.save('reproduction_gate.json', {'reference_sha256': run.old.sha(reference), 'rows': mismatches,
                                       'serialized_mismatches': 0, 'unrounded_vs_serialized_maxabs': max_rounding,
                                       'rounding_note': 'Unrounded historical output unavailable; comparison to serial 3-decimal values.'})
    print('STACK_GATE_PASS', mismatches, max_rounding, flush=True)
    results = {}
    for name, wp, w12 in zip(NAMES, (.74, .72), (.14, .16), strict=True):
        assert not (HERE / name).exists()
        values = evaluate(wp * base + .03 * phase + .04 * seq + .05 * old + w12 * twenty)
        with (HERE / name).open('x', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(('id', *P.VARS))
            for id_, row in zip(ids, values, strict=True):
                writer.writerow((id_, *(f'{v:.3f}' for v in row)))
        results[name] = {'sha256': run.old.sha(HERE / name), 'rows': len(ids),
                         'base_weights': {'P': wp, '1C': .03, 'seq24': .04, 'v11': .05, 'v12_20s': w12}}
        print('EXPORT', name, results[name], flush=True)
    run.save('candidates_report.json', {'outputs': results, 'alpha': v11.ALPHA,
                                       'frozen_models': {'v6': 24, 'v5': 108}, 'reproduction_gate': 0})


if __name__ == '__main__':
    main()
