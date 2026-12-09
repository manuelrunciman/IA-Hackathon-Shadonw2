"""Materialize only V6 T107/UV92 OOF features, one prediction fold at a time."""
import gc
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('v5_feature_reference', EXP/'stacker_v5_viento_3reg/run.py')
v5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def verified():
    audit = json.loads((HERE/'verify_518.json').read_text(encoding='utf-8'))
    assert audit['status'] == 'verified_518_no_model_selection'
    meta = json.loads((EXP/'lgbm_stacker_v1/oof_metadata.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'data/train.npz') == meta['train_sha256']
    assert sha(EXP/'lgbm_stacker_v1/oof_1b_prejune.npy') == audit['historical_oof_sha256']
    assert sha(EXP/'lgbm_stacker_v1/oof_1b_times.npy') == audit['historical_times_sha256']
    pairs = []
    for fold in ('E1', 'E2'):
        report = json.loads((HERE/f'{fold}_report.json').read_text(encoding='utf-8'))
        assert sha(HERE/f'{fold}_1b.npy') == report['prediction_sha256']
        assert sha(HERE/f'{fold}_times.npy') == report['times_sha256']
        pairs.append((np.load(HERE/f'{fold}_1b.npy', allow_pickle=False),
                      np.load(HERE/f'{fold}_times.npy', allow_pickle=False).astype(str)))
    historical = np.load(EXP/'lgbm_stacker_v1/oof_1b_prejune.npy', allow_pickle=False)
    ht = np.load(EXP/'lgbm_stacker_v1/oof_1b_times.npy', allow_pickle=False).astype(str)
    pairs.extend((historical[lo:hi], ht[lo:hi]) for lo, hi in ((0, 79), (79, 190), (190, 310)))
    assert [len(p) for p, _ in pairs] == [96, 112, 79, 111, 120]
    return pairs, audit


def main():
    assert __debug__ and sys.dont_write_bytecode and os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'
    assert not (HERE/'features_report.json').exists() and not (HERE/'T107.npy').exists() and not (HERE/'UV92.npy').exists()
    torch.set_num_threads(2)
    pairs, audit = verified()
    with np.load(ROOT/'data/train.npz', allow_pickle=False) as tr, np.load(ROOT/'data/static.npz', allow_pickle=False) as s:
        x, y, times = tr['X'], tr['Y'], tr['times'].astype(str)
        st = {key: s[key].copy() for key in s.files}
    ids = np.searchsorted(times, np.concatenate([t for _, t in pairs]))
    assert len(ids) == 518 and np.array_equal(times[ids], np.concatenate([t for _, t in pairs]))
    tmap = np.lib.format.open_memmap(HERE/'T107.npy', mode='w+', dtype='float32', shape=(518*2450, 107))
    uvmap = np.lib.format.open_memmap(HERE/'UV92.npy', mode='w+', dtype='float32', shape=(518*2450, 92))
    labels = np.lib.format.open_memmap(HERE/'residual.npy', mode='w+', dtype='float32', shape=(518, 70, 35, 4))
    source_names = {}
    off = 0
    for name, (pred, stamps) in zip(('E1', 'E2', 'F1', 'F2', 'FoldSel'), pairs, strict=True):
        selected = ids[off:off+len(pred)]
        original, names = v5.old.v2.features(pred, x, times, st, selected)
        t, tn = v5.v4.diurnal(pred, x, times, st, selected, original, names)
        uv, un = v5.wind.wind_features(pred, x, times, st, selected, original, names)
        assert t.shape == (len(pred)*2450, 107) and uv.shape == (len(pred)*2450, 92)
        assert np.array_equal(t[:, :73], uv[:, :73]) and np.isfinite(t).all() and np.isfinite(uv).all()
        for dt in (-3, 3):
            idx = names.index(f'pred_mask_{dt}')
            end = 0 if dt == -3 else len(pred)-1
            assert not t.reshape(len(pred), 2450, 107)[end, :, idx].any()
            assert not uv.reshape(len(pred), 2450, 92)[end, :, idx].any()
        if not source_names:
            source_names = dict(T107=tn, UV92=un)
        assert source_names == dict(T107=tn, UV92=un)
        sl = slice(off*2450, (off+len(pred))*2450)
        tmap[sl], uvmap[sl] = t, uv
        labels[off:off+len(pred)] = y[selected] - pred
        tmap.flush(); uvmap.flush(); labels.flush()
        print('FEATURES', name, len(pred), flush=True)
        off += len(pred)
        del original, t, uv
        gc.collect()
    assert off == 518 and np.array_equal(times[ids[398:]], pairs[-1][1])
    del tmap, uvmap, labels
    report = dict(source_sha256=sha(Path(__file__)), audited_518_sha256=sha(HERE/'verify_518.json'),
                  columns=source_names, fit_hours=398, select_hours=120,
                  foldsel_first=times[ids[398]], foldsel_last=times[ids[-1]],
                  data_sha256=sha(ROOT/'data/train.npz'),
                  files={p.name: sha(p) for p in (HERE/'T107.npy', HERE/'UV92.npy', HERE/'residual.npy')},
                  note='Per-fold predictions used for temporal features; X can be used from the full supplied GFS timeline, Y only for own timestamp residual.')
    (HERE/'features_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FEATURES_READY', {k: len(v) for k, v in source_names.items()}, flush=True)


if __name__ == '__main__':
    main()
