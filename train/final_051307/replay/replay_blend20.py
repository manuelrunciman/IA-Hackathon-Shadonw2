"""Replay the saved 14-percent base and two frozen corrections; no model loading."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSV = 'blend_v11_5_v12_20s_14_v6Tab65_v5A35.csv'
SOURCES = ('P_csv', 'phase_npz', 'seq24_npz', 'v11_npz', 'v12_20s_npz')
KEYS = ('pred', 'pred', 'predictions', 'predictions')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = json.loads((HERE / 'SHA256SUMS.json').read_text(encoding='utf-8'))
    provenance = json.loads((HERE / 'replay14_provenance.json').read_text(encoding='utf-8'))
    meta = json.loads((HERE / CSV.replace('.csv', '.meta.json')).read_text(encoding='utf-8'))
    assert meta['filename'] == CSV and meta['rows'] == 646800
    assert provenance['csv_sha256'] == meta['sha256'] == manifest[CSV]['sha256']
    assert provenance['model_counts'] == {'v6': 24, 'v5': 108} and provenance['serialized_mismatches'] == 0
    for name, info in manifest.items():
        path = HERE / name
        assert path.is_file() and not path.is_symlink() and path.stat().st_size == info['bytes'] and sha(path) == info['sha256'], name
    for key in SOURCES:
        entry = meta['references'][key]
        assert provenance['input_sha256'][key] == entry['sha256']
        assert sha(HERE / Path(entry['path']).name) == entry['sha256']
    ids = []
    parent = np.empty((646800, 4), dtype='float64')
    with (HERE / Path(meta['references']['P_csv']['path']).name).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        assert next(reader) == ['id', 'RH', 'T', 'U', 'V']
        for index, row in enumerate(reader):
            assert index < len(parent) and len(row) == 5
            ids.append(row[0])
            parent[index] = [float(value) for value in row[1:]]
    assert len(ids) == len(parent) == len(set(ids))
    stamps = np.asarray([ids[i][:10] for i in range(0, len(ids), 2450)])
    assert len(stamps) == 264
    raw = .74 * parent.reshape(264, 70, 35, 4)
    del parent
    for key, weight, array_key in zip(SOURCES[1:], (.03, .04, .05, .14), KEYS, strict=True):
        path = HERE / Path(meta['references'][key]['path']).name
        with np.load(path, allow_pickle=False) as archive:
            assert np.array_equal(archive['times'].astype(str), stamps), key
            value = archive[array_key]
            assert value.shape == (264, 70, 35, 4) and value.dtype == np.float32 and np.isfinite(value).all(), key
            raw += weight * value.astype('float64')
    raw[..., 0] = np.clip(raw[..., 0], 0, 100)
    base = raw.astype('float32')
    del raw
    assert np.array_equal(base, np.load(HERE / 'base14_float32.npy', allow_pickle=False))
    corrections = []
    for name in ('correction_v6_base14.npy', 'correction_v5_base14.npy'):
        path = HERE / name
        assert provenance['arrays'][name]['sha256'] == sha(path)
        array = np.load(path, allow_pickle=False)
        assert array.shape == (646800, 3) and array.dtype == np.float32 and np.isfinite(array).all()
        corrections.append(array)
    c6, c5 = corrections
    hours = np.asarray([int(stamp[-2:]) for stamp in stamps]).repeat(2450)
    result = base.reshape(-1, 4).astype('float64').copy()
    for mask, alpha in ((hours == 0, (.5625, .75, .75)), (hours != 0, (.45, .60, .45))):
        result[mask, 1:] += np.asarray(alpha) * (.65 * c6[mask] + .35 * c5[mask])
    result[:, 0] = np.clip(result[:, 0], 0, 100)
    with (HERE / CSV).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        assert next(reader) == ['id', 'RH', 'T', 'U', 'V']
        count = 0
        for row, id_, values in zip(reader, ids, result, strict=True):
            if row != [id_, *(f'{v:.3f}' for v in values)]:
                raise ValueError(f'Fila distinta: {count}')
            count += 1
    assert count == 646800
    print('REPLAY_PASS: 646800 filas, cero discrepancias; no se ejecutó el blend original')


if __name__ == '__main__':
    main()
