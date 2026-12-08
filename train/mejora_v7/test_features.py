"""Small invariants for missing hours and WRF/GFS row directions."""
import numpy as np
from features import make_features
import csv
import io
import zipfile
from pathlib import Path


def test():
    times = np.array(['2024050100', '2024050101', '2024050103', '2024050104'])
    x = np.empty((4, 17, 13, 4), np.float32)
    for i in range(4):
        x[i] = np.array([40+i, 280+i, i, -i], np.float32)
    x[:, :, :, 0] += np.arange(17, dtype=np.float32)[None, :, None]
    x[:, :, :, 1] += np.arange(13, dtype=np.float32)[None, None, :]
    f, mu, sd = make_features(x, times, np.array([True, True, False, False]))
    assert f.shape == (4, 45, 17, 13)
    assert f[2, 4, 0, 0] == 1  # t-3 at 03 is 00
    assert f[2, 10, 0, 0] == 0  # t-1 at 03 is absent; no substituted reading
    assert f[2, 16, 0, 0] == 1  # current hour exists
    assert np.isclose(f[0, 40, 0, 0], 0)  # RH east derivative
    assert np.isclose(f[0, 41, 0, 0], -1/50)  # GFS row 0 is north
    assert np.isclose(f[0, 42, 0, 0], 1/10)  # temperature increases east


def sample_order():
    root = Path(__file__).resolve().parents[2] / 'data'
    with zipfile.ZipFile(root / 'hackathon-ia-pucp-2026.zip') as z:
        raw = z.read('sample_submission.csv')
    assert (root / 'sample_submission.csv').stat().st_size == len(raw)
    with np.load(root / 'test.npz') as test:
        expected = [t for t in test['times'].astype(str) if int(t[-2:]) % 3 == 0]
    rows = csv.reader(io.StringIO(raw.decode('utf-8-sig')))
    assert next(rows) == ['id', 'RH', 'T', 'U', 'V']
    count = 0
    for count, row in enumerate(rows, 1):
        n = count - 1
        assert len(row) == 5 and row[0] == f'{expected[n//2450]}_{n%2450//35:02d}_{n%35:02d}'
        assert all(np.isfinite(float(v)) for v in row[1:])
    assert count == len(expected)*2450
    print('sample_submission ordered', count, 'rows', len(expected), 'timestamps')


if __name__ == '__main__':
    test()
    sample_order()
