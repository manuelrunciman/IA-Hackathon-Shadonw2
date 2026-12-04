"""T05: modelo.py carga un model_final.pt con el formato del notebook y predice (N, 70, 35, 4)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from modelo import Contexto, Net, cargar  # noqa: E402

GLAT = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)
GLON = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)
STATIC = dict(dem=np.random.default_rng(0).uniform(500, 6000, (70, 35)).astype(np.float32),
              gfs_lats=GLAT, gfs_lons=GLON,
              wrf_lats=np.linspace(-10.5, -8.0, 70), wrf_lons=np.linspace(-78.3, -76.9, 35))


def checkpoint_falso(ruta, lags, semillas=2):
    f = lambda *s: torch.rand(*s) + 0.5
    ck = dict(cfg=dict(width=16, dil=(1, 2), base="gfs", use_clim=1), lags=lags,
              MU=f(4), SD=f(4), CLIM=f(24, 70, 35, 4), ASD=f(4), RSD=f(4), YMU=f(4), YSD=f(4),
              LAPSE=torch.zeros(24) - 0.006, DD=torch.zeros(70, 35))
    c = Contexto(ck, STATIC)
    states = []
    for s in range(semillas):
        torch.manual_seed(s)
        net = Net(c, 16)
        for p in net.parameters():
            p.data.normal_(0, 0.05)
        states.append(net.state_dict())
    torch.save(dict(ck, states=states), ruta)


@pytest.mark.parametrize("lags", [[2, 1, 0], [2, 1, 0, -1, -2]])
def test_carga_y_predice(tmp_path, lags):
    ruta = tmp_path / "model_final.pt"
    checkpoint_falso(ruta, lags)
    m = cargar(STATIC, ruta=ruta)
    assert len(m.redes) == 2 and m.c.lags == lags

    times = np.array([f"20261125{h:02d}" for h in range(6)])
    X = np.random.default_rng(1).normal(0, 1, (6, 17, 13, 4)).astype(np.float32)
    X[..., 0] = 70; X[..., 1] = 280
    Y, t = m.predecir(X, times)
    assert Y.shape == (6, 70, 35, 4) and np.isfinite(Y).all()
    assert (Y[..., 0] >= 0).all() and (Y[..., 0] <= 100).all()
    assert list(t) == list(times)
    # misma entrada -> misma salida (reproducible)
    assert np.array_equal(Y, m.predecir(X, times)[0])
