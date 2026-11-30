"""T06: servicio.py sin internet (pronóstico falso)."""
from datetime import datetime, timezone

import numpy as np

import servicio
from consulta import hora_corta

STATIC = dict(dem=np.linspace(1000, 6000, 70 * 35).reshape(70, 35).astype(np.float32),
              wrf_lats=np.linspace(-10.26, -8.40, 70), wrf_lons=np.linspace(-78.03, -77.10, 35))
TIMES = np.array([f"20261130{h:02d}" for h in range(24)])


def pron():
    Y = np.full((24, 70, 35, 4), 280.0, np.float32)
    Y[5, 10, 10, 1] = 268.15                        # punto muy frío a las 05 UTC
    return servicio.Pronostico(Y, TIMES, datetime(2026, 11, 30, 3, tzinfo=timezone.utc), "test")


def test_horas_futuras_desde_ahora():
    idx = servicio.horas_futuras(pron(), ahora=datetime(2026, 11, 30, 5, 30, tzinfo=timezone.utc))
    assert TIMES[idx[0]] == "2026113005" and len(idx) == 19


def test_consultar_usa_la_hora_elegida():
    r = servicio.consultar(pron(), 5, [("A", STATIC["wrf_lats"][10], STATIC["wrf_lons"][10]), ("B", -9.0, -77.5)], STATIC)
    assert r["valid_time_utc"] == "2026-11-30T05:00:00Z"
    assert r["points"][0]["temperature_c"] == -5.0 and r["points"][1]["temperature_c"] == 6.9


def test_punto_mas_frio():
    lat, lon, t, alt = servicio.punto_mas_frio(pron(), 5, STATIC)
    assert t == -5.0 and lat == STATIC["wrf_lats"][10]


def test_hora_corta_en_castellano():
    assert hora_corta("2026113005") == "lun 30/11 · 00:00"


def test_minimo_ignora_la_hora_dudosa():
    pr = pron()
    c = (10, 10)
    pr.Y[0, c[0], c[1], 1] = 250.0                  # salto falso a las 00 UTC
    i, t = servicio.minimo_proximas(pr, STATIC["wrf_lats"][10], STATIC["wrf_lons"][10], STATIC,
                                    ahora=datetime(2026, 11, 30, 0, tzinfo=timezone.utc))
    assert TIMES[i] == "2026113005" and t == -5.0
