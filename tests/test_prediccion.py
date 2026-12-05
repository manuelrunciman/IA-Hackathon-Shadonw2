"""Formatos del modelo. Usa pesos y mallas SINTÉTICOS en una carpeta temporal: no son resultados."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import prediccion  # noqa: E402
from nucleo import aviso, datos, riesgo, textos  # noqa: E402
from prediccion.adaptadores.starter_cnn import Net  # noqa: E402

EST = {"dem": np.arange(2450.0).reshape(70, 35), "wrf_lats": np.linspace(-10.5, -8.4, 70),
       "wrf_lons": np.linspace(-78.0, -77.0, 35), "gfs_lats": np.linspace(-7.25, -11.25, 17),
       "gfs_lons": np.linspace(-79.0, -76.0, 13)}


def test_sin_pesos_no_predice(tmp_path, monkeypatch):
    (tmp_path / "modelo.json").write_text(json.dumps(
        {"adaptador": "starter_cnn", "pesos": "modelo.pt", "normalizacion": "norm.npz"}))
    monkeypatch.setattr(prediccion, "MODELS", tmp_path)
    assert prediccion.estado() == ["models/modelo.pt", "models/norm.npz"]
    with pytest.raises(prediccion.ModeloNoDisponible):
        prediccion.predecir(np.zeros((1, 3, 17, 13, 4)), ["2024070100"], EST)
    # con pesos: respeta formatos
    torch.save(Net(torch.zeros(1, 70, 35, 2), torch.zeros(1, 1, 70, 35)).state_dict(), tmp_path / "modelo.pt")
    np.savez(tmp_path / "norm.npz", mu_x=np.zeros(4), sd_x=np.ones(4), clim=np.zeros((24, 70, 35, 4)),
             anom_sd=np.ones(4))
    sal = prediccion.predecir(np.zeros((2, 3, 17, 13, 4)), ["2024070100", "2024070101"], EST)
    assert sal.shape == (2, 70, 35, 4)
    with pytest.raises(ValueError):
        prediccion.predecir(np.zeros((2, 17, 13, 4)), ["2024070100"] * 2, EST)


def test_noche_incompleta_no_se_muestra():
    horas = [datetime(2026, 7, 1, 18) + timedelta(hours=k) for k in range(14)]
    assert riesgo.noches_completas(horas)
    assert not riesgo.noches_completas(horas[:9])


def test_ventanas_y_hora_peru():
    X = np.arange(5, dtype=float)[:, None, None, None] * np.ones((5, 17, 13, 4))
    Xw, tw = datos.ventanas(X, np.array([f"20260701{h:02d}" for h in range(5)]))
    assert Xw.shape == (3, 3, 17, 13, 4) and list(Xw[0, :, 0, 0, 0]) == [0, 1, 2] and tw[0] == "2026070102"
    assert datos.a_hora_peru("2026070203") == datetime(2026, 7, 1, 22)


def test_cifra_en_unidad_equivocada():
    r = dict(lugar="Carhuaz", provincia="Carhuaz", altitud_m=2650, dia=1, mes=7, nivel="rojo", tmin_c=-1.5,
             hora_tmin="05:00", hora_inicio_riesgo="23:00", humedad_pct=60, viento_max_kmh=12, horas_con_datos=14)
    bueno = "Helada en Carhuaz: -1.5 °C a las 05:00, humedad 60 %."
    assert aviso.validar(bueno, r)[0]
    assert not aviso.validar(bueno + " Se sentirá como 12 °C.", r)[0]
    assert not aviso.validar(bueno + " Noche del 1 de agosto.", r)[0]
    for nivel, t in (("rojo", -1.5), ("ambar", 2.0), ("verde", 8.0)):
        x = {**r, "nivel": nivel, "tmin_c": t}
        assert aviso.validar(textos.plantilla(x, "es"), x)[0]
        assert textos.plantilla(x, "qu")


def test_nombre_de_un_punto(monkeypatch):
    from nucleo import geo
    assert geo.mas_cercano(-9.1217, -77.6042, [])[0] == "Nevado Huascarán"

    class R:
        def __init__(self, d): self.d = d
        def raise_for_status(self): pass
        def json(self): return {"address": self.d}

    monkeypatch.setattr(geo.requests, "get", lambda *a, **k: R({"village": "Ejemplo", "county": "X"}))
    assert geo.nombre_osm(-9.3, -77.5) == "Ejemplo"
    monkeypatch.setattr(geo.requests, "get", lambda *a, **k: R({"county": "X", "road": "Y"}))
    assert geo.nombre_osm(-9.3, -77.5) is None


def test_boletin_ligero_sin_javascript():
    from datetime import date
    from nucleo import boletin, estilo
    f = [dict(lugar="Carhuaz", nivel="verde", tmin_c=6.4, hora_tmin="05:00", hora_inicio_riesgo=None, altitud_m=2650)]
    html = boletin.pagina_ligera(f, date(2026, 12, 4), "es")
    assert "Carhuaz" in html and "<script" not in html and len(html.encode()) < 5000
    assert "<table" in estilo.tabla(f, textos.T["es"])


def test_quechua_sin_mezclas_y_tabla_accesible():
    from nucleo import estilo
    qu = " ".join([str(v) for v in textos.T["qu"].values()] + list(textos.DECISION["qu"].values()))
    for mal in ("amanu", "captin", "A y B", "chakraykita y", "Taapakuy", " o ishkay"):
        assert mal not in qu
    assert set(textos.T["es"]) == set(textos.T["qu"])
    f = [dict(lugar="Carhuaz", nivel="rojo", tmin_c=-1.0, hora_tmin="05:00", altitud_m=2650)]
    assert 'scope="row"' in estilo.tabla(f, textos.T["es"])


def test_horas_de_la_noche_y_aviso_no_oficial():
    from nucleo import boletin, estilo
    horas = [datetime(2026, 7, 1, 18) + timedelta(hours=k) for k in range(14)]
    temps = [8.0] * 14
    temps[11] = -1.2                      # 05:00, fuera de los cortes de 3 horas
    html = estilo.horas_noche(temps, horas, [riesgo.nivel(v) for v in temps], textos.T["es"])
    assert html.count("<li") == 6 and "05:00" in html and "-1.2°" in html and "La más fría" in html
    f = [dict(lugar="Carhuaz", nivel="verde", tmin_c=6.4, hora_tmin="05:00", hora_inicio_riesgo=None, altitud_m=2650)]
    for i in ("es", "qu"):
        assert textos.T[i]["no_oficial"] in boletin.texto(f, horas[0].date(), i)
        assert textos.T[i]["no_oficial"] in boletin.pagina_ligera(f, horas[0].date(), i)


def test_csv_municipio():
    import csv
    from datetime import date
    from nucleo import boletin
    base = dict(provincia="Carhuaz", altitud_m=2650, hora_tmin="05:00", hora_inicio_riesgo=None,
                humedad_pct=70, viento_max_kmh=9)
    f = [dict(base, lugar="Carhuaz", nivel="verde", tmin_c=6.4), dict(base, lugar="Recuay", nivel="rojo", tmin_c=-1.0)]
    crudo = boletin.tabla_csv(f, date(2026, 12, 4), "es", demo=True)
    assert crudo.startswith(b"\xef\xbb\xbf")
    filas = list(csv.DictReader(crudo.decode("utf-8-sig").splitlines()))
    assert [r["pueblo"] for r in filas] == ["Recuay", "Carhuaz"]  # primero el de más riesgo
    assert filas[0]["minima_c"] == "-1.0" and filas[0]["datos"] == "demo"
    assert filas[0]["advertencia"] == textos.T["es"]["no_oficial"]
