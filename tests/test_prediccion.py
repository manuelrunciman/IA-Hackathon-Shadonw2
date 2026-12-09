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


def test_aviso_no_oficial_en_los_boletines():
    from nucleo import boletin
    horas = [datetime(2026, 7, 1, 18)]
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


def test_colores_del_mapa_coinciden_con_la_leyenda():
    import base64
    import io
    import numpy as np
    from matplotlib.image import imread
    from nucleo import mapa
    lat, lon = np.meshgrid(np.linspace(-11.25, -7.25, 17), np.linspace(-79, -76, 13), indexing="ij")
    m = mapa.construir(np.full((17, 13), -1.4), lat, lon, "tmin", [[-10.2, -78.0], [-8.3, -77.0]])
    capa = next(c for c in m._children.values() if type(c).__name__ == "ImageOverlay")
    pixel = imread(io.BytesIO(base64.b64decode(capa.url.split(",", 1)[1])), format="png")[0, 0]
    colores, vmin, vmax = mapa.ESCALAS["tmin"][1:]
    esperado = mapa.LinearColormap(colores, vmin=vmin, vmax=vmax).rgba_floats_tuple(-1.4)
    assert np.allclose(pixel, esperado, atol=0.02)


def test_municipio_prioriza_y_avisa_a_tiempo():
    from datetime import date
    from nucleo import boletin, estilo
    f = [dict(lugar="Verde", nivel="verde", tmin_c=7.0, hora_tmin="05:00", hora_inicio_riesgo=None),
         dict(lugar="Tarde", nivel="rojo", tmin_c=-3.0, hora_tmin="05:00", hora_inicio_riesgo="01:00"),
         dict(lugar="Pronto", nivel="rojo", tmin_c=-1.0, hora_tmin="05:00", hora_inicio_riesgo="23:00")]
    assert [r["lugar"] for r in estilo.prioridad(f)] == ["Pronto", "Tarde"]  # 23:00 va antes que 01:00
    msg = boletin.texto(f, date(2026, 12, 5), "es")
    assert "antes de las 23:00" in msg and "Sin helada: Verde." in msg
    assert "empieza a las 23:00" in estilo.resumen_muni(f, textos.T["es"])
    assert "Ningún pueblo" in estilo.resumen_muni(f[:1], textos.T["es"])


def test_primero_lo_que_se_espera_y_luego_que_hacer():
    from nucleo import estilo
    r = dict(lugar="Huaraz", nivel="rojo", tmin_c=-1.0, hora_tmin="05:00")
    html = estilo.cielo(r, textos.T["es"], "Tapa tus cultivos.", espera="Se espera helada.")
    assert html.index("Se espera helada.") < html.index("Qué hacer") < html.index("Tapa tus cultivos.")


def test_cifras_de_la_zona_y_punto_de_rocio():
    import numpy as np
    sal = np.full((2, 70, 35, 4), 283.15)
    sal[1, :35, :, 1] = 272.15            # media zona a -1 °C
    z = riesgo.zona(sal, [0, 1])
    assert z["pct_helada"] == 50 and z["pct_riesgo"] == 50 and z["minima_c"] == -1.0 and z["media_c"] == 4.5
    assert riesgo.punto_rocio(5.0, 100) == 5.0 and riesgo.punto_rocio(5.0, 104) == 5.0
    assert riesgo.punto_rocio(5.0, 60) < 0


def test_tres_dias_y_panel_por_hora():
    from nucleo import estilo
    horas = [datetime(2026, 12, 4, 8) + timedelta(hours=k) for k in range(100)]
    dias = riesgo.tres_dias(horas, datetime(2026, 12, 5).date())
    assert [d.day for d in dias] == [5, 6, 7] and all(len(v) == 24 for v in dias.values())
    assert horas[dias[datetime(2026, 12, 5).date()][-1]] == datetime(2026, 12, 6, 7)  # incluye toda la noche
    temps = [5.0] * 24
    temps[20] = -1.0
    html = estilo.panel_horas(temps, temps, horas[:24], "°C", "Temperatura", textos.T["es"])
    assert 'class="cero"' in html and "-1.0°" in html and "<script" not in html
    assert 'class="cero"' not in estilo.panel_horas([60.0] * 24, temps, horas[:24], "%", "Humedad", textos.T["es"])


def test_mapa_animado_momento_y_graficas():
    import numpy as np
    from nucleo import estilo, mapa
    sal = np.full((3, 70, 35, 4), 283.15)
    sal[2, ..., 1] = 272.15
    assert mapa.momento(sal, [0, 1, 2], "tmin", 5, 5) == 2
    lat, lon = np.meshgrid(np.linspace(-10.5, -8.4, 70), np.linspace(-78, -77, 35), indexing="ij")
    html = mapa.animado(mapa.serie(sal, [0, 1, 2], "tmin"), ["18:00", "19:00", "20:00"], lat, lon, "tmin",
                        [[-10.5, -78.0], [-8.4, -77.0]], [], ["Reproducir", "Pausar", "Hora"])
    assert html.count("data:image/png;base64") >= 3 and "20:00" in html and "setUrl" in html
    f = [dict(lugar="Recuay", nivel="rojo", tmin_c=-2.0), dict(lugar="Caraz", nivel="verde", tmin_c=8.0)]
    g = estilo.grafica_pueblos(f, textos.T["es"])
    assert "-2.0°" in g and "Recuay" in g and "width:" in g
    assert "Helada: 1" in estilo.grafica_noches([("Hoy", f)], textos.T["es"])
