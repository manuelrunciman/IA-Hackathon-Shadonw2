"""Pruebas de app/textos.py y humo de app/main.py (bilingüe, semáforo y modo ejemplo)."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import textos

RAIZ = Path(__file__).resolve().parent.parent
TIMES = np.array([f"20261201{h:02d}" for h in range(24)])
HOY = "2026113015"  # lun 30/11 10:00 Lima


def test_diccionario_es_y_qu_tienen_mismas_claves():
    assert set(textos.TEXTOS["es"]) == set(textos.TEXTOS["qu"])
    assert textos.ESTADO_TRADUCCION["qu"] == "PENDIENTE DE REVISIÓN"
    assert "PENDIENTE DE REVISIÓN" in textos.texto("aviso_revision_idioma", "qu")


def test_texto_respaldo_a_castellano():
    assert textos.texto("titulo", "es") == "¿Dónde hará más frío?"
    assert textos.texto("titulo", "idioma_invalido") == "¿Dónde hará más frío?"
    assert textos.texto("lugar_a", "qu") == "Sitiu A"


def test_etiqueta_nivel_siempre_lleva_color_y_texto():
    for lang in ("es", "qu"):
        for cod in ("helada", "riesgo", "sin_helada"):
            et = textos.etiqueta_nivel(cod, lang)
            assert et["color"] in ("🔴", "🟠", "🟢")
            assert len(et["texto"]) >= 3
            assert et["mayus"] == et["mayus"].upper()
    desconocido = textos.etiqueta_nivel(None, "es")
    assert desconocido["color"] == "⚪" and "SIN DATO" in desconocido["mayus"]


def test_dia_y_hora_en_castellano_y_runasimi():
    assert textos.texto_dia("2026113020", hoy=HOY, idioma="es") == "hoy"
    assert textos.texto_dia("2026120110", hoy=HOY, idioma="es") == "mañana"
    assert textos.texto_hora("2026120110", idioma="es") == "a las 5 de la madrugada"

    assert textos.texto_dia("2026113020", hoy=HOY, idioma="qu") == "kunan"
    assert textos.texto_dia("2026120110", hoy=HOY, idioma="qu") == "waray"
    assert "5 a. m." in textos.texto_hora("2026120110", idioma="qu")
    assert "12 m." in textos.texto_hora("2026120117", idioma="qu")


def test_resumen_noche_casos():
    # B más frío con helada
    r = textos.resumen_noche("Huaraz", (11, 4.5), "Recuay", (10, -1.5), TIMES, hoy=HOY, idioma="es")
    assert r["estado"] == "ok"
    assert r["lugar_mas_frio"] == "Recuay"
    assert r["temp_c"] == -1.5 and r["nivel"] == "helada"
    assert "mañana a las 5 de la madrugada" in r["cuando"]
    assert "6.0 °C más frío que Huaraz" in r["detalle"]

    # Empate
    r_emp = textos.resumen_noche("A", (10, 2.0), "B", (10, 2.0), TIMES, hoy=HOY, idioma="es")
    assert r_emp["estado"] == "empate" and r_emp["nivel"] == "riesgo"

    # Misma celda
    r_cel = textos.resumen_noche("A", (10, 5.0), "B", (10, 5.0), TIMES, hoy=HOY, idioma="es", misma_celda=True)
    assert r_cel["estado"] == "misma_celda" and r_cel["nivel"] == "sin_helada"

    # Solo uno dentro de cobertura
    r_uno = textos.resumen_noche("Huaraz", (10, 1.0), "Lejos", None, TIMES, hoy=HOY, idioma="es")
    assert r_uno["estado"] == "solo_uno" and r_uno["lugar_mas_frio"] == "Huaraz"

    # Ambos fuera
    r_out = textos.resumen_noche("Lejos1", None, "Lejos2", None, TIMES, hoy=HOY, idioma="es")
    assert r_out["estado"] == "sin_cobertura" and r_out["temp_c"] is None and r_out["nivel"] is None

    # En Runasimi
    r_qu = textos.resumen_noche("Huaraz", (11, 4.5), "Recuay", (10, -1.5), TIMES, hoy=HOY, idioma="qu")
    assert r_qu["estado"] == "ok" and "Recuay" in r_qu["titulo"] and "waray" in r_qu["cuando"]


def test_resumen_comparacion_es_y_qu():
    resp = {
        "resolution_km": 3,
        "points": [
            {"label": "A", "name": "Huaraz", "status": "ok", "cell": [10, 10], "temperature_c": 5.0, "level": "sin_helada"},
            {"label": "B", "name": "Recuay", "status": "ok", "cell": [12, 10], "temperature_c": -1.0, "level": "helada"},
        ],
    }
    assert textos.resumen_comparacion(resp, "es") == "Recuay estará 6.0 °C más frío que Huaraz."
    assert "Recuay" in textos.resumen_comparacion(resp, "qu") and "6.0 °C" in textos.resumen_comparacion(resp, "qu")

    resp_out = {
        "resolution_km": 3,
        "points": [
            {"label": "A", "name": "Huaraz", "status": "outside", "cell": None, "temperature_c": None, "level": None},
            {"label": "B", "name": "Recuay", "status": "ok", "cell": [12, 10], "temperature_c": -1.0, "level": "helada"},
        ],
    }
    assert "fuera" in textos.resumen_comparacion(resp_out, "es")
    assert "karuchaw" in textos.resumen_comparacion(resp_out, "qu")


def test_formatear_lugar_y_completar_niveles():
    lugar = {"nombre": "Recuay", "distrito": "Recuay", "provincia": "Recuay", "altitud_m": 3400}
    assert textos.formatear_lugar(lugar) == "Recuay · 3400 m (Recuay, Recuay)"

    ejemplo = {
        "valid_time_utc": "2026-11-25T09:00:00Z",
        "points": [
            {"label": "A", "status": "ok", "cell": [12, 10], "temperature_c": -1.0},
            {"label": "B", "status": "ok", "cell": [13, 10], "temperature_c": 2.0},
        ],
    }
    res = textos.completar_niveles(ejemplo)
    assert [p["level"] for p in res["points"]] == ["helada", "riesgo"]
    assert "level" not in ejemplo["points"][0]  # no muta la entrada


def test_app_arranca_en_modo_ejemplo_es_y_qu(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import servicio

    monkeypatch.setattr(servicio, "cargar_modelo", lambda *a, **kw: (_ for _ in ()).throw(servicio.FaltaArchivo("sin pesos")))
    at = AppTest.from_file(str(RAIZ / "app/main.py")).run(timeout=15)
    assert not at.exception
    assert any("Modo de ejemplo" in w.value for w in at.warning)
    # Cambiar al interruptor Runasimi
    at.radio(key="idioma_ui").set_value("qu").run(timeout=15)
    assert not at.exception
    assert any("PENDIENTE DE REVISIÓN" in m.value for m in at.markdown)


def test_app_arranca_en_modo_real_con_pronostico_sintetico(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import servicio

    lats = np.linspace(-10.26, -8.40, 70)
    lons = np.linspace(-78.03, -77.10, 35)
    static_falso = {
        "dem": np.linspace(1500, 5500, 70 * 35).reshape(70, 35).astype(np.float32),
        "wrf_lats": lats,
        "wrf_lons": lons,
        "gfs_lats": np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2),
        "gfs_lons": np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2),
    }
    Y = np.full((24, 70, 35, 4), 280.0, dtype=np.float32)
    Y[10, :, :, 1] = 272.15  # -1.0 °C (helada) a las 10 UTC (5 a. m. Lima)
    X = np.full((24, 17, 13, 4), 278.0, dtype=np.float32)
    pron_falso = servicio.Pronostico(
        Y=Y,
        times=TIMES,
        retrieved_at_utc=datetime(2026, 12, 1, 0, tzinfo=timezone.utc),
        model_version="test-v1",
        X=X,
    )

    monkeypatch.setattr(servicio, "cargar_static", lambda *a, **kw: static_falso)
    monkeypatch.setattr(servicio, "cargar_modelo", lambda *a, **kw: object())
    monkeypatch.setattr(servicio, "pronostico_actual", lambda *a, **kw: pron_falso)

    at = AppTest.from_file(str(RAIZ / "app/main.py")).run(timeout=20)
    assert not at.exception
    assert len(at.tabs) == 2
    assert any("HELADA" in m.value for m in at.markdown)
    # Alternar capa del mapa a GFS 27 km
    at.radio(key="capa_mapa_ui").set_value("gfs").run(timeout=20)
    assert not at.exception
    assert any("GFS 27 km" in m.value for m in at.markdown)
    # Probar cambio a Runasimi en modo real
    at.radio(key="idioma_ui").set_value("qu").run(timeout=20)
    assert not at.exception
    assert any("QASA" in m.value for m in at.markdown)


def test_modo_demo_noche_fria_muestra_aviso_historico(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import servicio

    lats = np.linspace(-10.26, -8.40, 70)
    lons = np.linspace(-78.03, -77.10, 35)
    static_falso = {
        "dem": np.linspace(1500, 5500, 70 * 35).reshape(70, 35).astype(np.float32),
        "wrf_lats": lats,
        "wrf_lons": lons,
        "gfs_lats": np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2),
        "gfs_lons": np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2),
    }
    times_hist = np.array([f"20250712{h:02d}" for h in range(24)])
    Y = np.full((24, 70, 35, 4), 271.15, dtype=np.float32)  # -2.0 °C
    X = np.full((24, 17, 13, 4), 272.0, dtype=np.float32)
    pron_actual = servicio.Pronostico(
        Y=np.full((24, 70, 35, 4), 283.15, dtype=np.float32),
        times=TIMES,
        retrieved_at_utc=datetime(2026, 12, 1, 0, tzinfo=timezone.utc),
        model_version="test-v1",
        X=X,
    )
    pron_hist = servicio.Pronostico(
        Y=Y,
        times=times_hist,
        retrieved_at_utc=datetime(2026, 12, 1, 0, tzinfo=timezone.utc),
        model_version="test-v1",
        X=X,
        historico=True,
    )

    monkeypatch.setattr(servicio, "cargar_static", lambda *a, **kw: static_falso)
    monkeypatch.setattr(servicio, "cargar_modelo", lambda *a, **kw: object())
    monkeypatch.setattr(servicio, "pronostico_actual", lambda *a, **kw: pron_actual)
    monkeypatch.setattr(servicio, "pronostico_historico", lambda *a, **kw: pron_hist)

    at = AppTest.from_file(str(RAIZ / "app/main.py")).run(timeout=20)
    assert not at.exception
    at.sidebar.toggle(key="modo_demo_noche_fria").set_value(True).run(timeout=20)
    assert not at.exception
    assert any("NO es el pronóstico de hoy" in m.value for m in at.markdown)
    assert any("HELADA" in m.value for m in at.markdown)
