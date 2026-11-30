"""T23: ranking por provincia y boletín."""
from datetime import datetime, timezone

import numpy as np

import boletin
import servicio

LATS, LONS = np.linspace(-10.26, -8.40, 70), np.linspace(-78.03, -77.10, 35)
STATIC = dict(wrf_lats=LATS, wrf_lons=LONS)
TIMES = np.array([f"20261130{h:02d}" for h in range(24)])
AHORA = datetime(2026, 11, 30, 0, tzinfo=timezone.utc)
LUGARES = [dict(nombre="Alto", distrito="D1", provincia="P", lat=float(LATS[10]), lon=float(LONS[10]), altitud_m=4200),
           dict(nombre="Medio", distrito="D1", provincia="P", lat=float(LATS[30]), lon=float(LONS[20]), altitud_m=3300),
           dict(nombre="Bajo", distrito="D2", provincia="P", lat=float(LATS[50]), lon=float(LONS[5]), altitud_m=2200),
           dict(nombre="Otra", distrito="D3", provincia="Q", lat=float(LATS[60]), lon=float(LONS[30]), altitud_m=3000)]


def pron():
    Y = np.full((24, 70, 35, 4), 285.0, np.float32)
    Y[10, 10, 10, 1] = 271.15      # Alto: −2 °C a las 10 UTC (5 a. m. Lima)
    Y[10, 30, 20, 1] = 274.65      # Medio: 1.5 °C
    return servicio.Pronostico(Y, TIMES, datetime(2026, 11, 30, 0, tzinfo=timezone.utc), "test")


def test_ranking_ordena_y_filtra_por_provincia():
    f = boletin.ranking(pron(), LUGARES, STATIC, provincia="P", ahora=AHORA)
    assert [x["lugar"] for x in f] == ["Alto", "Medio", "Bajo"]
    assert [x["nivel"] for x in f] == ["helada", "riesgo", "sin_helada"]
    assert boletin.resumen_niveles(f) == {"helada": 1, "riesgo": 1, "sin_helada": 1}


def test_texto_y_enlace_whatsapp():
    f = boletin.ranking(pron(), LUGARES, STATIC, provincia="P", ahora=AHORA)
    t = boletin.boletin_texto(f, "P", pron())
    assert "provincia de P" in t and "1 lugar(es) con helada" in t and "Alto (4200 m): -2 °C" in t
    assert boletin.enlace_whatsapp(t).startswith("https://wa.me/?text=%E2%9D%84")


def test_imagen_png():
    png = boletin.boletin_imagen(boletin.ranking(pron(), LUGARES, STATIC, ahora=AHORA), "P", pron())
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000
