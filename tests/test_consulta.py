"""Casos de prueba de SDD_Shadonw/docs/diseno-tecnico.md.   Correr:  pytest"""
import numpy as np

from consulta import celda, comparar, dia_dicho, hora_dicha, k_a_c, nivel, resumen, utc_a_lima

# grilla de juguete: 70 × 35, latitudes crecientes (fila 0 = sur), longitudes crecientes (col 0 = oeste)
LATS = np.linspace(-10.0, -8.0, 70)
LONS = np.linspace(-78.0, -77.0, 35)


def mapa(valor_k=280.0):
    return np.full((70, 35), valor_k, dtype=np.float32)


def test_kelvin_a_celsius():
    assert round(k_a_c(272.15), 2) == -1.0
    assert round(k_a_c(275.15), 2) == 2.0


def test_a_mas_frio_que_b():
    m = mapa()
    m[celda(-9.5, -77.5, LATS, LONS)] = 272.15
    m[celda(-8.5, -77.5, LATS, LONS)] = 275.15
    r = comparar(m, [("A", -9.5, -77.5), ("B", -8.5, -77.5)], LATS, LONS, "2026112509", "test")
    a, b = r["points"]
    assert (a["temperature_c"], b["temperature_c"]) == (-1.0, 2.0)
    assert resumen(r) == "A estará 3.0 °C más frío que B."


def test_utc_a_lima_cambia_de_fecha():
    t = utc_a_lima("2026112500")
    assert (t.day, t.hour) == (24, 19)


def test_fila_0_es_sur_y_col_0_es_oeste():
    assert celda(-10.0, -78.0, LATS, LONS) == (0, 0)
    assert celda(-8.0, -77.0, LATS, LONS) == (69, 34)


def test_misma_celda():
    r = comparar(mapa(), [("A", -9.0, -77.5), ("B", -9.0001, -77.5001)], LATS, LONS, "2026112509", "test")
    assert r["points"][0]["cell"] == r["points"][1]["cell"]
    assert "misma celda" in resumen(r)


def test_fuera_de_cobertura():
    r = comparar(mapa(), [("A", -9.0, -77.5), ("B", -12.0, -77.5)], LATS, LONS, "2026112509", "test")
    b = r["points"][1]
    assert b == dict(label="B", name=None, status="outside", cell=None, temperature_c=None, level=None)
    assert "fuera" in resumen(r)


def test_dato_ausente():
    m = mapa(); m[celda(-9.0, -77.5, LATS, LONS)] = np.nan
    r = comparar(m, [("A", -9.0, -77.5), ("B", -8.5, -77.5)], LATS, LONS, "2026112509", "test")
    a = r["points"][0]
    assert a["status"] == "missing" and a["temperature_c"] is None and a["cell"] is not None
    assert "No hay dato" in resumen(r)


def test_formato_del_contrato():
    r = comparar(mapa(), [("A", -9.0, -77.5), ("B", -8.5, -77.5)], LATS, LONS, "2026112509", "v1",
                 retrieved_at_utc="2026-11-24T15:00:00Z")
    assert r["valid_time_utc"] == "2026-11-25T09:00:00Z"
    assert r["retrieved_at_utc"] == "2026-11-24T15:00:00Z"
    assert set(r) == {"valid_time_utc", "retrieved_at_utc", "model_version", "resolution_km", "points"}


def test_semaforo():
    assert [nivel(t) for t in (-2.0, 0.0, 0.1, 3.0, 3.1, None)] == ["helada", "helada", "riesgo", "riesgo", "sin_helada", None]


def test_hora_dicha():
    # UTC → Lima es -5 h
    assert hora_dicha("2026120110") == "a las 5 de la madrugada"
    assert hora_dicha("2026120105") == "a la medianoche"
    assert hora_dicha("2026120117") == "al mediodía"
    assert hora_dicha("2026120118") == "a la 1 de la tarde"
    assert hora_dicha("2026120200") == "a las 7 de la noche"


def test_dia_dicho():
    hoy = "2026113015"    # lun 30/11 10:00 Lima
    assert dia_dicho("2026113020", hoy) == "hoy"
    assert dia_dicho("2026120110", hoy) == "mañana"
    assert dia_dicho("2026120210", hoy) == "el miércoles"


def test_frase_con_nombres_y_nivel():
    m = mapa()
    m[celda(-9.5, -77.5, LATS, LONS)] = 272.15
    m[celda(-8.5, -77.5, LATS, LONS)] = 275.15
    r = comparar(m, [("A", -9.5, -77.5, "Recuay"), ("B", -8.5, -77.5, "Caraz")], LATS, LONS, "2026112509", "t")
    assert resumen(r) == "Recuay estará 3.0 °C más frío que Caraz."
    assert [x["level"] for x in r["points"]] == ["helada", "riesgo"]
