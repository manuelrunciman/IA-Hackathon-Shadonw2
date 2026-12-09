"""python -m pytest tests"""
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from nucleo import aviso, riesgo, textos  # noqa: E402


def ejemplo(tmin=-1.5):
    horas = [datetime(2026, 7, 1, 18) + timedelta(hours=k) for k in range(14)]
    sal = np.zeros((14, 70, 35, 4))
    sal[..., 0], sal[..., 1] = 60, 280.15
    sal[11, :, :, 1] = 273.15 + tmin
    lugar = dict(nombre="Carhuaz", provincia="Carhuaz", altitud=2650, i=1, j=1)
    return riesgo.resumen(sal, horas, list(range(14)), lugar, date(2026, 7, 1))


def test_semaforo():
    assert [riesgo.nivel(v) for v in (-1, 0, 2, 4, 4.1)] == ["rojo", "rojo", "ambar", "ambar", "verde"]
    r = ejemplo()
    assert (r["tmin_c"], r["hora_tmin"], r["nivel"]) == (-1.5, "05:00", "rojo")


def test_plantillas_pasan_validacion():
    for t in (-1.5, 2.0, 8.0):
        r = ejemplo(t)
        assert aviso.validar(textos.plantilla(r, "es"), r)[0], textos.plantilla(r, "es")


def test_validacion_rechaza_inventos():
    r = ejemplo()
    bueno = "Helada en Carhuaz: -1,5 °C a las 05:00. Tapa tus cultivos."
    assert aviso.validar(bueno, r)[0]
    for malo in (bueno.replace("-1,5", "-3"), bueno.replace("05:00", "04:00"),
                 bueno + " Dura 6 horas.", bueno + " Dura seis horas.",
                 bueno.replace("Carhuaz", "Caraz"), "Sin riesgo en Carhuaz: -1.5 °C. No hay helada."):
        assert not aviso.validar(malo, r)[0], malo


def test_ia_rechazada_usa_plantilla(monkeypatch):
    r = ejemplo()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(aviso, "_llamar_llm", lambda _: "Helada en Carhuaz de -9 °C.")
    texto, origen = aviso.redactar(r, "es", usar_ia=True)
    assert texto == textos.plantilla(r, "es") and "rechazada" in origen
