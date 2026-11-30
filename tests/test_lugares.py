"""T21: app/lugares.json — lugares con nombre dentro de la grilla WRF."""
import json
from pathlib import Path

LUGARES = json.loads((Path(__file__).resolve().parent.parent / "app" / "lugares.json").read_text(encoding="utf-8"))


def test_formato_y_sin_repetidos():
    assert len(LUGARES) >= 30
    for x in LUGARES:
        assert {"nombre", "distrito", "provincia", "lat", "lon", "altitud_m", "fuente"} <= set(x)
    assert len({(x["nombre"], x["distrito"]) for x in LUGARES}) == len(LUGARES)


def test_dentro_de_la_zona_del_modelo():
    # grilla WRF de static.npz: lat -10.26 a -8.40, lon -78.03 a -77.10 (+ media celda)
    for x in LUGARES:
        assert -10.28 <= x["lat"] <= -8.38 and -78.05 <= x["lon"] <= -77.08, x["nombre"]


def test_lugares_clave_para_la_demo():
    nombres = {x["nombre"] for x in LUGARES}
    assert {"Huaraz", "Carhuaz", "Yungay", "Caraz", "Recuay"} <= nombres
