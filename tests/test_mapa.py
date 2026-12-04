"""Pruebas de app/mapa.py (T07 / RF-03 / RF-04): orientación de grilla, escala compartida y mapa Folium."""
import numpy as np

import mapa

WRF_LATS = np.linspace(-10.26, -8.40, 70)   # fila 0 = SUR
WRF_LONS = np.linspace(-78.03, -77.10, 35)  # col 0 = OESTE
GFS_LATS = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)  # fila 0 = NORTE
GFS_LONS = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)    # col 0 = OESTE


def test_orientacion_wrf_fila_0_col_0_es_suroeste():
    """En WRF, fila 0 col 0 es la esquina Sur-Oeste y debe quedar abajo-izquierda (rgba[-1, 0])."""
    t_k = np.full((70, 35), 278.15, dtype=np.float32)  # 5 °C uniforme
    t_k[0, 0] = 263.15       # -10 °C en (fila 0, col 0) = Sur-Oeste
    t_k[-1, -1] = 293.15     # +20 °C en (fila 69, col 34) = Norte-Este

    rgba, bounds = mapa.armar_capa_grilla(t_k, WRF_LATS, WRF_LONS, vmin=-10.0, vmax=20.0, fila0_es_sur=True)
    assert rgba.shape == (70, 35, 4) and rgba.dtype == np.uint8

    # Límites: [[lat_sur, lon_oeste], [lat_norte, lon_este]]
    assert bounds[0][0] < WRF_LATS[0] < WRF_LATS[-1] < bounds[1][0]
    assert bounds[0][1] < WRF_LONS[0] < WRF_LONS[-1] < bounds[1][1]

    # En imagen norte-arriba: abajo-izquierda = rgba[-1, 0] (Sur-Oeste, frío = azul > rojo)
    sw = rgba[-1, 0]
    ne = rgba[0, -1]
    nw = rgba[0, 0]
    assert int(sw[2]) >= int(sw[0]) + 80   # azul dominante en Sur-Oeste
    assert int(ne[0]) >= int(ne[2]) + 80   # rojo dominante en Norte-Este
    assert not np.array_equal(nw[:3], sw[:3])


def test_orientacion_gfs_fila_0_es_norte():
    """En GFS, fila 0 es NORTE: (fila 0, col 0) queda arriba-izquierda (rgba[0, 0])."""
    t_k = np.full((17, 13), 278.15, dtype=np.float32)
    t_k[0, 0] = 263.15       # -10 °C en Norte-Oeste
    t_k[-1, 0] = 293.15      # +20 °C en Sur-Oeste

    rgba, bounds = mapa.armar_capa_grilla(t_k, GFS_LATS, GFS_LONS, vmin=-10.0, vmax=20.0, fila0_es_sur=False)
    assert rgba.shape == (17, 13, 4)
    assert bounds[0][0] < bounds[1][0] and bounds[0][1] < bounds[1][1]

    nw = rgba[0, 0]
    sw = rgba[-1, 0]
    assert int(nw[2]) >= int(nw[0]) + 80   # azul en Norte-Oeste
    assert int(sw[0]) >= int(sw[2]) + 80   # rojo en Sur-Oeste


def test_misma_escala_colores_entre_gfs_y_modelo():
    """RF-04: una misma temperatura en °C recibe exactamente el mismo RGBA en GFS 27 km y Modelo 3 km."""
    t_wrf = np.full((70, 35), 273.15, dtype=np.float32)
    t_wrf[0, 0] = 269.15   # -4 °C
    t_wrf[-1, -1] = 285.15 # +12 °C

    t_gfs = np.full((17, 13), 273.15, dtype=np.float32)
    t_gfs[2, 2] = 288.15   # +15 °C

    vmin, vmax = mapa.escala_compartida(t_wrf, t_gfs)
    assert vmin <= -4.0 and vmax >= 15.0

    rgba_wrf, _ = mapa.armar_capa_grilla(t_wrf, WRF_LATS, WRF_LONS, vmin, vmax, fila0_es_sur=True)
    rgba_gfs, _ = mapa.armar_capa_grilla(t_gfs, GFS_LATS, GFS_LONS, vmin, vmax, fila0_es_sur=False)

    # Ambas celdas centrales están a 273.15 K (0 °C): deben tener idéntico color RGBA
    assert np.array_equal(rgba_wrf[35, 17], rgba_gfs[8, 6])


def test_celdas_nan_quedan_transparentes():
    t_k = np.full((10, 10), 275.15, dtype=np.float32)
    t_k[0, 0] = np.nan
    rgba, _ = mapa.armar_capa_grilla(t_k, np.linspace(-10, -9, 10), np.linspace(-78, -77, 10), -5, 15, fila0_es_sur=True)
    assert rgba[-1, 0, 3] == 0
    assert rgba[0, 0, 3] > 0


def test_recortar_gfs_cubre_zona_wrf():
    t_gfs = np.full((17, 13), 278.15, dtype=np.float32)
    sub, lats_sub, lons_sub = mapa.recortar_gfs_a_zona(t_gfs, GFS_LATS, GFS_LONS, WRF_LATS, WRF_LONS)
    assert sub.shape == (len(lats_sub), len(lons_sub))
    assert sub.shape[0] < 17 and sub.shape[1] < 13
    lim_gfs = mapa.limites_grilla(lats_sub, lons_sub)
    assert lim_gfs[0][0] <= WRF_LATS.min() and lim_gfs[1][0] >= WRF_LATS.max()
    assert lim_gfs[0][1] <= WRF_LONS.min() and lim_gfs[1][1] >= WRF_LONS.max()


def test_construir_mapa_incluye_leyenda_lugares_y_punto_mas_frio():
    t_wrf = np.full((70, 35), 275.15, dtype=np.float32)
    lugares = [
        {"nombre": "Huaraz", "distrito": "Huaraz", "provincia": "Huaraz", "lat": -9.53, "lon": -77.53, "altitud_m": 3187},
        {"nombre": "Recuay", "distrito": "Recuay", "provincia": "Recuay", "lat": -9.72, "lon": -77.45, "altitud_m": 3532},
    ]
    m = mapa.construir_mapa(
        t_wrf,
        WRF_LATS,
        WRF_LONS,
        vmin=-5.0,
        vmax=15.0,
        fila0_es_sur=True,
        titulo_capa="Nuestro modelo 3 km",
        lugares=lugares,
        punto_a=(-9.53, -77.53, "Huaraz"),
        punto_b=(-9.72, -77.45, "Recuay"),
        mas_frio=(-9.10, -77.60, -3.5, 5120.0),
    )
    html_mapa = m.get_root().render()
    assert "Huaraz" in html_mapa and "Recuay" in html_mapa
    assert "-3.5 °C" in html_mapa and "5120 m" in html_mapa
    assert "Nuestro modelo 3 km" in html_mapa
    assert "OpenTopoMap" in html_mapa

    ley = mapa.leyenda_html(-5.0, 15.0, "GFS 27 km")
    assert "GFS 27 km" in ley and "0 °C" in ley and "-5 °C" in ley and "15 °C" in ley
