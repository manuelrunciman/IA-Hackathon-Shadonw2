"""
shadonw · Interfaz (Streamlit): ¿dónde hará más frío, en A o en B?

    streamlit run app/main.py

Con data/static.npz y models/model_final.pt usa el GFS actual + nuestro modelo (T06).
Si faltan, muestra app/ejemplo.json para poder avanzar la pantalla sin modelo.
Siguientes: lugares con nombre (T21), semáforo (T22), mapa (T07).
"""
import json

import streamlit as st

from config import EJEMPLO_JSON
from consulta import hora_corta, resumen, utc_a_lima
import servicio

st.set_page_config(page_title="shadonw · Comparador de frío", page_icon="❄️", layout="centered")
st.title("❄️ ¿Dónde hará más frío?")
st.caption("Comparación de temperatura entre dos lugares de la Cordillera Blanca, a 3 km de resolución.")


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo_y_static():
    static = servicio.cargar_static()
    return servicio.cargar_modelo(static), static


@st.cache_data(ttl=servicio.CACHE_HORAS * 3600, show_spinner="Bajando el pronóstico GFS y calculando el mapa de 3 km…")
def pronostico():
    modelo, _ = modelo_y_static()
    return servicio.pronostico_actual(modelo)


def mostrar(resp):
    hora = utc_a_lima(resp["valid_time_utc"])
    st.subheader(f"Pronóstico para el {hora:%d/%m a las %H:%M} (hora de Lima)")
    for col, p in zip(st.columns(2), resp["points"]):
        with col:
            valor = f"{p['temperature_c']:.1f} °C" if p["status"] == "ok" else "—"
            st.metric(f"Lugar {p['label']}", valor)
            if p["status"] == "outside":
                st.caption("Fuera de cobertura")
            elif p["status"] == "missing":
                st.caption("Sin dato a esta hora")
    st.markdown(f"### {resumen(resp)}")


# ---------------------------------------------------------------------------
try:
    _, static = modelo_y_static()
except servicio.FaltaArchivo as e:
    st.warning(f"Modo de ejemplo: {e}", icon="⚠️")
    mostrar(json.loads(EJEMPLO_JSON.read_text(encoding="utf-8")))
    st.stop()

try:
    p = pronostico()
except Exception as e:  # sin internet, Open-Meteo caído, límite de llamadas…
    st.error(f"No se pudo bajar el pronóstico GFS de Open-Meteo: {e}", icon="🛰️")
    if st.button("Reintentar"):
        pronostico.clear()
        st.rerun()
    st.stop()

# Lugares: por ahora coordenadas (T21 los reemplaza por nombres de caseríos)
with st.sidebar:
    st.header("Lugares")
    a_lat = st.number_input("A · latitud", value=-9.527, format="%.3f")
    a_lon = st.number_input("A · longitud", value=-77.528, format="%.3f")
    b_lat = st.number_input("B · latitud", value=-9.282, format="%.3f")
    b_lon = st.number_input("B · longitud", value=-77.646, format="%.3f")

idx = servicio.horas_futuras(p)
etiqueta = {i: hora_corta(p.times[i]) for i in idx}
i_hora = st.select_slider("Hora (Lima)", options=idx, format_func=etiqueta.get)

resp = servicio.consultar(p, i_hora, [("A", a_lat, a_lon), ("B", b_lat, b_lon)], static)
mostrar(resp)

lat, lon, tmin, alt = servicio.punto_mas_frio(p, i_hora, static)
st.caption(f"Punto más frío de la zona a esa hora: {tmin} °C (lat {lat:.2f}, lon {lon:.2f}, {alt:.0f} m).")
st.caption(f"GFS consultado: {utc_a_lima(p.retrieved_at_utc):%d/%m %H:%M} (Lima) · "
           f"modelo: {p.model_version} · resolución 3 km")
