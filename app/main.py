"""
shadonw · Interfaz (Streamlit): ¿dónde hará más frío, en A o en B?

    streamlit run app/main.py

Con data/static.npz y models/model_final.pt usa el GFS actual + nuestro modelo (T06).
Si faltan, muestra app/ejemplo.json para poder avanzar la pantalla sin modelo.
Pensada para celular: todo en una columna, números grandes, semáforo y frases cortas.
"""
import json

import streamlit as st

from config import EJEMPLO_JSON
from consulta import NIVELES, dia_dicho, hora_corta, hora_dicha, resumen, utc_a_lima
import boletin
import servicio

st.set_page_config(page_title="shadonw · ¿Dónde hará más frío?", page_icon="❄️", layout="centered")
st.markdown("""<style>
.tarjeta {border-radius: 14px; padding: 14px 16px; margin-bottom: 8px; border: 1px solid rgba(128,128,128,.35);}
.tarjeta .lugar {font-size: 1.05rem; opacity: .85;}
.tarjeta .temp {font-size: 2.6rem; font-weight: 700; line-height: 1.1;}
.tarjeta .nivel {font-size: 1.05rem;}
.frase {font-size: 1.35rem; font-weight: 600; margin: 6px 0 14px;}
</style>""", unsafe_allow_html=True)

st.title("❄️ ¿Dónde hará más frío?")
st.caption("Pronóstico de temperatura a 3 km para el Callejón de Huaylas y la Cordillera Blanca.")


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo_y_static():
    static = servicio.cargar_static()
    return servicio.cargar_modelo(static), static


@st.cache_data(ttl=servicio.CACHE_HORAS * 3600, show_spinner="Bajando el pronóstico y calculando el mapa de 3 km…")
def pronostico():
    modelo, _ = modelo_y_static()
    return servicio.pronostico_actual(modelo)


def tarjeta(p):
    """Tarjeta grande de un lugar con semáforo."""
    nombre = p.get("name") or f"Lugar {p['label']}"
    if p["status"] == "ok":
        nv = NIVELES[p["level"]]
        cuerpo = (f"<div class='temp'>{p['temperature_c']:.1f} °C</div>"
                  f"<div class='nivel'>{nv['color']} {nv['texto']}</div>")
    else:
        cuerpo = ("<div class='temp'>—</div><div class='nivel'>"
                  + ("Fuera de cobertura" if p["status"] == "outside" else "Sin dato a esta hora") + "</div>")
    st.markdown(f"<div class='tarjeta'><div class='lugar'>{p['label']} · {nombre}</div>{cuerpo}</div>",
                unsafe_allow_html=True)


def elegir_lugar(etiqueta, lugares, por_defecto):
    """Selector por nombre (se puede escribir para buscar) + opción de coordenadas."""
    nombres = [f"{x['nombre']} ({x['distrito']}, {x['provincia']})" for x in lugares] + ["📍 Otro punto (coordenadas)"]
    i = st.selectbox(etiqueta, range(len(nombres)), index=por_defecto, format_func=nombres.__getitem__)
    if i < len(lugares):
        x = lugares[i]
        return x["lat"], x["lon"], x["nombre"]
    c1, c2 = st.columns(2)
    lat = c1.number_input(f"{etiqueta} · latitud", value=-9.40, format="%.3f")
    lon = c2.number_input(f"{etiqueta} · longitud", value=-77.55, format="%.3f")
    return lat, lon, f"Punto ({lat:.3f}, {lon:.3f})"


# ---------------------------------------------------------------------------
try:
    _, static = modelo_y_static()
except servicio.FaltaArchivo as e:
    st.warning(f"Modo de ejemplo: {e}", icon="⚠️")
    resp = json.loads(EJEMPLO_JSON.read_text(encoding="utf-8"))
    st.subheader(f"{utc_a_lima(resp['valid_time_utc']):%d/%m · %H:%M} (hora de Lima)")
    for x in resp["points"]:
        x.setdefault("level", "helada" if x["temperature_c"] <= 0 else "riesgo" if x["temperature_c"] <= 3 else "sin_helada")
        tarjeta(x)
    st.markdown(f"<div class='frase'>{resumen(resp)}</div>", unsafe_allow_html=True)
    st.stop()

try:
    p = pronostico()
except Exception as e:  # sin internet, Open-Meteo caído, límite de llamadas…
    st.error(f"No se pudo bajar el pronóstico de Open-Meteo: {e}", icon="🛰️")
    if st.button("Reintentar"):
        pronostico.clear()
        st.rerun()
    st.stop()

lugares = servicio.cargar_lugares()
pos = {x["nombre"]: k for k, x in enumerate(lugares)}
tab_ganadero, tab_muni = st.tabs(["👨‍🌾 Comparar dos lugares", "🏛️ Municipalidad"])

with tab_ganadero:
    a_lat, a_lon, a_nom = elegir_lugar("Lugar A", lugares, pos.get("Huaraz", 0))
    b_lat, b_lon, b_nom = elegir_lugar("Lugar B", lugares, pos.get("Recuay", 1))

    # 1) Lo que más importa: el momento más frío de las próximas 24 h en cada lugar
    st.subheader("🌙 Lo más frío en las próximas 24 horas")
    for nom, lat, lon in ((a_nom, a_lat, a_lon), (b_nom, b_lat, b_lon)):
        m = servicio.minimo_proximas(p, lat, lon, static)
        if m is None:
            st.markdown(f"**{nom}**: fuera de la zona que cubre el modelo.")
            continue
        i, t = m
        nv = NIVELES["helada" if t <= 0 else "riesgo" if t <= 3 else "sin_helada"]
        st.markdown(f"{nv['color']} **{nom}**: **{t:.1f} °C** {dia_dicho(p.times[i])} {hora_dicha(p.times[i])}")

    # 2) Comparar A y B a una hora elegida
    st.subheader("🕐 Comparar a una hora")
    idx = servicio.horas_futuras(p)
    i_frio = servicio.minimo_proximas(p, a_lat, a_lon, static)
    i_hora = st.select_slider("Hora (Lima)", options=idx, value=i_frio[0] if i_frio else idx[0],
                              format_func=lambda i: hora_corta(p.times[i]))
    resp = servicio.consultar(p, i_hora, [("A", a_lat, a_lon, a_nom), ("B", b_lat, b_lon, b_nom)], static)
    st.caption(f"{dia_dicho(p.times[i_hora]).capitalize()} {hora_dicha(p.times[i_hora])}")
    if servicio.hora_dudosa(p.times[i_hora]):
        st.warning("A esta hora el modelo es menos confiable (los datos con que se entrenó tienen un salto a las 7 p. m.). "
                   "Mira también la hora anterior y la siguiente.", icon="⚠️")
    for x in resp["points"]:
        tarjeta(x)
    st.markdown(f"<div class='frase'>{resumen(resp)}</div>", unsafe_allow_html=True)

    # 3) Detalle y transparencia (RF-03, RF-05)
    lat, lon, tmin, alt = servicio.punto_mas_frio(p, i_hora, static)
    with st.expander("Más detalles"):
        st.markdown(f"- Punto más frío de toda la zona a esa hora: **{tmin} °C** a {alt:.0f} m (lat {lat:.2f}, lon {lon:.2f}).")
        st.markdown("- 🔴 Helada: 0 °C o menos · 🟠 Riesgo: de 0 a 3 °C (el pasto y el suelo pueden helar) · 🟢 Sin helada: más de 3 °C.")
        st.markdown(f"- Cada valor representa un cuadrado de {resp['resolution_km']} km; es la temperatura del aire a 2 m.")
        st.markdown(f"- Pronóstico GFS consultado el {utc_a_lima(p.retrieved_at_utc):%d/%m a las %H:%M} (Lima) · "
                    f"modelo {p.model_version}.")

# ---------------------------------------------------------------------------
with tab_muni:
    st.markdown("Para la **agencia agraria, defensa civil o la municipalidad**: los caseríos de la provincia "
                "ordenados del más frío al menos frío, y un boletín listo para difundir.")
    provincias = sorted({x["provincia"] for x in lugares}, key=lambda v: -sum(x["provincia"] == v for x in lugares))
    prov = st.selectbox("Provincia", provincias)
    filas = boletin.ranking(p, lugares, static, provincia=prov)
    n = boletin.resumen_niveles(filas)
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Helada", n["helada"]); c2.metric("🟠 Riesgo", n["riesgo"]); c3.metric("🟢 Sin helada", n["sin_helada"])
    st.dataframe(
        [{"": NIVELES[f["nivel"]]["color"], "Lugar": f["lugar"], "Distrito": f["distrito"], "Altitud (m)": f["altitud_m"],
          "Mínima (°C)": f["t_min"], "Cuándo": f["cuando"]} for f in filas],
        hide_index=True, width="stretch")
    texto = boletin.boletin_texto(filas, prov, p)
    png = boletin.boletin_imagen(filas, prov, p)
    st.image(png, caption="Boletín para imprimir o compartir")
    b1, b2 = st.columns(2)
    b1.download_button("⬇️ Descargar boletín (imagen)", png, file_name=f"boletin_frio_{prov}.png", mime="image/png")
    b2.link_button("📲 Compartir por WhatsApp", boletin.enlace_whatsapp(texto))
    with st.expander("Texto del boletín (para radio o perifoneo)"):
        st.text(texto)
