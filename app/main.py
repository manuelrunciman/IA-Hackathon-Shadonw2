"""
shadonw · Interfaz mobile-first (Streamlit): ¿Dónde hará más frío esta noche y a qué hora?

    streamlit run app/main.py

Pensada para celular sencillo (360 px de ancho), contraste alto al sol, números grandes,
semáforo con color + texto (accesible e imprimible) e interruptor Castellano / Runasimi.
Con data/static.npz y models/model_final.pt (o SHADONW_PESOS) usa GFS actual + nuestro modelo.
Si faltan, entra en modo de ejemplo con app/ejemplo.json.
"""
import html
import json

import streamlit as st
from streamlit_folium import st_folium

from config import DEMO_FECHA_FIN, DEMO_FECHA_INICIO, EJEMPLO_JSON
from consulta import celda, hora_corta, nivel, utc_a_lima
import avisos
import boletin
import mapa
import servicio
import textos

st.set_page_config(
    page_title="shadonw · ¿Dónde hará más frío?",
    page_icon="❄️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CSS_ANDINO = """
<style>
:root {
  --nieve: #F7F5F0;
  --tarjeta: #FFFFFF;
  --tierra-suave: #EDE8DF;
  --tierra: #8C4A2F;
  --cielo: #1B4D7A;
  --cielo-suave: #E7F0F7;
  --piedra: #1C1917;
  --piedra-media: #4B463F;
  --borde: #D6CFC2;
}

/* Diseño mobile-first limpio y sin desbordamiento en 360 px */
html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--nieve);
  color: var(--piedra);
  overflow-x: hidden;
}
[data-testid="stHeader"] {
  background: transparent;
  height: 2rem;
}
[data-testid="stDeployButton"] {
  display: none !important;
}
[data-testid="stMainBlockContainer"] {
  max-width: 480px;
  padding-top: 1.4rem !important;
  padding-bottom: 2.5rem !important;
  padding-left: 0.85rem !important;
  padding-right: 0.85rem !important;
}

/* Franja sobria con identidad andina (tierra, cielo, nieve) */
.franja-andina {
  height: 6px;
  border-radius: 999px;
  background: linear-gradient(90deg, #8C4A2F 0%, #8C4A2F 34%, #1B4D7A 34%, #1B4D7A 72%, #CBDCEB 72%, #CBDCEB 100%);
  margin-bottom: 0.65rem;
}
.encabezado-titulo {
  font-size: 1.75rem;
  font-weight: 800;
  line-height: 1.15;
  color: var(--piedra);
  margin: 0 0 0.2rem 0;
  letter-spacing: -0.02em;
}
.encabezado-sub {
  font-size: 0.92rem;
  color: var(--piedra-media);
  margin: 0 0 0.7rem 0;
  line-height: 1.3;
}
.nota-idioma {
  background: #FFF7E6;
  border: 1px solid #D97706;
  border-radius: 10px;
  padding: 6px 10px;
  font-size: 0.82rem;
  color: #78350F;
  margin-bottom: 0.6rem;
}

/* Interruptor de idioma grande y fácil de tocar */
div[role="radiogroup"] {
  display: flex !important;
  flex-direction: row !important;
  gap: 8px !important;
  width: 100%;
  margin-bottom: 0.25rem;
}
div[role="radiogroup"] > label {
  flex: 1 1 0;
  justify-content: center;
  background: var(--tarjeta);
  border: 1.5px solid var(--borde);
  border-radius: 12px;
  padding: 8px 10px !important;
  min-height: 44px;
  margin: 0 !important;
  cursor: pointer;
}
div[role="radiogroup"] > label:has(input:checked) {
  background: var(--cielo);
  border-color: var(--cielo);
  color: #FFFFFF !important;
}
div[role="radiogroup"] > label:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 700 !important;
}

/* Pestañas grandes y legibles en 360 px */
button[data-baseweb="tab"] {
  flex: 1 1 0;
  min-height: 46px;
  font-size: 0.96rem !important;
  font-weight: 700 !important;
  padding: 8px 6px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--cielo) !important;
}

/* Títulos de sección */
.seccion-label {
  font-size: 0.85rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--tierra);
  margin: 0.9rem 0 0.45rem 0;
}
.seccion-titulo {
  font-size: 1.2rem;
  font-weight: 800;
  color: var(--piedra);
  margin: 0.85rem 0 0.45rem 0;
  line-height: 1.25;
}

/* Insignia del semáforo: SIEMPRE color + texto (nunca solo color) */
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.82rem;
  font-weight: 800;
  letter-spacing: 0.03em;
  line-height: 1.25;
}
.badge-helada { background: #991B1B; color: #FFFFFF; border: 1.5px solid #7F1D1D; }
.badge-riesgo { background: #9A3412; color: #FFFFFF; border: 1.5px solid #7C2D12; }
.badge-sin_helada { background: #166534; color: #FFFFFF; border: 1.5px solid #14532D; }
.badge-neutro { background: #57534E; color: #FFFFFF; border: 1.5px solid #44403C; }

/* Tarjeta principal: responde en 10 segundos */
.hero-card {
  border-radius: 16px;
  padding: 16px 16px 14px 16px;
  margin: 0.35rem 0 0.85rem 0;
  border: 2px solid var(--borde);
  border-left-width: 7px;
  background: var(--tarjeta);
  box-shadow: 0 2px 8px rgba(28, 25, 23, 0.06);
}
.hero-helada { background: #FDF2F2; border-color: #DC2626; }
.hero-riesgo { background: #FFF7ED; border-color: #EA580C; }
.hero-sin_helada { background: #F0FAF2; border-color: #16A34A; }
.hero-neutro { background: #F5F3EE; border-color: #78716C; }

.hero-pregunta {
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--piedra-media);
  margin-bottom: 0.45rem;
}
.hero-titulo {
  font-size: 1.32rem;
  font-weight: 800;
  color: var(--piedra);
  line-height: 1.2;
  margin: 0.45rem 0 0.25rem 0;
}
.hero-temp {
  font-size: 2.95rem;
  font-weight: 900;
  line-height: 1.05;
  color: var(--piedra);
  font-variant-numeric: tabular-nums;
  margin: 0.15rem 0 0.3rem 0;
}
.hero-cuando {
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--cielo);
  margin-bottom: 0.35rem;
}
.hero-detalle {
  font-size: 0.94rem;
  color: var(--piedra);
  line-height: 1.35;
}
.hero-consejo {
  margin-top: 0.5rem;
  padding-top: 0.45rem;
  border-top: 1px solid rgba(28, 25, 23, 0.12);
  font-size: 0.92rem;
  font-weight: 600;
  color: var(--piedra);
}

/* Tarjeta individual de lugar (una columna, alto contraste) */
.tarjeta {
  border-radius: 14px;
  padding: 13px 15px;
  margin-bottom: 10px;
  background: var(--tarjeta);
  border: 1.5px solid var(--borde);
  border-left-width: 6px;
}
.tarjeta-helada { border-left-color: #DC2626; }
.tarjeta-riesgo { border-left-color: #EA580C; }
.tarjeta-sin_helada { border-left-color: #16A34A; }
.tarjeta-neutro { border-left-color: #78716C; }

.tarjeta-cabecera {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.tarjeta-lugar {
  font-size: 1.02rem;
  font-weight: 800;
  color: var(--piedra);
}
.tarjeta-cuerpo {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.tarjeta-temp {
  font-size: 2.25rem;
  font-weight: 900;
  line-height: 1.05;
  color: var(--piedra);
  font-variant-numeric: tabular-nums;
}
.tarjeta-meta {
  font-size: 0.93rem;
  font-weight: 600;
  color: var(--piedra-media);
  margin-top: 4px;
}
.frase-resumen {
  background: var(--cielo-suave);
  border-left: 5px solid var(--cielo);
  border-radius: 10px;
  padding: 11px 13px;
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--piedra);
  margin: 6px 0 12px 0;
  line-height: 1.35;
}

/* Contadores compactos de Municipalidad (3 en fila que caben en 360 px) */
.muni-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin: 0.5rem 0 0.8rem 0;
}
.muni-box {
  background: var(--tarjeta);
  border: 1.5px solid var(--borde);
  border-top-width: 5px;
  border-radius: 12px;
  padding: 10px 6px;
  text-align: center;
}
.muni-box-helada { border-top-color: #DC2626; }
.muni-box-riesgo { border-top-color: #EA580C; }
.muni-box-sin_helada { border-top-color: #16A34A; }
.muni-num {
  font-size: 1.85rem;
  font-weight: 900;
  line-height: 1.1;
  color: var(--piedra);
}
.muni-lbl {
  font-size: 0.72rem;
  font-weight: 800;
  color: var(--piedra-media);
  margin-top: 3px;
  line-height: 1.15;
}

/* Aviso grande e inconfundible de modo Demo histórico */
.demo-banner {
  background: #1B365D;
  color: #FFFFFF;
  border: 2.5px solid #F59E0B;
  border-radius: 14px;
  padding: 13px 15px;
  margin: 0.45rem 0 0.85rem 0;
  box-shadow: 0 3px 10px rgba(27, 54, 93, 0.22);
}
.demo-banner-titulo {
  font-size: 0.96rem;
  font-weight: 900;
  letter-spacing: 0.02em;
  color: #FDE68A;
  margin-bottom: 4px;
}
.demo-banner-cuerpo {
  font-size: 0.9rem;
  line-height: 1.35;
  color: #FFFFFF;
  font-weight: 600;
}

/* Botones grandes táctiles */
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  min-height: 48px !important;
  font-size: 1rem !important;
  font-weight: 700 !important;
  border-radius: 12px !important;
}
</style>
"""


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo_y_static():
    static = servicio.cargar_static()
    return servicio.cargar_modelo(static), static


@st.cache_data(ttl=servicio.CACHE_HORAS * 3600, show_spinner="Bajando el pronóstico y calculando el mapa de 3 km…")
def pronostico():
    modelo, _ = modelo_y_static()
    return servicio.pronostico_actual(modelo)


@st.cache_data(show_spinner="Cargando noche fría histórica y calculando el mapa de 3 km…")
def pronostico_demo(start_date=DEMO_FECHA_INICIO, end_date=DEMO_FECHA_FIN):
    modelo, _ = modelo_y_static()
    return servicio.pronostico_historico(modelo, start_date=start_date, end_date=end_date)


def _clase_nivel(cod_nivel):
    return cod_nivel if cod_nivel in ("helada", "riesgo", "sin_helada") else "neutro"


def _badge_html(cod_nivel, idioma):
    et = textos.etiqueta_nivel(cod_nivel, idioma)
    cls = _clase_nivel(cod_nivel)
    return f"<span class='badge badge-{cls}'>{et['color']} {html.escape(et['mayus'])}</span>"


def _badge_estado_html(estado, idioma):
    clave = "fuera_cobertura" if estado == "outside" else "sin_dato"
    lbl = textos.texto(clave, idioma).upper()
    return f"<span class='badge badge-neutro'>⚪ {html.escape(lbl)}</span>"


def _mayus_inicial(s):
    return (s[0].upper() + s[1:]) if s else ""


def mostrar_hero_noche(res, idioma):
    """Tarjeta principal: responde primero dónde hará más frío esta noche y a qué hora."""
    cls = _clase_nivel(res["nivel"])
    pregunta = html.escape(textos.texto("pregunta_noche", idioma))
    titulo = html.escape(res["titulo"])
    if res["temp_c"] is not None:
        badge = _badge_html(res["nivel"], idioma)
        temp_html = f"<div class='hero-temp'>{res['temp_c']:.1f} °C</div>"
        cuando_html = f"<div class='hero-cuando'>🕒 {html.escape(_mayus_inicial(res['cuando']))}</div>"
    else:
        badge = _badge_estado_html("outside", idioma)
        temp_html = "<div class='hero-temp'>—</div>"
        cuando_html = ""
    detalle_html = f"<div class='hero-detalle'>{html.escape(res['detalle'])}</div>" if res["detalle"] else ""
    consejo_html = f"<div class='hero-consejo'>{html.escape(res['consejo'])}</div>" if res["consejo"] else ""
    st.markdown(
        f"<div class='hero-card hero-{cls}'>"
        f"<div class='hero-pregunta'>🌙 {pregunta}</div>"
        f"{badge}"
        f"<div class='hero-titulo'>{titulo}</div>"
        f"{temp_html}{cuando_html}{detalle_html}{consejo_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def mostrar_tarjeta_minimo(etiqueta, nombre, minimo, times, idioma):
    """Tarjeta de mínima en las próximas 24 h para un lugar."""
    nom_esc = html.escape(nombre)
    if minimo is None:
        badge = _badge_estado_html("outside", idioma)
        st.markdown(
            f"<div class='tarjeta tarjeta-neutro'>"
            f"<div class='tarjeta-cabecera'><span class='tarjeta-lugar'>{etiqueta} · {nom_esc}</span>{badge}</div>"
            f"<div class='tarjeta-temp'>—</div>"
            f"<div class='tarjeta-meta'>{html.escape(textos.texto('fuera_zona_largo', idioma, nombre=nombre))}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        return
    i_h, t_c = minimo
    nv = nivel(t_c)
    cls = _clase_nivel(nv)
    cuando = f"{textos.texto_dia(times[i_h], idioma=idioma).capitalize()} {textos.texto_hora(times[i_h], idioma=idioma)}"
    st.markdown(
        f"<div class='tarjeta tarjeta-{cls}'>"
        f"<div class='tarjeta-cabecera'><span class='tarjeta-lugar'>{etiqueta} · {nom_esc}</span>{_badge_html(nv, idioma)}</div>"
        f"<div class='tarjeta-cuerpo'><span class='tarjeta-temp'>{t_c:.1f} °C</span></div>"
        f"<div class='tarjeta-meta'>🕒 {html.escape(cuando)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def mostrar_tarjeta_punto(p, idioma):
    """Tarjeta de un punto del contrato JSON a una hora específica."""
    nombre = p.get("name") or f"{textos.texto('lugar_' + p['label'].lower(), idioma)}"
    nom_esc = html.escape(nombre)
    if p["status"] == "ok":
        nv = p.get("level") or nivel(p["temperature_c"])
        cls = _clase_nivel(nv)
        badge = _badge_html(nv, idioma)
        temp_html = f"<div class='tarjeta-temp'>{p['temperature_c']:.1f} °C</div>"
        meta_html = ""
    else:
        cls = "neutro"
        badge = _badge_estado_html(p["status"], idioma)
        temp_html = "<div class='tarjeta-temp'>—</div>"
        clave_est = "fuera_cobertura" if p["status"] == "outside" else "sin_dato"
        meta_html = f"<div class='tarjeta-meta'>{html.escape(textos.texto(clave_est, idioma))}</div>"
    st.markdown(
        f"<div class='tarjeta tarjeta-{cls}'>"
        f"<div class='tarjeta-cabecera'><span class='tarjeta-lugar'>{html.escape(p['label'])} · {nom_esc}</span>{badge}</div>"
        f"{temp_html}{meta_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _limpiar_punto_mapa(clave):
    st.session_state.pop(clave, None)


def elegir_dos_lugares(lugares, idioma):
    """Selección por nombre (app/lugares.json), toque en el mapa o coordenadas en segundo plano."""
    pos = {x["nombre"]: k for k, x in enumerate(lugares)}
    etiquetas = [textos.formatear_lugar(x) for x in lugares]

    ia = st.selectbox(
        textos.texto("lugar_a", idioma),
        range(len(lugares)),
        index=pos.get("Huaraz", 0),
        format_func=etiquetas.__getitem__,
        key="sel_lugar_a",
        on_change=_limpiar_punto_mapa,
        args=("mapa_a",),
    )
    ib = st.selectbox(
        textos.texto("lugar_b", idioma),
        range(len(lugares)),
        index=pos.get("Recuay", min(1, len(lugares) - 1)),
        format_func=etiquetas.__getitem__,
        key="sel_lugar_b",
        on_change=_limpiar_punto_mapa,
        args=("mapa_b",),
    )

    a_lat, a_lon, a_nom = lugares[ia]["lat"], lugares[ia]["lon"], lugares[ia]["nombre"]
    b_lat, b_lon, b_nom = lugares[ib]["lat"], lugares[ib]["lon"], lugares[ib]["nombre"]

    # Si el usuario tocó el mapa para elegir A o B, se usa ese punto y se indica claramente
    mapa_a = st.session_state.get("mapa_a")
    mapa_b = st.session_state.get("mapa_b")
    if mapa_a is not None:
        a_lat, a_lon = mapa_a
        a_nom = textos.texto("mapa_punto_tocado", idioma, lat=a_lat, lon=a_lon)
        st.caption(textos.texto("mapa_activo_aviso", idioma, etiqueta=textos.texto("lugar_a", idioma), lat=a_lat, lon=a_lon))
    if mapa_b is not None:
        b_lat, b_lon = mapa_b
        b_nom = textos.texto("mapa_punto_tocado", idioma, lat=b_lat, lon=b_lon)
        st.caption(textos.texto("mapa_activo_aviso", idioma, etiqueta=textos.texto("lugar_b", idioma), lat=b_lat, lon=b_lon))
    if mapa_a is not None or mapa_b is not None:
        if st.button(textos.texto("mapa_limpiar", idioma), key="btn_limpiar_mapa", width="stretch"):
            st.session_state.pop("mapa_a", None)
            st.session_state.pop("mapa_b", None)
            st.rerun()

    with st.expander(textos.texto("usar_coordenadas", idioma), expanded=False):
        if st.checkbox(f"{textos.texto('lugar_a', idioma)} (lat/lon)", key="coord_a_on"):
            c1, c2 = st.columns(2)
            a_lat = c1.number_input(f"{textos.texto('lugar_a', idioma)} · {textos.texto('latitud', idioma)}",
                                    value=float(a_lat), format="%.3f", key="coord_a_lat")
            a_lon = c2.number_input(f"{textos.texto('lugar_a', idioma)} · {textos.texto('longitud', idioma)}",
                                    value=float(a_lon), format="%.3f", key="coord_a_lon")
            a_nom = textos.texto("punto_coords", idioma, lat=a_lat, lon=a_lon)
        if st.checkbox(f"{textos.texto('lugar_b', idioma)} (lat/lon)", key="coord_b_on"):
            c1, c2 = st.columns(2)
            b_lat = c1.number_input(f"{textos.texto('lugar_b', idioma)} · {textos.texto('latitud', idioma)}",
                                    value=float(b_lat), format="%.3f", key="coord_b_lat")
            b_lon = c2.number_input(f"{textos.texto('lugar_b', idioma)} · {textos.texto('longitud', idioma)}",
                                    value=float(b_lon), format="%.3f", key="coord_b_lon")
            b_nom = textos.texto("punto_coords", idioma, lat=b_lat, lon=b_lon)

    return (a_lat, a_lon, a_nom), (b_lat, b_lon, b_nom)


def mostrar_mapa_interactivo(p, i_hora, static, lugares, punto_a, punto_b, mas_frio, idioma):
    """Mapa Folium interactivo: 3 km vs GFS 27 km con misma escala °C y selección al tocar."""
    st.markdown(
        f"<div class='seccion-titulo'>🗺️ {html.escape(textos.texto('mapa_titulo', idioma))}</div>",
        unsafe_allow_html=True,
    )
    st.caption(textos.texto("mapa_ayuda", idioma))

    tiene_gfs = (
        getattr(p, "X", None) is not None
        and "gfs_lats" in static
        and "gfs_lons" in static
    )
    if tiene_gfs:
        capa = st.radio(
            "Capa",
            options=["modelo", "gfs"],
            format_func=lambda k: textos.texto("mapa_capa_modelo" if k == "modelo" else "mapa_capa_gfs", idioma),
            horizontal=True,
            label_visibility="collapsed",
            key="capa_mapa_ui",
        )
    else:
        capa = "modelo"

    destino_clic = st.radio(
        "Al tocar el mapa",
        options=["A", "B"],
        format_func=lambda k: textos.texto("mapa_tocar_a" if k == "A" else "mapa_tocar_b", idioma),
        horizontal=True,
        label_visibility="collapsed",
        key="destino_clic_mapa",
    )

    t_wrf_k = p.Y[i_hora, ..., 1]
    t_gfs_sub = lats_gfs = lons_gfs = None
    if tiene_gfs:
        t_gfs_sub, lats_gfs, lons_gfs = mapa.recortar_gfs_a_zona(
            p.X[i_hora, ..., 1],
            static["gfs_lats"],
            static["gfs_lons"],
            static["wrf_lats"],
            static["wrf_lons"],
        )

    vmin, vmax = mapa.escala_compartida(t_wrf_k, t_gfs_sub)

    if capa == "gfs" and t_gfs_sub is not None:
        temp_k, lats, lons, fila0_sur = t_gfs_sub, lats_gfs, lons_gfs, False
        titulo_capa = textos.texto("mapa_capa_gfs", idioma)
    else:
        temp_k, lats, lons, fila0_sur = t_wrf_k, static["wrf_lats"], static["wrf_lons"], True
        titulo_capa = textos.texto("mapa_capa_modelo", idioma)

    st.markdown(mapa.leyenda_html(vmin, vmax, titulo_capa), unsafe_allow_html=True)

    m = mapa.construir_mapa(
        temp_k,
        lats,
        lons,
        vmin,
        vmax,
        fila0_es_sur=fila0_sur,
        titulo_capa=titulo_capa,
        lugares=lugares,
        punto_a=punto_a,
        punto_b=punto_b,
        mas_frio=mas_frio,
        etiqueta_mas_frio=textos.texto("mapa_mas_frio", idioma),
    )

    out = st_folium(
        m,
        use_container_width=True,
        height=370,
        returned_objects=["last_clicked"],
        key="mapa_temperatura",
    )
    if out and out.get("last_clicked"):
        clic = (
            round(float(out["last_clicked"]["lat"]), 4),
            round(float(out["last_clicked"]["lng"]), 4),
        )
        if clic != st.session_state.get("ultimo_clic_mapa"):
            st.session_state["ultimo_clic_mapa"] = clic
            st.session_state[f"mapa_{destino_clic.lower()}"] = clic
            st.rerun()


def mostrar_bloque_aviso(datos_aviso, usuario, idioma, clave_estado):
    """Botón '📢 Generar aviso' con texto listo para copiar y compartir por WhatsApp (T24)."""
    if st.button(textos.texto("aviso_boton", idioma), key=f"btn_{clave_estado}", width="stretch"):
        st.session_state[clave_estado] = avisos.aviso(datos_aviso, usuario, idioma)

    texto_aviso = st.session_state.get(clave_estado)
    if texto_aviso:
        st.caption(textos.texto("aviso_copiar_ayuda", idioma))
        st.code(texto_aviso, language=None, wrap_lines=True)
        st.link_button(
            textos.texto("aviso_whatsapp", idioma),
            boletin.enlace_whatsapp(texto_aviso),
            width="stretch",
        )


def mostrar_modo_ejemplo(error_archivo, idioma):
    """Pantalla completa en modo de ejemplo (app/ejemplo.json) cuando faltan pesos o static.npz."""
    st.warning(textos.texto("modo_ejemplo_aviso", idioma, error=error_archivo), icon="⚠️")
    resp = textos.completar_niveles(json.loads(EJEMPLO_JSON.read_text(encoding="utf-8")))
    t_utc = resp["valid_time_utc"]
    cuando = f"{utc_a_lima(t_utc):%d/%m · %H:%M} (Lima) · {textos.texto_hora(t_utc, idioma)}"

    pts_ok = [p for p in resp["points"] if p.get("status") == "ok"]
    if pts_ok:
        frio = min(pts_ok, key=lambda x: x["temperature_c"])
        otro = max(pts_ok, key=lambda x: x["temperature_c"])
        diff = abs(round(frio["temperature_c"] - otro["temperature_c"], 1))
        nv = frio["level"]
        hero = {
            "estado": "ok",
            "titulo": textos.texto("mas_frio_noche", idioma, lugar=frio.get("name") or frio["label"]),
            "lugar_mas_frio": frio.get("name") or frio["label"],
            "temp_c": frio["temperature_c"],
            "nivel": nv,
            "cuando": cuando,
            "detalle": textos.texto(
                "diferencia_noche",
                idioma,
                diff=diff,
                otro=otro.get("name") or otro["label"],
            ),
            "consejo": textos.texto(f"consejo_{nv}", idioma),
        }
        mostrar_hero_noche(hero, idioma)

    for x in resp["points"]:
        mostrar_tarjeta_punto(x, idioma)
    st.markdown(
        f"<div class='frase-resumen'>{html.escape(textos.resumen_comparacion(resp, idioma))}</div>",
        unsafe_allow_html=True,
    )
    mostrar_bloque_aviso(resp, "ganadero", idioma, "aviso_ejemplo")
    st.caption(textos.texto("modo_ejemplo_nota", idioma))


def main():
    st.markdown(CSS_ANDINO, unsafe_allow_html=True)

    # Interruptor de idioma arriba para que un quechuahablante lo encuentre al instante
    st.markdown("<div class='franja-andina'></div>", unsafe_allow_html=True)
    idioma = st.radio(
        "Idioma",
        options=list(textos.IDIOMAS.keys()),
        format_func=textos.IDIOMAS.__getitem__,
        horizontal=True,
        label_visibility="collapsed",
        key="idioma_ui",
    )

    st.markdown(
        f"<h1 class='encabezado-titulo'>❄️ {html.escape(textos.texto('titulo', idioma))}</h1>"
        f"<div class='encabezado-sub'>{html.escape(textos.texto('subtitulo', idioma))}</div>",
        unsafe_allow_html=True,
    )
    if textos.ESTADO_TRADUCCION.get(idioma) == "PENDIENTE DE REVISIÓN":
        st.markdown(
            f"<div class='nota-idioma'>⚠️ {html.escape(textos.texto('aviso_revision_idioma', idioma))}</div>",
            unsafe_allow_html=True,
        )

    with st.sidebar:
        st.subheader(textos.texto("demo_sidebar_titulo", idioma))
        modo_demo = st.toggle(
            textos.texto("demo_toggle", idioma),
            value=False,
            key="modo_demo_noche_fria",
        )
        st.caption(
            textos.texto(
                "demo_sidebar_ayuda",
                idioma,
                inicio=DEMO_FECHA_INICIO,
                fin=DEMO_FECHA_FIN,
            )
        )

    if modo_demo:
        st.markdown(
            "<div class='demo-banner'>"
            f"<div class='demo-banner-titulo'>🧊 {html.escape(textos.texto('demo_banner_titulo', idioma, inicio=DEMO_FECHA_INICIO, fin=DEMO_FECHA_FIN))}</div>"
            f"<div class='demo-banner-cuerpo'>{html.escape(textos.texto('demo_banner_cuerpo', idioma))}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    try:
        _, static = modelo_y_static()
    except servicio.FaltaArchivo as e:
        mostrar_modo_ejemplo(e, idioma)
        return

    try:
        p = pronostico_demo() if modo_demo else pronostico()
    except Exception as e:  # sin internet, Open-Meteo caído, límite de llamadas…
        st.error(textos.texto("error_open_meteo", idioma, error=e), icon="🛰️")
        if st.button(textos.texto("reintentar", idioma), width="stretch"):
            if modo_demo:
                pronostico_demo.clear()
            else:
                pronostico.clear()
            st.rerun()
        return

    lugares = servicio.cargar_lugares()
    tab_ganadero, tab_muni = st.tabs([
        textos.texto("tab_ganadero", idioma),
        textos.texto("tab_muni", idioma),
    ])

    # -----------------------------------------------------------------------
    # Pestaña 1: Ganadero / Agricultor (respuesta inmediata en 10 segundos)
    # -----------------------------------------------------------------------
    with tab_ganadero:
        (a_lat, a_lon, a_nom), (b_lat, b_lon, b_nom) = elegir_dos_lugares(lugares, idioma)

        a_min = servicio.minimo_proximas(p, a_lat, a_lon, static)
        b_min = servicio.minimo_proximas(p, b_lat, b_lon, static)
        ca = celda(a_lat, a_lon, static["wrf_lats"], static["wrf_lons"])
        cb = celda(b_lat, b_lon, static["wrf_lats"], static["wrf_lons"])
        misma_celda = ca is not None and ca == cb

        # 1) Respuesta principal: ¿Dónde hará más frío esta noche y a qué hora?
        res_noche = textos.resumen_noche(
            a_nom, a_min, b_nom, b_min, p.times, idioma=idioma, misma_celda=misma_celda
        )
        mostrar_hero_noche(res_noche, idioma)

        st.markdown(
            f"<div class='seccion-label'>{html.escape(textos.texto('titulo_proximas_24h', idioma))}</div>",
            unsafe_allow_html=True,
        )
        mostrar_tarjeta_minimo("A", a_nom, a_min, p.times, idioma)
        mostrar_tarjeta_minimo("B", b_nom, b_min, p.times, idioma)

        # 2) Comparar A y B a cualquier hora futura (hora de Lima)
        st.markdown(
            f"<div class='seccion-titulo'>🕐 {html.escape(textos.texto('titulo_por_hora', idioma))}</div>",
            unsafe_allow_html=True,
        )
        idx = servicio.horas_futuras(p)
        candidatos = [m for m in (a_min, b_min) if m is not None and m[0] in idx]
        hora_defecto = min(candidatos, key=lambda m: m[1])[0] if candidatos else idx[0]
        i_hora = st.select_slider(
            textos.texto("etiqueta_slider_hora", idioma),
            options=idx,
            value=hora_defecto,
            format_func=lambda i: hora_corta(p.times[i]),
        )
        cuando_sel = (
            f"{textos.texto_dia(p.times[i_hora], idioma=idioma).capitalize()} "
            f"{textos.texto_hora(p.times[i_hora], idioma=idioma)}"
        )
        st.caption(f"🕒 {cuando_sel}")

        if servicio.hora_dudosa(p.times[i_hora]):
            st.warning(textos.texto("aviso_hora_dudosa", idioma), icon="⚠️")

        resp = servicio.consultar(
            p, i_hora, [("A", a_lat, a_lon, a_nom), ("B", b_lat, b_lon, b_nom)], static
        )
        for x in resp["points"]:
            mostrar_tarjeta_punto(x, idioma)
        st.markdown(
            f"<div class='frase-resumen'>{html.escape(textos.resumen_comparacion(resp, idioma))}</div>",
            unsafe_allow_html=True,
        )
        mostrar_bloque_aviso(resp, "ganadero", idioma, "aviso_ganadero")

        # 3) Mapa interactivo (T07 / RF-03 / RF-04) y detalles
        mas_frio = servicio.punto_mas_frio(p, i_hora, static)
        mostrar_mapa_interactivo(
            p,
            i_hora,
            static,
            lugares,
            (a_lat, a_lon, a_nom),
            (b_lat, b_lon, b_nom),
            mas_frio,
            idioma,
        )

        lat_f, lon_f, tmin, alt = mas_frio
        with st.expander(textos.texto("mas_detalles", idioma)):
            st.markdown("- " + textos.texto("detalle_mas_frio_mapa", idioma, t=tmin, alt=alt, lat=lat_f, lon=lon_f))
            st.markdown("- " + textos.texto("detalle_semaforo", idioma))
            st.markdown("- " + textos.texto("detalle_resolucion", idioma, km=resp["resolution_km"]))
            if getattr(p, "historico", False):
                st.markdown(
                    "- "
                    + textos.texto(
                        "demo_detalle_fuente",
                        idioma,
                        inicio=DEMO_FECHA_INICIO,
                        fin=DEMO_FECHA_FIN,
                        version=p.model_version,
                    )
                )
            else:
                fecha_gfs = f"{utc_a_lima(p.retrieved_at_utc):%d/%m a las %H:%M}"
                st.markdown("- " + textos.texto("detalle_fuente", idioma, fecha=fecha_gfs, version=p.model_version))

    # -----------------------------------------------------------------------
    # Pestaña 2: Municipalidad (ranking + boletín descargable y WhatsApp)
    # -----------------------------------------------------------------------
    with tab_muni:
        st.markdown(textos.texto("muni_intro", idioma))
        provincias = sorted(
            {x["provincia"] for x in lugares},
            key=lambda v: -sum(x["provincia"] == v for x in lugares),
        )
        prov = st.selectbox(textos.texto("muni_provincia", idioma), provincias)
        filas = boletin.ranking(p, lugares, static, provincia=prov)
        n = boletin.resumen_niveles(filas)

        st.markdown(
            "<div class='muni-grid'>"
            f"<div class='muni-box muni-box-helada'><div class='muni-num'>{n['helada']}</div>"
            f"<div class='muni-lbl'>{html.escape(textos.texto('muni_helada', idioma))}</div></div>"
            f"<div class='muni-box muni-box-riesgo'><div class='muni-num'>{n['riesgo']}</div>"
            f"<div class='muni-lbl'>{html.escape(textos.texto('muni_riesgo', idioma))}</div></div>"
            f"<div class='muni-box muni-box-sin_helada'><div class='muni-num'>{n['sin_helada']}</div>"
            f"<div class='muni-lbl'>{html.escape(textos.texto('muni_sin_helada', idioma))}</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.dataframe(
            [
                {
                    textos.texto("muni_col_nivel", idioma): (
                        f"{textos.etiqueta_nivel(f['nivel'], idioma)['color']} "
                        f"{textos.etiqueta_nivel(f['nivel'], idioma)['mayus']}"
                    ),
                    textos.texto("muni_col_lugar", idioma): f["lugar"],
                    textos.texto("muni_col_minima", idioma): f["t_min"],
                    textos.texto("muni_col_cuando", idioma): f["cuando"],
                    textos.texto("muni_col_distrito", idioma): f["distrito"],
                    textos.texto("muni_col_altitud", idioma): f["altitud_m"],
                }
                for f in filas
            ],
            hide_index=True,
            width="stretch",
        )

        texto_bol = boletin.boletin_texto(filas, prov, p)
        png = boletin.boletin_imagen(filas, prov, p)
        st.image(png, caption=textos.texto("muni_caption_img", idioma), width="stretch")

        st.download_button(
            textos.texto("muni_descargar", idioma),
            png,
            file_name=f"boletin_frio_{prov}.png",
            mime="image/png",
            width="stretch",
        )
        st.link_button(
            textos.texto("muni_whatsapp", idioma),
            boletin.enlace_whatsapp(texto_bol),
            width="stretch",
        )
        mostrar_bloque_aviso({"provincia": prov, "filas": filas}, "municipalidad", idioma, "aviso_muni")
        with st.expander(textos.texto("muni_texto_radio", idioma)):
            st.text(texto_bol)


if __name__ == "__main__":
    main()
