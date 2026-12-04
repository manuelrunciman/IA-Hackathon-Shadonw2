"""Qasa Alerta: alerta de heladas a 3 km. Ejecutar:  streamlit run app/streamlit_app.py"""
from datetime import timedelta
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import prediccion
from nucleo import aviso, boletin, datos, mapa, riesgo, textos
from nucleo.lugares import celda, celda_gfs, ubicar

st.set_page_config(page_title="Qasa Alerta", page_icon="❄️", layout="centered")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Alegreya:wght@700;800&family=Alegreya+Sans:wght@400;600;700&display=swap');
html, body, .stApp, .stMarkdown, label, button p {font-family:'Alegreya Sans',sans-serif}
.block-container {padding:2.8rem 1rem 3rem; max-width:720px}
.cab {background:#1E2A47; color:#FBF7EF; border-radius:14px 14px 0 0; padding:18px 18px 12px}
.cab h1 {font-family:'Alegreya',serif; color:#FBF7EF; margin:0; padding:0; font-size:2rem}
.cab p {margin:2px 0 0; opacity:.85}
.faja {height:16px; margin-bottom:14px; border-radius:0 0 8px 8px; background:#B5362B url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='16'%3E%3Cpath fill='%23E0A100' d='M0 16V12H5V8H10V4H22V8H27V12H32V16Z'/%3E%3Cpath fill='%231E2A47' d='M13 16V10H19V16Z'/%3E%3C/svg%3E") repeat-x}
.datos {display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-bottom:12px}
.datos div {background:#F0E7D6; border-radius:12px; padding:10px 6px; text-align:center}
.datos small {display:block; line-height:1.2} .datos b {font-size:1.25rem; white-space:nowrap}
.sem {border-radius:16px; padding:18px; margin:8px 0 12px; color:#fff}
.sem.verde {background:#25683F} .sem.ambar {background:#F2B91F; color:#241A00} .sem.rojo {background:#A62E24}
.sem .est {font-family:'Alegreya',serif; font-size:1.5rem; font-weight:800}
.sem .grados {font-size:3.6rem; font-weight:700; line-height:1.05}
.sem .dec {font-size:1.15rem; font-weight:600; margin-top:6px}
.stButton button, .stDownloadButton button, .stLinkButton a {width:100%; min-height:48px}
.stRadio [role="radiogroup"] label {min-height:40px; align-items:center}
</style>""", unsafe_allow_html=True)

idioma = st.radio("Idioma / Rimay", ["es", "qu"], horizontal=True,
                  format_func={"es": "Castellano", "qu": "Runasimi"}.get, label_visibility="collapsed")
t = textos.T[idioma]
st.markdown(f'<div class="cab"><h1>{t["titulo"]}</h1><p>{t["lema"]}</p></div><div class="faja"></div>',
            unsafe_allow_html=True)
if idioma == "qu":
    st.caption("Runasimi: borrador pendiente de revisión por un hablante de Áncash.")

demo = st.toggle(t["demo"], value=False)

faltan = prediccion.estado()
if faltan or not datos.STATIC.exists():
    if not datos.STATIC.exists():
        faltan.append("data/static.npz")
    st.error("La app no muestra predicciones sin el modelo. Faltan: " + ", ".join(faltan))
    st.markdown("1. Copia `static.npz` y `train.npz` de Kaggle en `data/`.\n"
                "2. Copia tus pesos a `models/modelo.pt`.\n"
                "3. Ejecuta `python app/preparar_modelo.py` y recarga.")
    st.stop()


@st.cache_data(ttl=900, show_spinner="Calculando el mapa a 3 km…")
def pronostico(es_demo, firma_modelo):
    est = datos.cargar_estaticos()
    X, times, info = datos.gfs_demo() if es_demo else datos.gfs_actual()
    Xw, tw = datos.ventanas(X, times)
    return prediccion.predecir(Xw, tw, est), Xw[:, -1], [datos.a_hora_peru(x) for x in tw], info


try:
    est = datos.cargar_estaticos()
    sal, gfs, horas, info = pronostico(demo, prediccion.firma())
except Exception as e:
    st.error(str(e))
    st.stop()

if demo:
    st.warning(f"{t['demo_aviso']} {t['fuente']}: {info['fuente']}.")
elif info["respaldo"]:
    st.warning(t["respaldo"].format(h=info["edad_h"]))

todas = riesgo.noches_completas(horas)
if not demo:
    ahora = datos.ahora_peru()
    todas = {d: ks for d, ks in todas.items() if horas[ks[-1]] >= ahora - timedelta(hours=1)}
if not todas:
    st.error("El pronóstico disponible no cubre ninguna noche vigente. Revisa la conexión o usa el modo demo.")
    st.stop()

lugares = ubicar(est)
if not lugares:
    st.error("Ningún lugar cae dentro de la grilla: revisa las coordenadas de static.npz.")
    st.stop()
por_nombre = {l["nombre"]: l for l in lugares}
nombres = list(por_nombre)
lista_noches = list(todas)


def elegir_noche(clave, indice=0):
    return st.selectbox(t["noche"], lista_noches, index=indice, key=clave,
                        format_func=lambda d: textos.fecha_noche(d, idioma))


def resumen(nombre, noche):
    return riesgo.resumen(sal, horas, todas[noche], por_nombre[nombre], noche)


def semaforo(r):
    st.markdown(
        f'<div class="sem {r["nivel"]}"><div class="est">{textos.ICONO[r["nivel"]]} {t[r["nivel"]]} · {r["lugar"]}</div>'
        f'<div class="grados">{r["tmin_c"]} °C</div><div>{t["hora"]}: {r["hora_tmin"]}</div>'
        f'<div class="dec">{textos.decision(r, idioma)}</div></div>', unsafe_allow_html=True)


# Solo se dibuja la vista elegida: un mapa creado en una pestaña oculta calcula mal los toques
vista = st.radio("Vista", range(4), format_func=lambda k: t["pestanas"][k], horizontal=True,
                 key="vista", label_visibility="collapsed")

if vista == 0:
    # ?lugar=Carhuaz en la URL abre directo ese lugar (útil para compartir)
    inicial = st.query_params.get("lugar")
    nombre = st.selectbox(t["lugar"], nombres, index=nombres.index(inicial) if inicial in nombres else 0)
    noche = elegir_noche("n1")
    r = resumen(nombre, noche)
    semaforo(r)
    datos_noche = ((t["humedad"], f"{r['humedad_pct']} %"), (t["viento"], f"{r['viento_max_kmh']} km/h"),
                   (t["altitud"], f"{r['altitud_m']} m"))
    st.markdown('<div class="datos">' + "".join(f"<div><small>{k}</small><b>{v}</b></div>" for k, v in datos_noche)
                + "</div>", unsafe_allow_html=True)

    with st.expander(t["detalle"]):
        idx, l = todas[noche], por_nombre[nombre]
        gi, gj = celda_gfs(est, l["lat"], l["lon"])
        df = pd.DataFrame({t["col_hora"]: [horas[k].strftime("%d %Hh") for k in idx],
                           t["modelo"]: sal[idx, l["i"], l["j"], 1] - 273.15,
                           t["gfs"]: gfs[idx, gi, gj, 1] - 273.15})
        st.line_chart(df, x=t["col_hora"], y=[t["modelo"], t["gfs"]], y_label=t["temp"],
                      color=["#B5362B", "#6B7280"])

    st.subheader(t["aviso"])
    usar_ia = st.checkbox(t["usar_ia"], disabled=not aviso.disponible() or idioma != "es",
                          help="Requiere ANTHROPIC_API_KEY. La IA solo redacta; las cifras se validan.")
    clave = (nombre, noche, idioma, demo, r["tmin_c"], r["hora_tmin"])
    # la IA se llama solo al pulsar el botón; por defecto se muestra la plantilla
    if st.button(t["generar"], type="primary"):
        st.session_state["aviso"] = (clave, aviso.redactar(r, idioma, usar_ia))
    guardado = st.session_state.get("aviso")
    texto, origen = guardado[1] if guardado and guardado[0] == clave else aviso.redactar(r, idioma)
    if demo:
        texto = f"[{t['demo_aviso']}] {texto}"
    st.code(texto, language=None, wrap_lines=True)
    st.caption(f"{t['origen']}: {origen}. {t['nota']}")
    st.link_button(t["whatsapp"], "https://wa.me/?text=" + quote(texto))

if vista == 1:
    noche_m = elegir_noche("n2")
    var = st.selectbox(t["variable"], list(mapa.ESCALAS), format_func=lambda v: t[f"{v}_var"])
    escala = st.radio(t["escala"], ["3 km", "27 km"], horizontal=True,
                      format_func=lambda e: t["modelo"] if e == "3 km" else t["gfs"])
    limites = [[float(est["lat"].min()), float(est["lon"].min())],
               [float(est["lat"].max()), float(est["lon"].max())]]
    idx = todas[noche_m]
    fino, grueso = mapa.campo(sal, idx, var), mapa.campo(gfs, idx, var)
    if escala == "3 km":
        valores, la, lo = fino, est["lat"], est["lon"]
    else:
        valores, la, lo = grueso, est["glat"], est["glon"]
    sel = st.session_state.get("punto")
    m = mapa.construir(valores, la, lo, var, limites, lugares, sel)
    st.caption(t["toca"])
    salida = st_folium(m, use_container_width=True, height=460, returned_objects=["last_clicked"],
                       key=f"mapa-{escala}-{var}-{noche_m}-{demo}")
    st.markdown(mapa.leyenda(var, t[f"{var}_var"]), unsafe_allow_html=True)
    clic = (salida or {}).get("last_clicked")
    if clic and [clic["lat"], clic["lng"]] != sel:
        st.session_state["punto"] = [clic["lat"], clic["lng"]]
        st.rerun()
    if sel:
        lat, lon = sel
        if limites[0][0] <= lat <= limites[1][0] and limites[0][1] <= lon <= limites[1][1]:
            i, j = celda(est, lat, lon)
            gi, gj = celda_gfs(est, lat, lon)
            cercano = min(lugares, key=lambda l: (l["lat"] - lat) ** 2 + (l["lon"] - lon) ** 2)
            st.markdown(f"**{t[var + '_var']}** · {int(est['dem'][i, j])} m · {t['cerca']} {cercano['nombre']}")
            a, b = st.columns(2)
            a.metric(t["modelo"], f"{fino[i, j]:.1f}")
            b.metric(t["gfs"], f"{grueso[gi, gj]:.1f}", f"{grueso[gi, gj] - fino[i, j]:+.1f}",
                     delta_color="off")
        else:
            st.info(t["fuera"])

if vista == 2:
    st.caption(t["ab"])
    cols = st.columns(2)
    res = []
    for k, (col, letra) in enumerate(zip(cols, "AB")):
        with col:
            st.markdown(f"**{letra}**")
            n = st.selectbox(t["lugar"], nombres, index=min(k * 5, len(nombres) - 1), key=f"l{letra}")
            d = elegir_noche(f"n{letra}")
            res.append(resumen(n, d))
            semaforo(res[-1])
    a, b = res
    dif = round(a["tmin_c"] - b["tmin_c"], 1)
    if dif:
        frio = ("A", a) if dif < 0 else ("B", b)
        st.info(t["mas_frio"].format(x=frio[0], lugar=frio[1]["lugar"], d=abs(dif)))
    else:
        st.info(t["igual"])

if vista == 3:
    noche_u = elegir_noche("n3")
    prov = st.selectbox(t["provincia"], [t["todas"]] + sorted({l["provincia"] for l in lugares}))
    filas = boletin.ordenar([resumen(l["nombre"], noche_u) for l in lugares
                             if prov in (t["todas"], l["provincia"])])
    st.markdown('<div class="datos">' + "".join(
        f"<div><small>{textos.ICONO[n]} {t[n]}</small><b>{sum(f['nivel'] == n for f in filas)}</b></div>"
        for n in ("rojo", "ambar", "verde")) + "</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{" ": textos.ICONO[f["nivel"]], t["col_lugar"]: f["lugar"], "°C": f["tmin_c"],
                                t["col_hora"]: f["hora_tmin"], "m": f["altitud_m"]} for f in filas]),
                 hide_index=True, width="stretch",
                 column_config={"°C": st.column_config.NumberColumn(format="%.1f")})
    st.subheader(t["boletin"])
    txt = boletin.texto(filas, noche_u, idioma, demo)
    png = boletin.imagen(filas, noche_u, idioma, demo)
    st.image(png)
    st.link_button(t["whatsapp"], "https://wa.me/?text=" + quote(txt))
    c1, c2 = st.columns(2)
    c1.download_button(f"{t['descargar']} PNG", png, f"boletin_{noche_u}.png", "image/png")
    c2.download_button(f"{t['descargar']} TXT", txt, f"boletin_{noche_u}.txt", "text/plain")

st.divider()
st.caption(f"{t['fuente']}: {info['fuente']}. {t['pie']}")
