"""Shadonw: alerta de heladas a 3 km. Ejecutar:  streamlit run app/streamlit_app.py"""
from datetime import timedelta
from html import escape
from urllib.parse import quote

import numpy as np
import streamlit as st
from streamlit_folium import st_folium

import prediccion
from nucleo import aviso, boletin, datos, estilo, geo, mapa, riesgo, textos, ubicacion
from nucleo.lugares import celda, celda_gfs, ubicar

st.set_page_config(page_title="Shadonw", page_icon="❄️", layout="centered")
st.markdown(estilo.CSS, unsafe_allow_html=True)

cab_marca, cab_idioma = st.columns([3, 2], vertical_alignment="center")
idioma = cab_idioma.segmented_control("Idioma / Rimay", ["es", "qu"], default="es", label_visibility="collapsed",
                                      format_func={"es": "Castellano", "qu": "Runasimi"}.get) or "es"
t = textos.T[idioma]
# el lector de pantalla necesita saber en qué idioma está la página ("qu" o "es")
st.html(f'<script>document.documentElement.lang = "{idioma}"</script>', unsafe_allow_javascript=True)
cab_marca.markdown(f'<div class="marca" role="heading" aria-level="1"><i aria-hidden="true"></i>{t["titulo"]}</div><div class="bajada">{t["lema"]}</div>',
                   unsafe_allow_html=True)
st.markdown('<div class="paisaje" role="img" aria-label="Nevado, casa de adobe, eucaliptos y llama"></div>',
            unsafe_allow_html=True)

cuerpo, pie = st.container(), st.container()
demo = pie.toggle(t["demo"], value=False)


caja_fuentes = pie.empty()


def fuentes(origen_datos=""):
    caja_fuentes.markdown(
        f'<div class="fuentes">{t["f_pronostico"]}: <a href="{estilo.FUENTE_OPENMETEO}" target="_blank">Open-Meteo</a>'
        f' (GFS){origen_datos}<br>{t["f_detalle"]}<br>'
        f'<a href="{estilo.AVISOS_SENAMHI}" target="_blank">{t["f_oficial"]}</a><br>{t["pie"]}</div>',
        unsafe_allow_html=True)


fuentes()

faltan = prediccion.estado()
if faltan or not datos.STATIC.exists():
    if not datos.STATIC.exists():
        faltan.append("data/static.npz")
    cuerpo.error("La app no muestra predicciones sin el modelo. Faltan: " + ", ".join(faltan))
    cuerpo.markdown("1. Copia `static.npz` y `train.npz` de Kaggle en `data/`.\n"
                "2. Copia tus pesos a `models/modelo.pt`.\n"
                "3. Ejecuta `python app/preparar_modelo.py` y recarga.")
    st.stop()


@st.cache_data(ttl=900, show_spinner="Calculando el mapa a 3 km…")
def pronostico(es_demo, firma_modelo):
    est = datos.cargar_estaticos()
    X, times, info = datos.gfs_demo() if es_demo else datos.gfs_actual()
    Xw, tw = datos.ventanas(X, times)
    return prediccion.predecir(Xw, tw, est), Xw[:, -1], [datos.a_hora_peru(x) for x in tw], info


with cuerpo:
    try:
        est = datos.cargar_estaticos()
        sal, gfs, horas, info = pronostico(demo, prediccion.firma())
    except Exception as e:
        st.error(str(e))
        st.stop()

    if demo:
        st.warning(t["demo_aviso"])
        fuentes(f". Demo: {info['fuente']}")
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


    def nombre_noche(d):
        if not demo:
            hoy = riesgo.noche_de(datos.ahora_peru()) or datos.ahora_peru().date()
            if d == hoy:
                return t["hoy"]
            if d == hoy + timedelta(days=1):
                return t["manana"]
        return textos.fecha_noche(d, idioma)


    def elegir_noche(clave):
        return st.segmented_control(t["noche"], lista_noches, default=lista_noches[0], key=clave,
                                    format_func=nombre_noche, label_visibility="collapsed") or lista_noches[0]


    def resumen(nombre, noche):
        return riesgo.resumen(sal, horas, todas[noche], por_nombre[nombre], noche)


    @st.cache_data(ttl=86400, show_spinner=False)
    def nombre_en_osm(lat, lon):
        return geo.nombre_osm(lat, lon)


    def semaforo(r, chico=False):
        st.markdown(estilo.cielo(r, t, textos.decision(r, idioma), chico), unsafe_allow_html=True)


    MI_ZONA = "__mi_zona__"

    # Solo se dibuja la vista elegida: un mapa creado en una pestaña oculta calcula mal los toques
    # ?vista=municipio en la dirección abre directo esa sección. Es comodidad, no control de acceso.
    inicio = {"lugar": 0, "mapa": 1, "comparar": 2, "municipio": 3}.get(st.query_params.get("vista"), 0)
    vista = st.segmented_control(t["seccion"], range(4), default=inicio, format_func=lambda k: t["pestanas"][k],
                                 key="vista", label_visibility="collapsed", width="stretch")
    vista = inicio if vista is None else vista
    st.markdown(f'<div class="solo-lector" role="heading" aria-level="2">{t["pestanas"][vista]}</div>',
                unsafe_allow_html=True)

    if vista == 0:
        # ?lugar=Carhuaz en la URL abre directo ese lugar (útil para compartir)
        inicial = st.query_params.get("lugar")
        st.session_state.setdefault("elegido", inicial if inicial in nombres else nombres[0])

        posicion = ubicacion.boton(t)
        if posicion:
            # se redondea a unos 100 m: basta para la celda de 3 km y no se guarda la posición exacta
            st.session_state["yo"] = [round(posicion[0], 3), round(posicion[1], 3)]
            st.session_state["elegido"] = MI_ZONA
        yo, opciones, zona = st.session_state.get("yo"), nombres, None
        if yo:
            if (est["lat"].min() <= yo[0] <= est["lat"].max()) and (est["lon"].min() <= yo[1] <= est["lon"].max()):
                i, j = celda(est, yo[0], yo[1])
                cerca = min(lugares, key=lambda l: geo.distancia_km(yo[0], yo[1], l["lat"], l["lon"]))
                zona = dict(nombre=t["mi_zona"].format(lugar=cerca["nombre"]), provincia=cerca["provincia"],
                            lat=yo[0], lon=yo[1], i=i, j=j, altitud=int(round(est["dem"][i, j])))
                opciones = [MI_ZONA] + nombres
            else:
                st.info(t["fuera"])
        if st.session_state["elegido"] not in opciones:
            st.session_state["elegido"] = nombres[0]
        st.session_state["pueblo"] = st.session_state["elegido"]
        nombre = st.selectbox(t["lugar"], opciones, key="pueblo",
                              format_func=lambda n: zona["nombre"] if n == MI_ZONA else n,
                              on_change=lambda: st.session_state.update(elegido=st.session_state["pueblo"]))
        noche = elegir_noche("n1")
        l = zona if nombre == MI_ZONA else por_nombre[nombre]
        r = riesgo.resumen(sal, horas, todas[noche], l, noche)
        semaforo(r)
        idx = todas[noche]
        temps = [round(float(v), 1) for v in sal[idx, l["i"], l["j"], 1] - 273.15]
        st.markdown(estilo.horas_noche(temps, [horas[k] for k in idx], [riesgo.nivel(v) for v in temps], t),
                    unsafe_allow_html=True)
        st.markdown(f'<div class="linea"><div>{t["humedad"]} <b>{r["humedad_pct"]} %</b></div>'
                    f'<div>{t["viento"]} <b>{r["viento_max_kmh"]} km/h</b></div>'
                    f'<div>{t["altitud"]} <b>{r["altitud_m"]} m</b></div></div>', unsafe_allow_html=True)

        with st.expander(t["compartir"]):
            usar_ia, clave = False, (nombre, noche, idioma, demo, r["tmin_c"], r["hora_tmin"])
            # la IA es opcional: solo aparece si hay clave configurada, y solo en castellano
            if aviso.disponible() and idioma == "es":
                usar_ia = st.checkbox(t["usar_ia"])
                # se llama al pulsar el botón, nunca en cada recarga
                if usar_ia and st.button(t["generar"]):
                    st.session_state["aviso"] = (clave, aviso.redactar(r, idioma, True))
            guardado = st.session_state.get("aviso")
            texto, origen = (guardado[1] if usar_ia and guardado and guardado[0] == clave
                             else aviso.redactar(r, idioma))
            if demo:
                texto = f"[{t['demo_aviso']}] {texto}"
            texto += f"\n{t['no_oficial']}\n{t['f_pronostico']}: Open-Meteo.com (GFS)."
            st.code(texto, language=None, wrap_lines=True)
            st.link_button(t["whatsapp"], "https://wa.me/?text=" + quote(texto), type="primary")
            st.caption(f"{t['origen']}: {origen}. {t['nota']}")

    if vista == 1:
        noche_m = elegir_noche("n2")
        var = st.selectbox(t["variable"], list(mapa.ESCALAS), format_func=lambda v: t[f"{v}_var"])
        ver_gfs = st.toggle(t["comparar_gfs"], key="ver_gfs")
        limites = [[float(est["lat"].min()), float(est["lon"].min())],
                   [float(est["lat"].max()), float(est["lon"].max())]]
        idx = todas[noche_m]
        fino, grueso = mapa.campo(sal, idx, var), mapa.campo(gfs, idx, var)
        if ver_gfs:
            valores, la, lo = grueso, est["glat"], est["glon"]
        else:
            valores, la, lo = fino, est["lat"], est["lon"]

        # punto tocado: nombre local, si no OpenStreetMap, si no solo la posición
        sel = st.session_state.get("punto")
        dentro = bool(sel) and (limites[0][0] <= sel[0] <= limites[1][0]
                                and limites[0][1] <= sel[1] <= limites[1][1])
        nombre_sel = cercano = None
        coords = f"{abs(sel[0]):.4f}° S, {abs(sel[1]):.4f}° O" if sel else ""
        if dentro:
            cercano = geo.mas_cercano(sel[0], sel[1], lugares)
            if cercano[1] <= geo.CERCA_KM:
                nombre_sel = cercano[0]
            else:
                try:
                    nombre_sel = nombre_en_osm(round(sel[0], 4), round(sel[1], 4))
                except Exception:
                    pass  # sin internet o sin servicio: se muestra la posición

        m = mapa.construir(valores, la, lo, var, limites, lugares, sel, nombre_sel or coords, geo.HITOS)
        st.caption(f"{t['toca']} {t['mapa_voz']}")
        salida = st_folium(m, use_container_width=True, height=460, returned_objects=["last_clicked"],
                           key=f"mapa-{ver_gfs}-{var}-{noche_m}-{demo}")
        st.markdown(mapa.leyenda(var, t[f"{var}_var"]), unsafe_allow_html=True)
        st.markdown(f'<div class="claves"><i class="k-nevado" aria-hidden="true"></i>{t["nevado"]}'
                    f'<i class="k-laguna" aria-hidden="true"></i>{t["laguna"]}'
                    f'<i class="k-pueblo" aria-hidden="true"></i>{t["pueblo"]}</div>', unsafe_allow_html=True)
        clic = (salida or {}).get("last_clicked")
        if clic and [clic["lat"], clic["lng"]] != sel:
            st.session_state["punto"] = [clic["lat"], clic["lng"]]
            st.rerun()
        if dentro:
            i, j = celda(est, sel[0], sel[1])
            gi, gj = celda_gfs(est, sel[0], sel[1])
            st.markdown(
                f'<div class="punto" role="status">'
                + f'<b role="heading" aria-level="3">{escape(nombre_sel or t["posicion"])}</b>'
                f'<div>{coords}, {int(est["dem"][i, j])} m</div>'
                f'<div>{escape(t["cerca"].format(lugar=cercano[0], km=f"{cercano[1]:.1f}"))}</div></div>',
                unsafe_allow_html=True)
            st.caption(t[f"{var}_var"])
            a, b = st.columns(2)
            a.metric(t["modelo"], f"{fino[i, j]:.1f}")
            b.metric(t["mundial"], f"{grueso[gi, gj]:.1f}")
        elif sel:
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
                semaforo(res[-1], chico=True)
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
        st.markdown('<div class="puntos">' + "".join(
            f'<span class="{n}"></span><b>{sum(f["nivel"] == n for f in filas)}</b> {t[n]}'
            for n in ("rojo", "ambar", "verde")) + "</div>", unsafe_allow_html=True)
        st.markdown(estilo.tabla(filas, t), unsafe_allow_html=True)
        txt = boletin.texto(filas, noche_u, idioma, demo)
        png = boletin.imagen(filas, noche_u, idioma, demo)
        st.link_button(t["whatsapp"], "https://wa.me/?text=" + quote(txt), type="primary")
        st.download_button(f"{t['descargar']} CSV", boletin.tabla_csv(filas, noche_u, idioma, demo),
                           f"shadonw_{noche_u}.csv", "text/csv")
        with st.expander(t["boletin"]):
            st.image(png)
            c1, c2 = st.columns(2)
            c1.download_button(f"{t['descargar']} PNG", png, f"boletin_{noche_u}.png", "image/png")
            c2.download_button(f"{t['descargar']} TXT", txt, f"boletin_{noche_u}.txt", "text/plain")
            st.download_button(t["ligero"] + " (HTML)", boletin.pagina_ligera(filas, noche_u, idioma, demo),
                               f"shadonw_{noche_u}.html", "text/html")
