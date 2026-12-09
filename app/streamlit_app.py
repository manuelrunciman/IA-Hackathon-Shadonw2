"""Shadonw: alerta de heladas a 3 km. Ejecutar:  streamlit run app/streamlit_app.py"""
import json
from datetime import datetime
from datetime import timedelta
from pathlib import Path
from urllib.parse import quote

import numpy as np
import streamlit as st

import prediccion
from nucleo import aviso, boletin, datos, estilo, geo, graficas, mallas, riesgo, tarjetas, textos, ubicacion, visor
from nucleo import pronostico as pronostico_guardado
from nucleo.lugares import celda, celda_gfs, ubicar

MI_ZONA = "__mi_zona__"

st.set_page_config(page_title="Shadonw", page_icon="❄️", layout="wide")
st.markdown(estilo.CSS, unsafe_allow_html=True)

# barra superior de los bocetos: quién eres a la izquierda, idioma a la derecha
inicio_vista = st.query_params.get("vista")
with st.container(key="barra"):
    c_perfil, c_idioma = st.columns([1, 1], vertical_alignment="center")
    idioma = c_idioma.selectbox("Idioma / Rimay", ["es", "qu"], label_visibility="collapsed", key="idioma",
                                format_func={"es": "Es", "qu": "Qu"}.get)
    t = textos.T[idioma]
    perfil = c_perfil.segmented_control(t["perfil"], [0, 1], default=int(inicio_vista == "municipio"), key="perfil",
                                        label_visibility="collapsed", format_func=lambda k: t[("ciudadano", "municipio")[k]])
    perfil = int(inicio_vista == "municipio") if perfil is None else perfil
# el lector de pantalla necesita saber en qué idioma está la página ("qu" o "es")
st.html(f'<script>document.documentElement.lang = "{idioma}"</script>', unsafe_allow_javascript=True)
st.markdown(f'<div class="marca" role="heading" aria-level="1"><i aria-hidden="true"></i>{t["titulo"]}</div><div class="bajada">{t["lema"]}</div>',
            unsafe_allow_html=True)
clase, voz = ("paisaje-muni", t["img_muni"]) if perfil else ("paisaje", t["img_paisaje"])
st.markdown(f'<div class="{clase}" role="img" aria-label="{voz}"></div>', unsafe_allow_html=True)

cuerpo, pie = st.container(), st.container()
_FICHA = Path(__file__).resolve().parents[1] / "models" / "ficha_modelo.json"   # cifras del modelo: se edita al cambiar los pesos
FICHA = json.loads(_FICHA.read_text(encoding="utf-8")) if _FICHA.exists() else dict(
    redes="–", parametros_por_red=0, ancho="–", bloques="–", horas_entrada=[0])
demo = pie.toggle(t["demo"], value=False, key="demo")   # noche fría guardada (18/7/2024), sin conexión


with pie:
    caja_fuentes = st.empty()      # siempre visible, al final de la página


def fuentes(origen_datos="", actualizado=None):
    """Pie de página, siempre visible: cuándo se actualizó, advertencia, fuentes y la franja de pallay."""
    linea1 = f'<span>{t["pie_actualizado"].format(cuando=actualizado)}</span>' if actualizado else ""
    caja_fuentes.markdown(
        f'<div class="c-pie"><div>{linea1}<span>{t["pie_estimado"]}</span></div>'
        f'<div><span>{t["pie_no_sustituye"]}</span><span><a href="#detalles-pronostico">{t["pie_fuentes"]}</a></span></div></div>'
        f'<div class="fuentes" id="detalles-pronostico">{t["f_pronostico"]}: <a href="{estilo.FUENTE_OPENMETEO}" target="_blank">Open-Meteo</a>'
        f' (GFS){origen_datos}<br>{t["f_detalle"]}<br>'
        f'<a href="{estilo.AVISOS_SENAMHI}" target="_blank">{t["f_oficial"]}</a><br>{t["pie"]}</div><div class="franja-pallay" aria-hidden="true"></div>',
        unsafe_allow_html=True)


fuentes()

faltan = prediccion.estado()
if faltan or not datos.STATIC.exists():
    if not datos.STATIC.exists():
        faltan.append("data/static.npz")
    cuerpo.error("La app no muestra predicciones sin el modelo. Faltan: " + ", ".join(faltan))
    cuerpo.markdown("1. Copia `static.npz` y `train.npz` de Kaggle en `data/`.\n"
                "2. Los pesos finales van en `models/model_final.pt`.\n3. Recarga la página.")
    st.stop()


@st.cache_data(show_spinner=False)
def pronostico(es_demo, version_archivo):
    return pronostico_guardado.leer(es_demo)


with cuerpo:
    try:
        est = datos.cargar_estaticos()
        try:
            version = pronostico_guardado.ruta(demo).stat().st_mtime_ns
            sal, gfs, horas, info = pronostico(demo, version)
        except (FileNotFoundError, ValueError):
            # sin pronóstico guardado (o de otros pesos): se calcula ahora, como hacía la versión de main
            try:
                with st.spinner(t["cargando"]):
                    pronostico_guardado.guardar(demo, pronostico_guardado.calcular(demo))
                version = pronostico_guardado.ruta(demo).stat().st_mtime_ns
                sal, gfs, horas, info = pronostico(demo, version)
            except Exception:
                st.error(t["sin_pronostico"].format(cmd="python app/actualizar_pronostico.py" + (" --demo" if demo else "")))
                st.stop()
    except Exception as e:
        st.error(str(e))
        st.stop()

    if demo:
        st.warning(t["demo_aviso"])
        fuentes(f". Demo: {info['fuente']}")
    elif info["respaldo"]:
        st.warning(t["respaldo"].format(h=info["edad_h"]))
    _act = datos.ahora_peru() - timedelta(hours=info["generado_h"])
    fuentes("", ("hoy, " if _act.date() == datos.ahora_peru().date() else f"{_act.day}/{_act.month}, ") + _act.strftime("%H:%M"))
    if info["generado_h"] > 6:
        st.warning(t["pron_viejo"].format(h=info["generado_h"]))

    todas = riesgo.noches_completas(horas)
    if not demo:
        ahora = datos.ahora_peru()
        todas = {d: ks for d, ks in todas.items() if d >= ahora.date()}
    todas = dict(list(todas.items())[:3])      # el modelo cubre tres días: no se muestran más
    if not todas:
        st.error("El pronóstico disponible no cubre ninguna noche vigente. Revisa la conexión y vuelve a ejecutar app/actualizar_pronostico.py.")
        st.stop()

    lugares = ubicar(est)
    if not lugares:
        st.error("Ningún lugar cae dentro de la grilla: revisa las coordenadas de static.npz.")
        st.stop()
    por_nombre = {l["nombre"]: l for l in lugares}
    nombres = list(por_nombre)
    lista_noches = list(todas)
    limites = [[float(est["lat"].min()), float(est["lon"].min())], [float(est["lat"].max()), float(est["lon"].max())]]
    hitos = [h for h in geo.HITOS if limites[0][0] <= h[2] <= limites[1][0] and limites[0][1] <= h[3] <= limites[1][1]]
    hoy = None if demo else datos.ahora_peru().date()

    def nombre_dia_corto(d):
        if d == hoy:
            return t["dia_hoy"]
        if hoy and d == hoy + timedelta(days=1):
            return t["manana"].replace(" paqas", "")
        return textos.DIAS[idioma][d.weekday()]

    def horas_del_dia(d):
        """Índices de las horas de calendario (00 a 23) de ese día."""
        return [k for k, h in enumerate(horas) if h.date() == d]

    def hora_actual(idx):
        if demo:
            return None
        ahora = datos.ahora_peru()
        return next((n for n, k in enumerate(idx) if horas[k].date() == ahora.date() and horas[k].hour == ahora.hour), None)

    def elegir_fecha(clave):
        with st.container(key=f"fechas-{clave}"):
            return st.segmented_control(
                t["dia"], lista_noches, default=lista_noches[0], key=f"{clave}-{demo}-{idioma}", width="stretch",
                format_func=lambda d: f"{d.day}/{d.month}\n{nombre_dia_corto(d)}",
                label_visibility="collapsed") or lista_noches[0]

    def navegar(etiquetas, clave, inicio=0, solo_lector=None):
        k_ = f"{clave}-{idioma}"
        extra = {} if k_ in st.session_state else {"default": inicio}
        with st.container(key="nav" if not clave.startswith("navc") else "navc"):
            k = st.segmented_control(t["seccion"], range(len(etiquetas)), key=k_, **extra,
                                     format_func=lambda k: etiquetas[k], label_visibility="collapsed", width="stretch")
        k = inicio if k is None else k
        st.markdown(f'<div class="solo-lector" role="heading" aria-level="2">{(solo_lector or etiquetas)[k]}</div>', unsafe_allow_html=True)
        return k

    def titulo_c(titulo_, sub):
        st.markdown(f'<div class="c-titulo" role="heading" aria-level="2">{titulo_}</div><p class="c-subtitulo">{sub}</p>', unsafe_allow_html=True)

    def tarjetas_txt(a, b):
        return t['cmp_dif'].format(a=(a if a['tmin_c'] <= b['tmin_c'] else b)['lugar'], d=str(abs(round(a['tmin_c'] - b['tmin_c'], 1))).replace('.', ','), b=(b if a['tmin_c'] <= b['tmin_c'] else a)['lugar']) if a['tmin_c'] != b['tmin_c'] else t['cmp_igual'].format(a=a['lugar'], b=b['lugar'])

    def titulo(texto):
        st.markdown(f'<div class="titulo-noche" role="heading" aria-level="3">{texto}</div>', unsafe_allow_html=True)

    def puente(clave):
        """Caja de texto oculta: el mapa (en su recuadro) escribe aquí el pueblo que se tocó y la página se actualiza."""
        return st.text_input("puente", key=clave, label_visibility="collapsed")

    def resumen(nombre, noche):
        return riesgo.resumen(sal, horas, todas[noche], por_nombre[nombre], noche)

    def semaforo(r, **kw):
        st.markdown(estilo.cielo(r, t, textos.decision(r, idioma), **kw), unsafe_allow_html=True)

    def panel_dia(l, d, clave, paso=30):
        """Pestañas Temperatura / Humedad / Viento y su curva por hora."""
        with st.container(key="tabs-hora"):
            v = st.segmented_control(t["variable"], ["tmin", "hum", "viento"], default="tmin", key=f"{clave}-{idioma}",
                                     label_visibility="collapsed",
                                     format_func=lambda v: {"tmin": t["temp_tab"], "hum": t["humedad"], "viento": t["viento"]}[v]) or "tmin"
        ks = todas[d]
        c = sal[ks, l["i"], l["j"]]
        temps = [round(float(x), 1) for x in c[:, 1] - 273.15]
        serie = {"tmin": c[:, 1] - 273.15, "hum": c[:, 0], "viento": (c[:, 2] ** 2 + c[:, 3] ** 2) ** 0.5 * 3.6}[v]
        unidad, nombre_v = {"tmin": ("°C", t["temp_tab"]), "hum": ("%", t["humedad"]), "viento": ("km/h", t["viento"])}[v]
        st.markdown(estilo.panel_horas([float(x) for x in serie], temps, [horas[k] for k in ks], unidad, nombre_v, t,
                                       hora_actual(ks), paso), unsafe_allow_html=True)
        st.caption(t["dia_nota"] + (f" ({t['parcial']})" if len(ks) < 24 else ""))

    def mapa_vivo(modo, d, punto=None, ab=None, puente_clave=None):
        ks = todas[d]
        ahora_k = hora_actual(ks)
        st.iframe(visor.pagina(modo, sal, gfs, horas, ks, est, lugares, hitos, textos.VISOR[idioma],
                               inicial=ahora_k or 0, punto=punto, idx_noche=todas[d], ab=ab, puente=puente_clave))

    # ------------------------------------------------------------------ CIUDADANO
    def nombre_noche(d):
        k = (d - hoy).days if hoy else lista_noches.index(d)
        return t[("noche_hoy", "noche_manana", "noche_pasado")[min(max(k, 0), 2)]]

    def dias_icono(clave):
        """Pestañas de los tres días: Esta noche / Mañana / Pasado mañana, con la fecha debajo."""
        with st.container(key=f"fechas-{clave}"):
            return st.segmented_control(
                t["dia"], lista_noches, default=lista_noches[0], key=f"{clave}-{demo}-{idioma}", width="stretch",
                format_func=lambda d: f":material/dark_mode: {nombre_noche(d)}  \n{textos.fecha_noche(d, idioma)}",
                label_visibility="collapsed") or lista_noches[0]

    def noche_de(l, d):
        ks = todas[d]
        return ks, [float(x) for x in sal[ks, l["i"], l["j"], 1] - 273.15], [horas[k].strftime("%H:%M") for k in ks]

    def texto_compartir(r):
        texto, _ = aviso.redactar(r, idioma)
        return f"{texto}\n{t['no_oficial']}\n{t['f_pronostico']}: Open-Meteo.com (GFS)."

    if perfil == 0:
        clic = st.session_state.get("clic-mapa", "")
        if clic:                       # el mapa mandó "V|Pueblo|reloj" (ver mi lugar) o "A|Pueblo|reloj" (comparar)
            partes = clic.split("|")
            st.session_state["clic-mapa"] = ""
            if len(partes) >= 3 and partes[0] == "P":             # punto cualquiera del mapa: se ve como "mi zona"
                try:
                    st.session_state["yo"] = [round(float(partes[1]), 3), round(float(partes[2]), 3)]
                    st.session_state["elegido"] = MI_ZONA
                    st.session_state[f"navc-{idioma}"] = 0
                except ValueError:
                    pass
            if len(partes) >= 2 and partes[1] in por_nombre:
                if partes[0] == "V":
                    st.session_state["elegido"] = partes[1]
                    st.session_state[f"navc-{idioma}"] = 0
                elif partes[0] == "A":
                    st.session_state["lA"] = partes[1]
                    st.session_state[f"navc-{idioma}"] = 2
        inicio = {"lugar": 0, "mapa": 1, "comparar": 2}.get(inicio_vista, 0)
        etiquetas_c = [f":material/home: {t['pestanas_c'][0]}", f":material/map: {t['pestanas_c'][1]}",
                       f":material/compare_arrows: {t['pestanas_c'][2]}"]
        vista = navegar(etiquetas_c, "navc", inicio, solo_lector=t["pestanas_c"])

        if vista == 0:
            titulo_c(t["c_titulo"], t["c_sub"])
            inicial = st.query_params.get("lugar")
            st.session_state.setdefault("elegido", inicial if inicial in nombres else nombres[0])
            fila_lugar = st.columns([3, 2], vertical_alignment="bottom")
            with fila_lugar[1]:
                posicion = ubicacion.boton(t)
            if posicion:
                # se redondea a unos 100 m: basta para la celda de 3 km y no se guarda la posición exacta
                st.session_state["yo"] = [round(posicion[0], 3), round(posicion[1], 3)]
                st.session_state["elegido"] = MI_ZONA
            yo, opciones, zona = st.session_state.get("yo"), nombres, None
            if yo:
                if limites[0][0] <= yo[0] <= limites[1][0] and limites[0][1] <= yo[1] <= limites[1][1]:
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
            nombre = fila_lugar[0].selectbox(t["lugar"], opciones, key="pueblo",
                                             format_func=lambda n: zona["nombre"] if n == MI_ZONA else n,
                                             on_change=lambda: st.session_state.update(elegido=st.session_state["pueblo"]))
            l = zona if nombre == MI_ZONA else por_nombre[nombre]
            dia = dias_icono(f"dia-{nombre}")
            r = riesgo.resumen(sal, horas, todas[dia], l, dia)
            ks, temps, hs = noche_de(l, dia)
            pregunta = t[("q_hoy", "q_manana", "q_pasado")[min(max((dia - hoy).days if hoy else lista_noches.index(dia), 0), 2)]]
            st.markdown(tarjetas.tarjeta_helada(r, t, pregunta, tarjetas.rango_bajo(temps, hs, r["nivel"])), unsafe_allow_html=True)

            izq, der = st.columns([5, 7], gap="large")       # en celular se apilan: qué hacer, gráfico, próximas noches
            with izq:
                st.markdown(tarjetas.acciones(r, t), unsafe_allow_html=True)
            with der:
                with st.container(key="tabs-hora"):
                    v = st.segmented_control(t["variable"], ["tmin", "hum", "viento"], default="tmin", key=f"var_hora-{idioma}",
                                             label_visibility="collapsed",
                                             format_func=lambda v: {"tmin": t["temp_tab"], "hum": t["humedad"], "viento": t["viento"]}[v]) or "tmin"
                c = sal[ks, l["i"], l["j"]]
                serie = {"tmin": temps, "hum": [float(x) for x in c[:, 0]],
                         "viento": [float(x) * 3.6 for x in (c[:, 2] ** 2 + c[:, 3] ** 2) ** 0.5]}[v]
                unidad = {"tmin": "°C", "hum": "%", "viento": "km/h"}[v]
                ini = (t["hoy_a"] if dia == hoy else f"{dia.day}/{dia.month}") + ", " + hs[0]
                fin = t["a_manana"] + ", " + hs[-1]
                svg, ley = tarjetas.grafica(hs, [(t["temp_tab"] if v == "tmin" else t[{"hum": "humedad", "viento": "viento"}[v]], serie)], unidad,
                                            t[{"tmin": "temp_durante", "hum": "hum_durante", "viento": "viento_durante"}[v]], t,
                                            ahora=hora_actual(ks), umbral=(v == "tmin"), variable=v)
                st.markdown(tarjetas.tarjeta_grafica(t[{"tmin": "temp_durante", "hum": "hum_durante", "viento": "viento_durante"}[v]],
                                                     t["noche_rango"].format(a=ini, b=fin), svg, ley), unsafe_allow_html=True)
            filas_n = []
            for d in lista_noches:
                rd = riesgo.resumen(sal, horas, todas[d], l, d)
                filas_n.append((nombre_noche(d), textos.fecha_noche(d, idioma), rd["tmin_c"], rd["nivel"]))
            st.markdown(tarjetas.proximas(filas_n, t), unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            b1.link_button(t["compartir_pron"], "https://wa.me/?text=" + quote(texto_compartir(r)), icon=":material/share:",
                           type="primary", width="stretch")
            b2.link_button(t["ver_senamhi"], estilo.AVISOS_SENAMHI, icon=":material/open_in_new:", width="stretch")

        if vista == 1:
            titulo_c(t["m_titulo"] if "m_titulo" in t else "", t["m_sub"])
            provs = sorted({x["provincia"] for x in lugares})
            f1, f2 = st.columns([3, 2], vertical_alignment="bottom")
            prov = f1.selectbox(t["m_prov"], [t["m_todas"]] + provs, key=f"mprov-{idioma}")
            with f2:
                posicion = ubicacion.boton(t)
            elegido_m = None
            if posicion and limites[0][0] <= posicion[0] <= limites[1][0] and limites[0][1] <= posicion[1] <= limites[1][1]:
                elegido_m = min(lugares, key=lambda q: geo.distancia_km(posicion[0], posicion[1], q["lat"], q["lon"]))["nombre"]
            d = dias_icono("fm")
            vis = [x["nombre"] for x in lugares if prov == t["m_todas"] or x["provincia"] == prov]
            ks_m = todas[d]
            ahora_k = hora_actual(ks_m)
            st.iframe(visor.pagina("mapa", sal, gfs, horas, ks_m, est, lugares, hitos, textos.VISOR[idioma],
                                   inicial=ahora_k or 0, punto=dict(lat=0, lon=0, nombre=elegido_m) if elegido_m else None,
                                   idx_noche=ks_m, puente="clic-mapa", pines=None if prov == t["m_todas"] else vis))
            puente("clic-mapa")

        if vista == 2:
            titulo_c(t["cmp_titulo"], t["cmp_sub"])
            cols = st.columns(2, gap="large")
            res, series, ls = [], [], []
            for k, (col, letra) in enumerate(zip(cols, "AB")):
                with col:
                    f_l, f_s = st.columns([1, 5], vertical_alignment="bottom")
                    f_l.markdown(f'<div class="letra-grande" aria-hidden="true">{letra}</div>', unsafe_allow_html=True)
                    n = f_s.selectbox(t["lugar_" + letra.lower()], nombres, index=min(k * 5, len(nombres) - 1), key=f"l{letra}")
                    d = dias_icono(f"n{letra}")
                    rr = resumen(n, d)
                    ks, temps, hs = noche_de(por_nombre[n], d)
                    res.append(rr); series.append((n, temps, hs)); ls.append(n)
                    st.markdown(tarjetas.tarjeta_cmp(rr, tarjetas.rango_bajo(temps, hs, "rojo"), t), unsafe_allow_html=True)
            a, b = res
            st.markdown(tarjetas.banner_cmp(a, b, t), unsafe_allow_html=True)
            hs_ref = series[0][2]
            svg, ley = tarjetas.grafica(hs_ref, [(series[0][0], series[0][1]), (series[1][0], series[1][1][:len(hs_ref)] + [series[1][1][-1]] * (len(hs_ref) - len(series[1][1])))],
                                        "°C", t["temp_durante"], t)
            st.markdown(tarjetas.tarjeta_grafica(t["temp_durante"], t["noche_rango"].format(a=hs_ref[0], b=hs_ref[-1]), svg, ley), unsafe_allow_html=True)
            st.markdown(tarjetas.acciones_cmp(a, b, t), unsafe_allow_html=True)
            frio = a if a["tmin_c"] <= b["tmin_c"] else b
            comp = f"{tarjetas_txt(a, b)}\n{t['no_oficial']}"
            q1, q2 = st.columns(2)
            q1.link_button(t["cmp_compartir"], "https://wa.me/?text=" + quote(comp), icon=":material/share:", type="primary", width="stretch")
            q2.button(t["ver_en_lugar"].format(lugar=frio["lugar"]), icon=":material/open_in_new:", width="stretch",
                      on_click=lambda n=frio["lugar"]: st.session_state.update(elegido=n, **{f"navc-{idioma}": 0}))

    # ------------------------------------------------------------------ MUNICIPIO
    else:
        K_NAV = f"navm-{idioma}"
        HIST = Path(__file__).resolve().parent / "cache" / "historial_avisos.json"
        CANALES = {"wa": "mx_c_wa", "sms": "mx_c_sms", "radio": "mx_c_radio", "alt": "mx_c_alt"}

        def leer_hist():
            try:
                return json.loads(HIST.read_text(encoding="utf-8")) if HIST.exists() else []
            except ValueError:
                return []

        def guardar_hist(h):
            HIST.parent.mkdir(parents=True, exist_ok=True)
            HIST.write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")

        def celda_txt(v):
            return str(round(v, 1)).replace("-", "−").replace(".", ",")

        # órdenes que manda el mapa (se leen antes de crear los widgets que cambian)
        orden = st.session_state.get("clic-mapa", "")
        if orden:
            st.session_state["clic-mapa"] = ""
            p_ = orden.split("|")
            if p_[0] == "L" and len(p_) > 1 and p_[1] in por_nombre:          # Resumen → Laboratorio con ese pueblo
                lq = por_nombre[p_[1]]
                st.session_state["lab"] = dict(pt=[lq["lat"], lq["lon"], lq["nombre"]])
                st.session_state[K_NAV] = 1
            elif p_[0] == "P" and len(p_) >= 3:                                   # punto tocado en el Laboratorio
                try:
                    e_ = dict(pt=[float(p_[1]), float(p_[2]), p_[3] if len(p_) > 3 else ""])
                    if len(p_) >= 9:
                        e_.update(vista=[float(p_[5]), float(p_[6]), float(p_[4])], capa=p_[7], hora=int(float(p_[8])))
                    st.session_state["lab"] = e_
                except ValueError:
                    pass
            elif p_[0] == "X":
                st.session_state.pop("lab", None)
            elif p_[0] == "AV" and len(p_) > 1 and p_[1] in por_nombre:        # Laboratorio → Avisar
                st.session_state["av-sel"] = p_[1]
                st.session_state[K_NAV] = 2
            elif p_[0] == "V" and len(p_) > 1 and p_[1] in por_nombre:         # pueblo tocado en el mapa de Avisar
                st.session_state["av-sel"] = p_[1]
            elif p_[0] == "R" and len(p_) > 1 and p_[1] in CANALES:            # botón de canal: registro manual
                st.session_state["registrar"] = p_[1]

        def ir_lab(nombre_):
            lq_ = por_nombre[nombre_]
            st.session_state["lab"] = dict(pt=[lq_["lat"], lq_["lon"], lq_["nombre"]])
            st.session_state[K_NAV] = 1

        def ir_avisar(nombre_=None):
            if nombre_:
                st.session_state["av-sel"] = nombre_
            st.session_state[K_NAV] = 2

        vista = navegar([f":material/dashboard: {t['pestanas_m'][0]}", f":material/science: {t['pestanas_m'][1]}",
                         f":material/campaign: {t['pestanas_m'][2]}"], "navm", 0, solo_lector=t["pestanas_m"])

        def periodo_m():
            iconos = [":material/dark_mode:", ":material/light_mode:", ":material/calendar_today:"]
            with st.container(key="fechas-m"):
                return st.segmented_control(t["mx_periodo"], lista_noches, default=lista_noches[0], key=f"pm-{idioma}", width="stretch",
                                            format_func=lambda d: f"{iconos[min(lista_noches.index(d), 2)]} {nombre_noche(d)}") or lista_noches[0]

        def cabecera(titulo_, sub, con_periodo=True, actualizado=True):
            c1, c2 = st.columns([5, 4], vertical_alignment="bottom")
            c1.markdown(f'<div class="m-cab" role="heading" aria-level="2">{titulo_}</div><p class="m-cab-sub">{sub}</p>', unsafe_allow_html=True)
            with c2:
                if actualizado:
                    txt = t["mx_act"].format(h=_act.strftime("%H:%M")) if con_periodo else t["mx_hora_peru"].format(h=datos.ahora_peru().strftime("%H:%M"))
                    st.markdown(f'<div class="m-act">{txt}</div>', unsafe_allow_html=True)
                return periodo_m() if con_periodo else lista_noches[0]

        def panorama(noche):
            ks = todas[noche]
            filas_ = boletin.ordenar([riesgo.resumen(sal, horas, ks, por_nombre[n], noche) for n in nombres])
            mins = np.round(sal[ks, :, :, 1].min(axis=0) - 273.15, 1)
            return ks, filas_, mins

        def kpi2(icono, titulo_, valor, nivel="", sub=""):
            return (f'<div class="m-kpi2 {nivel}"><span class="k-ic" aria-hidden="true">{icono}</span><div><small>{titulo_}</small><b>{valor}</b>'
                    f'{f"<small>{sub}</small>" if sub else ""}</div></div>')

        def pill_nivel(nv, corto=True):
            ic_ = {"rojo": "copo", "ambar": "alerta", "verde": "brote"}[nv]
            txt = {"rojo": t["mx_lv_helada"], "ambar": t["mx_lv_prec"], "verde": t["mx_lv_sin"]}[nv]
            return f'<span class="pill {nv}">{tarjetas.ico(ic_, 16)} {txt}</span>'

        def prioritarias(filas_):
            rojas = [f for f in filas_ if f["nivel"] == "rojo"]
            return (rojas or [f for f in filas_ if f["nivel"] == "ambar"])[:6 if not rojas else 99]

        def periodo_txt(f):
            a_, b_ = (f["ini_helada"], f["fin_helada"]) if f["nivel"] == "rojo" else (f["hora_inicio_riesgo"], f["hora_fin_riesgo"])
            return f"{a_} – {b_}" if a_ else "—"

        def avisados_de(noche):
            return {n for h in leer_hist() if h["noche"] == str(noche) for n in h["lugares"]}

        def seguimiento(prior, noche, clase="", enlace=""):
            av = avisados_de(noche) & {f["lugar"] for f in prior}
            pct = round(100 * len(av) / len(prior)) if prior else 0
            return (f'<div class="c-card seg {clase}"><div class="seg-t">{tarjetas.ico("doc", 28)}<div><h3>{t["mx_hoy_t"] if clase else t["mx_seg_t"]}</h3>'
                    f'<p>{t["mx_seg_n"].format(a="<b>" + str(len(av)) + "</b>", b="<b>" + str(len(prior)) + "</b>")}</p></div></div>'
                    f'<div class="seg-b"><div class="barra-p" role="progressbar" aria-valuenow="{pct}" aria-valuemin="0" aria-valuemax="100"><i style="width:{pct}%"></i></div><b>{pct}%</b></div>'
                    f'<p class="seg-n">{tarjetas.ico("info", 18)} {t["mx_seg_nota"]}</p>{enlace}</div>')

        # ---------------------------------------------------------- RESUMEN
        if vista == 0:
            noche_u = cabecera(t["mx_res_t"], t["mx_res_sub"])
            ks_n, filas, mins = panorama(noche_u)
            N = len(filas)
            n_r, n_a = sum(f["nivel"] == "rojo" for f in filas), sum(f["nivel"] == "ambar" for f in filas)
            n_v = N - n_r - n_a
            if n_r:
                rojas = [f for f in filas if f["nivel"] == "rojo"]
                a_ = min((f["ini_helada"] for f in rojas), key=estilo.orden_hora)
                b_ = max((f["fin_helada"] for f in rojas), key=estilo.orden_hora)
                ban = f'<b>{t["mx_ban_si"].format(n=n_r, total=N)}</b> {t["mx_ban_si2"].format(a=a_, b=b_)}'
            else:
                ban = f'<b>{t["mx_ban_no"]}</b> {t["mx_ban_no2"].format(n=n_a)}'
            st.markdown(f'<div class="m-banner" role="status">{ban}</div>', unsafe_allow_html=True)
            frio = min(f["tmin_c"] for f in filas)
            st.markdown('<div class="m-kpis2" role="group">' + kpi2(tarjetas.ico("copo", 44), t["mx_k_helada"], t["mx_de"].format(a=n_r, b=N), "rojo")
                        + kpi2(tarjetas.ico("alerta", 44), t["mx_k_prec"], t["mx_de"].format(a=n_a, b=N), "ambar")
                        + kpi2(tarjetas.ico("brote", 44), t["mx_k_sin"], t["mx_de"].format(a=n_v, b=N), "verde")
                        + kpi2(tarjetas.ico("termo", 44), t["mx_k_min"], f"{celda_txt(frio)} °C", "azul") + "</div>", unsafe_allow_html=True)
            prior = prioritarias(filas)[:3]
            c_mapa, c_der = st.columns([1.25, 1], gap="medium")
            with c_mapa:
                with st.container(key="mapacard"):
                    st.markdown(f'<div class="m-card-t" role="heading" aria-level="3">{t["mx_mapa_t"].format(noche=nombre_noche(noche_u))}</div>', unsafe_allow_html=True)
                    tv = dict(textos.VISOR[idioma], m_pop_ver=t["mx_ver_det"])
                    st.iframe(visor.pagina("mapa", sal, gfs, horas, ks_n, est, lugares, hitos, tv, inicial=hora_actual(ks_n) or 0,
                                           idx_noche=ks_n, puente="clic-mapa", muni=3))
                    puente("clic-mapa")
            with c_der:
                with st.container(key="prioritarias"):
                    st.markdown(f'<div class="m-card-t fila-t" role="heading" aria-level="3"><span>{t["mx_prio_t"]}</span>'
                                f'<a href="#tabla-loc">{t["mx_ver_todas"].format(n=N)} &rarr;</a></div>', unsafe_allow_html=True)
                    filas_p = "".join(
                        f'<tr><td>{n}</td><td><span class="lv-ic {f["nivel"]}">{tarjetas.ico({"rojo": "copo", "ambar": "alerta", "verde": "brote"}[f["nivel"]], 20)}</span> {f["lugar"]}</td>'
                        f'<td><b>{celda_txt(f["tmin_c"])} °C</b></td><td>{f["hora_tmin"]}</td><td>{periodo_txt(f)}</td></tr>' for n, f in enumerate(prior, 1))
                    st.markdown(f'<div class="desliza-tabla"><table class="tabla-sencilla tabla-prio"><thead><tr><th>{t["mx_th_n"]}</th><th>{t["mx_th_loc"]}</th><th>{t["mx_th_tmin"]}</th>'
                                f'<th>{t["mx_th_hmin"]}</th><th>{t["mx_th_per"]}</th></tr></thead><tbody>{filas_p}</tbody></table></div>', unsafe_allow_html=True)
                    b1, b2 = st.columns(2)
                    if prior:
                        b1.button(t["mx_preparar"], icon=":material/notifications:", type="primary", width="stretch", key="r-prep",
                                  on_click=ir_avisar, args=(prior[0]["lugar"],))
                        b2.button(t["mx_analizar"], icon=":material/science:", width="stretch", key="r-anal", on_click=ir_lab, args=(prior[0]["lugar"],))
                st.markdown(seguimiento(prior, noche_u), unsafe_allow_html=True)
            # ---- tabla por localidad
            st.markdown('<div id="tabla-loc"></div>', unsafe_allow_html=True)
            c_tab, c_sup = st.columns([1.6, 1], gap="medium")
            with c_tab:
                with st.container(key="tablaloc"):
                    h1, h2, h3 = st.columns([1.1, 2.9, 1.7], vertical_alignment="center")
                    h1.markdown(f'<div class="m-card-t" role="heading" aria-level="3">{t["mx_pron_t"]}</div>', unsafe_allow_html=True)
                    opciones = ["todas", "helada", "prec"]
                    etq = {"todas": t["mx_f_todas"].format(n=N), "helada": t["mx_f_helada"].format(n=n_r), "prec": t["mx_f_prec"].format(n=n_a)}
                    filtro = h2.segmented_control(t["mx_pron_t"], opciones, default="todas", key=f"mx-f-{idioma}", label_visibility="collapsed",
                                                  format_func=etq.get) or "todas"
                    q = h3.text_input(t["mx_buscar"], key=f"mx-q-{idioma}", placeholder=t["mx_buscar"], label_visibility="collapsed", icon=":material/search:")
                    vis = [f for f in filas if (filtro == "todas" or (filtro == "helada" and f["nivel"] == "rojo") or (filtro == "prec" and f["nivel"] == "ambar"))
                           and q.strip().lower() in f["lugar"].lower()]
                    TAM = 4
                    npag = max(1, -(-len(vis) // TAM))
                    clave_f = (filtro, q.strip().lower())
                    if st.session_state.get("mx-cf") != clave_f:
                        st.session_state["mx-cf"] = clave_f
                        st.session_state["mx-pag"] = 1
                    pag = min(max(st.session_state.get("mx-pag", 1), 1), npag)
                    hc1, hc2 = st.columns([8.2, 1.2], vertical_alignment="center")
                    hc1.markdown(f'<div class="fila-tabla cab"><span>{t["mx_th_loc"]}</span><span>{t["mx_th_tmin"]}</span><span>{t["mx_th_hmin"]}</span><span>{t["mx_th_horas"]}</span>'
                                 f'<span>{t["mx_th_estado"]}</span></div>', unsafe_allow_html=True)
                    hc2.markdown(f'<div class="fila-tabla cab sola"><span>{t["mx_th_accion"]}</span></div>', unsafe_allow_html=True)
                    for f in vis[(pag - 1) * TAM: pag * TAM]:
                        r1, r2 = st.columns([8.2, 1.2], vertical_alignment="center")
                        r1.markdown(f'<div class="fila-tabla"><span><b>{f["lugar"]}</b></span><span><b>{celda_txt(f["tmin_c"])} °C</b></span><span>{f["hora_tmin"]}</span>'
                                    f'<span>{f["horas_helada"]} h</span><span>{pill_nivel(f["nivel"])}</span></div>', unsafe_allow_html=True)
                        r2.button(t["mx_ver"], key=f"ver-{f['lugar']}", on_click=ir_lab, args=(f["lugar"],), width="stretch")
                    p1, p2, p3, p4 = st.columns([3.2, .7, 2.4, .7], vertical_alignment="center")
                    p1.caption(t["mx_mostrando"].format(a=len(vis[(pag - 1) * TAM: pag * TAM]), b=len(vis)))
                    p2.button("‹", key="mx-prev", disabled=pag <= 1, on_click=lambda: st.session_state.update({"mx-pag": pag - 1}), width="stretch")
                    p4.button("›", key="mx-next", disabled=pag >= npag, on_click=lambda: st.session_state.update({"mx-pag": pag + 1}), width="stretch")
                    p3.markdown('<div class="pag-n">' + " ".join(f'<span class="{"on" if k == pag else ""}">{k}</span>' for k in range(1, npag + 1)) + "</div>", unsafe_allow_html=True)
            with c_sup:
                tot = int(mins.size)
                ph, pp = round(100 * int((mins <= 0).sum()) / tot), round(100 * int(((mins > 0) & (mins <= 4)).sum()) / tot)
                pv = 100 - ph - pp
                with st.container(key="superficie"):
                    st.markdown(f'<div class="m-card-t" role="heading" aria-level="3">{t["mx_sup_t"]}</div>'
                                f'<div class="sb2" role="img" aria-label="{t["mx_sup_helada"].format(p=ph)}, {t["mx_sup_prec"].format(p=pp)}, {t["mx_sup_sin"].format(p=pv)}">'
                                f'<i class="rojo" style="width:{ph}%"></i><i class="ambar" style="width:{pp}%"></i><i class="verde" style="width:{pv}%"></i></div>'
                                f'<div class="sb2-ley"><span><i class="rojo"></i>{t["mx_sup_helada"].format(p=ph)}</span><span><i class="ambar"></i>{t["mx_sup_prec"].format(p=pp)}</span>'
                                f'<span><i class="verde"></i>{t["mx_sup_sin"].format(p=pv)}</span></div><p class="sb2-nota">{t["mx_sup_nota"]}</p>'
                                f'<div class="sb2-k"><div><small>{t["mx_min_area"]}</small><b>{celda_txt(float(mins.min()))} °C</b></div>'
                                f'<div><small>{t["mx_min_media"]}</small><b>{celda_txt(float(mins.mean()))} °C</b></div></div>', unsafe_allow_html=True)
            csv = "localidad,tmin_c,hora_minima,horas_bajo_0,nivel\n" + "\n".join(
                f'{f["lugar"]},{f["tmin_c"]},{f["hora_tmin"]},{f["horas_helada"]},{f["nivel"]}' for f in filas)
            with st.container(key="pie-res"):
                a1, a2, a3, a4 = st.columns([1.2, 1.2, 1, 1.3], vertical_alignment="center")
                a1.download_button(t["mx_exportar"], csv, f"shadonw_resumen_{noche_u}.csv", "text/csv", icon=":material/download:", width="stretch")
                with a2:
                    st.iframe(f'<body style="margin:0"><button onclick="parent.print()" style="width:100%;height:40px;border:1px solid #C9DCE7;border-radius:10px;background:#fff;color:#16365C;'
                              f'font:700 14px Nunito,system-ui,sans-serif;cursor:pointer">&#128424;&#xFE0E; {t["mx_imprimir"]}</button></body>', height=44)
                a3.markdown(f'<a class="enlace-pie" href="#detalles-pronostico">{t["mx_fuentes"]}</a>', unsafe_allow_html=True)
                a4.markdown(f'<a class="enlace-pie" target="_blank" href="{estilo.AVISOS_SENAMHI}">{t["mx_oficiales"]} &#8599;</a>', unsafe_allow_html=True)

        # ---------------------------------------------------------- LABORATORIO
        if vista == 1:
            noche_u = cabecera(t["mx_lab_t"], t["mx_lab_sub"], actualizado=False)
            ks_n, filas, mins = panorama(noche_u)
            zona_t = (sal[ks_n, :, :, 1].reshape(len(ks_n), -1).min(axis=1) - 273.15)
            k_min = int(np.argmin(zona_t))
            tmin_zona = float(mins.min())
            n_helada = int((mins <= 0).sum())
            st.markdown('<div class="m-kpis2 lab" role="group">'
                        + kpi2(tarjetas.ico("termo", 36), t["mx_lk_area"], f"{celda_txt(tmin_zona)} °C", "blanco", t["mx_lk_area2"])
                        + kpi2(tarjetas.ico("reloj", 36), t["mx_lk_hora"], horas[ks_n[k_min]].strftime("%H:%M"), "blanco", t["mx_lk_hora2"])
                        + kpi2(tarjetas.ico("pin", 36), t["mx_lk_sup"], f"{n_helada * 9:,} km²".replace(",", " "), "blanco", t["mx_lk_sup2"])
                        + kpi2(tarjetas.ico("info", 36), t["mx_lk_res"], "27 km → 3 km", "blanco", t["mx_lk_res2"]) + "</div>", unsafe_allow_html=True)
            e_lab = st.session_state.get("lab", {})
            pt = e_lab.get("pt")
            st.iframe(visor.pagina("lab", sal, gfs, horas, ks_n, est, lugares, hitos, textos.VISOR[idioma],
                                   inicial=min(max(e_lab.get("hora", k_min), 0), len(ks_n) - 1),
                                   punto=dict(lat=pt[0], lon=pt[1], nombre=pt[2]) if pt else None, idx_noche=ks_n, puente="clic-mapa",
                                   vista=e_lab.get("vista"), capa=e_lab.get("capa")))
            puente("clic-mapa")
            izq, der = st.columns([0.9, 1.4], gap="medium")
            with izq:
                with st.container(key="mapeo"):
                    st.markdown(f'<div class="m-card-t fila-t" role="heading" aria-level="3"><span>{t["mx_mapeo"]}</span><span class="chip-s">{tarjetas.ico("info", 16)} {t["mx_sync"]}</span></div>', unsafe_allow_html=True)
                    if not pt:
                        st.markdown(f'<p class="mapeo-vacio">{t["mx_mapeo_vacio"]}</p>', unsafe_allow_html=True)
                    else:
                        ci, cj = celda(est, pt[0], pt[1])
                        cerca_n = min(lugares, key=lambda q_: geo.distancia_km(pt[0], pt[1], q_["lat"], q_["lon"]))["nombre"]
                        elegido = st.selectbox(t["mx_tu_pueblo"], nombres, index=nombres.index(cerca_n), key=f"lugar-mallas-{round(pt[0], 4)}-{round(pt[1], 4)}")
                        if elegido == cerca_n:
                            ci_, cj_, etiqueta = ci, cj, (pt[2] or elegido)
                        else:
                            ci_, cj_, etiqueta = por_nombre[elegido]["i"], por_nombre[elegido]["j"], elegido
                        lat_c, lon_c = float(est["lat"][ci_, cj_]), float(est["lon"][ci_, cj_])
                        k = ks_n[int(sal[ks_n, ci_, cj_, 1].argmin())]
                        gi, gj = celda_gfs(est, lat_c, lon_c)
                        a_ = round(float(sal[k, ci_, cj_, 1]) - 273.15, 1)
                        b_ = round(float(gfs[k, gi, gj, 1]) - 273.15, 1)
                        st.markdown(f'<div class="dato-malla">{t["mallas_resumen"].format(lugar=etiqueta, i=ci_, j=cj_, a=a_, gi=gi, gj=gj, b=b_, d=round(a_ - b_, 1))}</div>', unsafe_allow_html=True)
                        st.write(t["mallas_texto"].format(lugar=etiqueta, h=f"{horas[k]:%H:%M}"))
                        st.markdown(mallas.pareja(gfs[k, ..., 1] - 273.15, sal[k, ..., 1] - 273.15, (gi, gj), (ci_, cj_), t), unsafe_allow_html=True)
            with der:
                g1, g2 = st.columns([1.15, 1], gap="medium")
                filas_r = []
                for f_ in filas[:6]:
                    l_ = por_nombre[f_["lugar"]]
                    gi_, gj_ = celda_gfs(est, l_["lat"], l_["lon"])
                    g_ = gfs[ks_n, gi_, gj_, 1] - 273.15
                    m_ = sal[ks_n, l_["i"], l_["j"], 1] - 273.15
                    filas_r.append((l_["nombre"], float(g_.min()), float(g_.max()), float(m_.min()), float(m_.max())))
                g1.markdown(f'<div class="c-card lab-g"><h3>{t["mu_cmp_res_t"]}</h3>{graficas.comparar_resoluciones(filas_r, t)}</div>', unsafe_allow_html=True)
                g2.markdown(f'<div class="c-card met"><h3>{t["mx_met_t"]}</h3><ul>' + "".join(f"<li>{x}</li>" for x in (
                    t["mx_met1"], t["mx_met2"].format(n=FICHA.get("redes", "–")), t["mx_met3"], t["mx_met4"], t["mx_met5"], t["mx_met6"])) + "</ul></div>", unsafe_allow_html=True)
                pasos = [(1, t["mu_s1"], t["mu_s1d"]), (2, t["mu_s2"], t["mu_s2d"]), (3, t["mu_s4"], t["mu_s4d"])]
                ficha_txt = (f'<b>{t["mu_ficha"]}</b><br>{t["mu_f_ent"]}: 3 h × 17×13 × 4 | {t["mu_f_sal"]}: 70×35 × 4 | {t["mu_f_res"]}: 27 km → 3 km | '
                             f'{t["mu_f_mod"]}: {t["mu_f_redes"].format(n=FICHA.get("redes", "–"))} | {t["mu_f_par"]}: {FICHA.get("parametros_por_red", 0) / 1e6:.2f} M | '
                             f'{t["mu_f_blo"]}: {FICHA.get("bloques", "–")} ({t["mu_f_ancho"]} {FICHA.get("ancho", "–")})')
                st.markdown(f'<div class="c-card" id="modelo-ia"><h3>{t["mx_como_t"]}</h3><div class="pasos4 pasos3">' + "".join(
                    f'<div class="paso"><span>{n}</span><b>{a2}</b>{d2}</div>' for n, a2, d2 in pasos) +
                    f'</div><div class="ficha-linea">{ficha_txt}<br>{t["mu_nota_tec"]}</div></div>', unsafe_allow_html=True)

        # ---------------------------------------------------------- CENTRO DE AVISOS
        if vista == 2:
            noche_u = cabecera(t["mx_av_t"], t["mx_av_sub"], con_periodo=False)
            ks_n, filas, mins = panorama(noche_u)
            prior = prioritarias(filas)
            if not prior:
                st.info(t["mx_sin_prio"])
            else:
                nom_prio = [f["lugar"] for f in prior]
                por_f = {f["lugar"]: f for f in prior}
                hist = leer_hist()
                avisados = {n for h in hist if h["noche"] == str(noche_u) for n in h["lugares"]}
                if st.session_state.get("av-sel") not in nom_prio:
                    st.session_state["av-sel"] = nom_prio[0]
                # el botón de canal avisó (desde el recuadro del mensaje): se anota en el historial
                canal = st.session_state.pop("registrar", None)
                if canal:
                    hist.append(dict(cuando=datetime.now().isoformat(timespec="minutes"), noche=str(noche_u), canal=canal, lugares=[st.session_state["av-sel"]]))
                    guardar_hist(hist)
                    avisados.add(st.session_state["av-sel"])
                n_av = len(avisados & set(nom_prio))
                st.markdown('<div class="m-kpis2 av" role="group">'
                            + kpi2(tarjetas.ico("copo", 40), t["mx_a_prior"], str(len(prior)), "rojo")
                            + kpi2(tarjetas.ico("doc", 40), t["mx_a_reg"], str(n_av), "azul")
                            + kpi2(tarjetas.ico("reloj", 40), t["mx_a_pend"], str(len(prior) - n_av), "ambar")
                            + kpi2(tarjetas.ico("pin", 40), t["mx_a_sel"], st.session_state["av-sel"], "verde") + "</div>", unsafe_allow_html=True)
                st.markdown(f'<div class="pasos-av" aria-hidden="true"><span class="on"><i>1</i>{t["mx_paso1"]}</span><hr><span><i>2</i>{t["mx_paso2"]}</span><hr><span><i>3</i>{t["mx_paso3"]}</span></div>', unsafe_allow_html=True)
                c1, c2, c3 = st.columns([1.05, 1.25, 1.0], gap="medium")
                # ---- 1. lista
                with c1:
                    with st.container(key="av-lista"):
                        st.markdown(f'<div class="m-card-t" role="heading" aria-level="3">{t["mx_prio_t"]}</div>', unsafe_allow_html=True)
                        f1_, f2_ = st.columns([1, 1.5], vertical_alignment="center")
                        qa = f1_.text_input(t["mx_buscar"], key=f"av-q-{idioma}", placeholder=t["mx_buscar"], label_visibility="collapsed", icon=":material/search:")
                        pend = [n for n in nom_prio if n not in avisados]
                        filt = f2_.segmented_control(t["mx_prio_t"], ["todas", "pend"], default="todas", key=f"av-f-{idioma}", label_visibility="collapsed",
                                                     format_func={"todas": t["mx_a_todas"].format(n=len(nom_prio)), "pend": t["mx_a_pendientes"].format(n=len(pend))}.get) or "todas"
                        opciones = [n for n in nom_prio if (filt == "todas" or n not in avisados) and qa.strip().lower() in n.lower()]
                        if opciones and st.session_state["av-sel"] not in opciones:
                            st.session_state["av-sel"] = opciones[0]

                        def fmt_item(n):
                            f = por_f[n]
                            est_t = t["mx_helada_prev"] if f["nivel"] == "rojo" else t["mx_precaucion"]
                            badge = f":green-badge[{t['mx_registrado']}]" if n in avisados else f":orange-badge[{t['mx_pendiente']}]"
                            return f"**{n}** · {celda_txt(f['tmin_c'])} °C  \n{est_t} {periodo_txt(f)}  {badge}"
                        if opciones:
                            st.radio(t["mx_prio_t"], opciones, key="av-sel", format_func=fmt_item, label_visibility="collapsed")
                        sel = st.session_state["av-sel"]
                        st.button(t["mx_ver_lab"], icon=":material/science:", key="av-lab", on_click=ir_lab, args=(sel,), width="stretch")
                    with st.container(key="av-mapa"):
                        st.markdown(f'<div class="m-card-t fila-t" role="heading" aria-level="3"><span>{t["mx_ubic_t"]}</span><span class="chip-s">{t["mx_ilustrativo"]}</span></div>', unsafe_allow_html=True)
                        st.iframe(visor.pagina("mapa", sal, gfs, horas, ks_n, est, lugares, hitos, textos.VISOR[idioma], inicial=0,
                                               punto=dict(lat=0, lon=0, nombre=sel), idx_noche=ks_n, puente="clic-mapa", pines=nom_prio, muni=2))
                        puente("clic-mapa")
                f = por_f[sel]
                # ---- 2. preparar aviso
                with c2:
                    with st.container(key="av-prep"):
                        st.markdown(f'<div class="m-card-t fila-t" role="heading" aria-level="3"><span>{t["mx_prep_t"].format(lugar=sel)}</span><span class="chip-ambar">{t["mx_borrador"]}</span></div>', unsafe_allow_html=True)
                        titulo_nv = t["mx_helada_prev"] if f["nivel"] == "rojo" else t["mx_precaucion"]
                        st.markdown(f'<div class="caja-nv {f["nivel"]}"><span class="ci">{tarjetas.ico("copo" if f["nivel"] == "rojo" else "alerta", 40)}</span><b class="cn">{titulo_nv}</b>'
                                    f'<div><small>{t["mx_min_est"]}</small><b>{celda_txt(f["tmin_c"])} °C</b></div><div><small>{t["mx_periodo_h"]}</small><b>{periodo_txt(f)}</b></div></div>', unsafe_allow_html=True)
                        dests = {"gen": t["mx_dest_gen"], "aut": t["mx_dest_aut"], "agro": t["mx_dest_agro"], "esc": t["mx_dest_esc"]}
                        dest = st.selectbox(t["mx_dest"], list(dests), format_func=dests.get, key=f"av-dest-{idioma}")
                        a_i, a_f = (f["ini_helada"], f["fin_helada"]) if f["nivel"] == "rojo" else (f["hora_inicio_riesgo"], f["hora_fin_riesgo"])
                        otras = [n for n in nom_prio if n != sel and por_f[n]["nivel"] == f["nivel"] and n not in avisados]
                        base = "\n".join([t["mx_msg_tit"].format(lugar=sel.upper()),
                                          t["mx_msg_" + ("rojo" if f["nivel"] == "rojo" else "ambar")].format(a=a_i, b=a_f),
                                          t["mx_msg_min"].format(t=celda_txt(f["tmin_c"]), h=f["hora_tmin"]), "", t["mx_msg_" + dest]]
                                         + ([t["mx_msg_otras"].format(lista=", ".join(otras[:4]))] if otras else []) + ["", t["mx_msg_pie"]])
                        st.text_area(t["mx_msg"], base, height=290, key=f"av-msg-{sel}-{dest}-{idioma}-{abs(hash(base))}")
                        st.iframe(f'''<body style="margin:0"><div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px" id="g">
<button data-c="wa">&#9993;&#xFE0E; {t["mx_b_wa"]}</button><button data-c="sms">&#128172;&#xFE0E; {t["mx_b_sms"]}</button><button data-c="radio">&#128226;&#xFE0E; {t["mx_b_radio"]}</button><button data-c="alt">&#128266;&#xFE0E; {t["mx_b_alt"]}</button></div>
<style>@media(max-width:560px){{#g{{grid-template-columns:repeat(2,1fr)!important}}}}button{{height:42px;border:1px solid #C9DCE7;border-radius:12px;background:#fff;color:#16365C;font:700 11.5px Nunito,system-ui,sans-serif;cursor:pointer;white-space:nowrap;padding:0 4px}}button:hover{{background:#EEF5FA}}</style>
<script>const P=window.parent;
function aj(){{try{{window.frameElement.style.height=(document.getElementById("g").offsetHeight+4)+"px";}}catch(e){{}}}} aj(); addEventListener("resize",aj);
function texto(){{const a=P.document.querySelector('[class*="st-key-av-msg"] textarea');return a?a.value:"";}}
function enviar(v){{try{{const el=P.document.querySelector(".st-key-clic-mapa input");const set=Object.getOwnPropertyDescriptor(P.HTMLInputElement.prototype,"value").set;
el.focus();set.call(el,v+"|"+Date.now());el.dispatchEvent(new P.Event("input",{{bubbles:true}}));el.dispatchEvent(new P.KeyboardEvent("keydown",{{key:"Enter",code:"Enter",keyCode:13,which:13,bubbles:true}}));el.blur();}}catch(e){{}}}}
document.querySelectorAll("button").forEach(b=>b.onclick=()=>{{const c=b.dataset.c,x=encodeURIComponent(texto());
 if(c==="wa")window.open("https://wa.me/?text="+x,"_blank"); if(c==="sms")window.open("sms:?&body="+x,"_blank");
 if((c==="radio"||c==="alt")&&navigator.clipboard){{navigator.clipboard.writeText(texto()).catch(()=>{{}});}}
 enviar("R|"+c);}});</script></body>''', height=48)
                        st.markdown(f'<p class="nota-app">{tarjetas.ico("info", 18)} {t["mx_nota_app"]}</p>', unsafe_allow_html=True)
                # ---- 3. historial y seguimiento
                with c3:
                    with st.container(key="av-hist"):
                        st.markdown(f'<div class="m-card-t" role="heading" aria-level="3">{t["mx_hist_t"]}</div><p class="m-sub-s">{t["mx_hist_sub"]}</p>', unsafe_allow_html=True)
                        reg = list(reversed(hist))
                        if reg:
                            TAMH = 5
                            nph = max(1, -(-len(reg) // TAMH))
                            ph_ = min(max(st.session_state.get("mx-hpag", 1), 1), nph)

                            def cuando_h(h):
                                f_, hh = h["cuando"].split("T")
                                return hh if f_ == datetime.now().date().isoformat() else f'{int(f_[8:10])}/{int(f_[5:7])} {hh}'
                            filas_h = "".join(
                                f'<tr><td>{cuando_h(h)}</td><td>{", ".join(h["lugares"])}</td><td>{t[CANALES.get(h["canal"], "mx_c_wa")]}</td>'
                                f'<td>{t["mx_e_registrado"] if h["canal"] == "radio" else t["mx_e_abierto"]}</td><td class="n">{t["mx_emisor"]}</td></tr>'
                                for h in reg[(ph_ - 1) * TAMH: ph_ * TAMH])
                            st.markdown(f'<div class="desliza-tabla"><table class="tabla-sencilla tabla-hist"><thead><tr><th>{t["mx_h_hora"]}</th><th>{t["mx_h_loc"]}</th><th>{t["mx_h_canal"]}</th>'
                                        f'<th>{t["mx_h_estado"]}</th><th>{t["mx_h_emisor"]}</th></tr></thead><tbody>{filas_h}</tbody></table></div>', unsafe_allow_html=True)
                            q1, q2, q3 = st.columns([.6, 2, .6], vertical_alignment="center")
                            q1.button("‹", key="h-prev", disabled=ph_ <= 1, on_click=lambda: st.session_state.update({"mx-hpag": ph_ - 1}), width="stretch")
                            q2.markdown('<div class="pag-n">' + " ".join(f'<span class="{"on" if k == ph_ else ""}">{k}</span>' for k in range(1, nph + 1)) + "</div>", unsafe_allow_html=True)
                            q3.button("›", key="h-next", disabled=ph_ >= nph, on_click=lambda: st.session_state.update({"mx-hpag": ph_ + 1}), width="stretch")
                        else:
                            st.caption(t["mx_sin_hist"])
                        csvh = "cuando,noche,canal,lugares\n" + "\n".join(f'{h["cuando"]},{h["noche"]},{h["canal"]},"{"; ".join(h["lugares"])}"' for h in hist)
                        st.download_button(t["mx_exp_hist"], csvh, "historial_avisos.csv", "text/csv", icon=":material/download:", width="stretch")
                    st.markdown(seguimiento(prior, noche_u, "hoy", f'<p class="enlace-sen"><a target="_blank" href="{estilo.AVISOS_SENAMHI}">{t["mx_consultar"]} &#8599;</a></p>'), unsafe_allow_html=True)
