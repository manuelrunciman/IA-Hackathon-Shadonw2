"""shadonw · Tarjetas y gráficas de la vista Ciudadano (HTML y SVG propios: ligeros para celulares de gama baja).

Solo dibujan lo que reciben. Los colores son los del semáforo de toda la página.
"""
import math
from html import escape

COL = {"rojo": "#D9546E", "ambar": "#E7A92F", "verde": "#3FAE7A"}
TINTA, SUAVE, GUIA = "#16365C", "#5B7585", "#DCE8F0"

_I = {
    "copo": '<path d="M12 2v20M4.2 7l15.6 10M4.2 17L19.8 7"/><path d="M9.5 3.8 12 6l2.5-2.2M9.5 20.2 12 18l2.5 2.2M3 9.4l3.2.6-.4 3.2M21 14.6l-3.2-.6.4-3.2M3 14.6l3.2-.6-.4-3.2M21 9.4l-3.2.6.4 3.2"/>',
    "termo": '<path d="M14 14.8V4.5a2.5 2.5 0 0 0-5 0v10.3a4.5 4.5 0 1 0 5 0z"/><path d="M11.5 9v7"/>',
    "reloj": '<circle cx="12" cy="12" r="9"/><path d="M12 6.5V12l3.8 2.2"/>',
    "luna": '<path d="M20.5 14.5A8.5 8.5 0 1 1 9.5 3.5a7 7 0 0 0 11 11z"/>',
    "sol": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/>',
    "solnube": '<circle cx="9" cy="9" r="3.3"/><path d="M9 2.5v1.5M2.5 9H4M4.6 4.6l1 1M13.4 4.6l-1 1"/><path d="M8 20h9a3.5 3.5 0 0 0 .4-7 5 5 0 0 0-9.4 1.3A3 3 0 0 0 8 20z"/>',
    "brote": '<path d="M7 21h10M12 21v-9"/><path d="M12 12c0-4 2.5-6.5 7-6.5 0 4-2.5 6.5-7 6.5zM12 14.5C12 11 9.7 8.8 5 8.8c0 3.6 2.3 5.7 7 5.7z"/>',
    "vaca": '<path d="M4.5 8.5C2.6 8.5 1.8 7 2 5c2 0 3 1 3.2 2.6M19.5 8.5C21.4 8.5 22.2 7 22 5c-2 0-3 1-3.2 2.6"/><path d="M5.2 7.6h13.6v6.4a5 5 0 0 1-5 5h-3.6a5 5 0 0 1-5-5z"/><path d="M9 16.6h6"/><circle cx="9.3" cy="12" r=".9" fill="currentColor"/><circle cx="14.7" cy="12" r=".9" fill="currentColor"/>',
    "doc": '<path d="M14 2.5H7a2 2 0 0 0-2 2v15a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 2.5V8h5M8.5 13h7M8.5 17h7"/>',
    "ojo": '<path d="M2 12s3.7-7 10-7 10 7 10 7-3.7 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.2"/>',
    "alerta": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9.5v4.5M12 17.5v.2"/>',
    "visto": '<circle cx="12" cy="12" r="9"/><path d="m7.8 12.4 2.8 2.8 5.6-6"/>',
    "no": '<circle cx="12" cy="12" r="9"/><path d="M5.6 5.6l12.8 12.8"/>',
    "compartir": '<circle cx="18" cy="5" r="2.7"/><circle cx="6" cy="12" r="2.7"/><circle cx="18" cy="19" r="2.7"/><path d="m8.4 10.7 7.2-4.2M8.4 13.3l7.2 4.2"/>',
    "enlace": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "gota": '<path d="M12 3C8 8.5 5.5 11.5 5.5 15a6.5 6.5 0 0 0 13 0C18.5 11.5 16 8.5 12 3z"/><path d="M9 15.5a3 3 0 0 0 2.4 2.7"/>',
    "viento": '<path d="M3 8h10a3 3 0 1 0-3-3M3 12h15a3 3 0 1 1-3 3M3 16h7a2.5 2.5 0 1 1-2.5 2.5"/>',
    "pin": '<path d="M12 21s-7-5.7-7-11a7 7 0 0 1 14 0c0 5.3-7 11-7 11z"/><circle cx="12" cy="10" r="2.6"/>',
}


def ico(nombre, tam=24, color="currentColor", grosor=1.9):
    return (f'<svg class="ic" width="{tam}" height="{tam}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{grosor}" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_I[nombre]}</svg>')


def _n(v):
    return str(v).replace('-', '−').replace('.', ',')


ICONO_NIVEL = {"rojo": "copo", "ambar": "solnube", "verde": "sol"}


def rango_bajo(valores, horas, nivel):
    """(primera, última) hora en que la temperatura está en el umbral del nivel; None si no baja de 4 °C."""
    if nivel == "verde":
        return None
    umbral = 0.0 if nivel == "rojo" else 4.0
    ok = [h for v, h in zip(valores, horas) if round(v, 1) <= umbral]
    return (ok[0], ok[-1]) if ok else None


# ------------------------------------------------------------------ tarjeta principal
def tarjeta_helada(r, t, pregunta, rango, titulo=None):
    """Tarjeta grande: ¿habrá helada?, mínima prevista y entre qué horas."""
    n = r["nivel"]
    tmin = _n(r["tmin_c"])
    if rango:
        a, b = rango
        der = f'<b>{t["entre"].format(a=a, b=b)}</b><p>{t["mas_frio_cerca"].format(h=r["hora_tmin"])}</p>'
    else:
        der = f'<b>{t["sin_horas"]}</b><p>{t["mas_frio_cerca"].format(h=r["hora_tmin"])}</p>'
    cabeza = f'<h2>{escape(titulo)}</h2>' if titulo else f'<h2>{pregunta}</h2>'
    return (f'<div class="c-helada n-{n}" role="group" aria-label="{escape(r["lugar"])}: {t["b_" + n]}, {tmin} °C">'
            f'<div class="ch-izq"><span class="ch-ico">{ico(ICONO_NIVEL[n], 38)}</span><div>{cabeza}'
            f'<span class="insignia">{t["b_" + n]}</span><p>{t["s_" + n].format(t=tmin)}</p></div></div>'
            f'<div class="ch-med">{ico("termo", 40)}<div><small>{t["minima_prevista"]}</small><b>{tmin} °C</b></div></div>'
            f'<div class="ch-der">{ico("reloj", 38)}<div>{der}</div></div></div>')


def datos_lugar(r, t):
    return (f'<p class="c-datos">{t["dato_humedad"]}: <b>{r["humedad_pct"]} %</b> · {t["dato_viento"]}: <b>{r["viento_max_kmh"]} km/h</b> · '
            f'{t["dato_altura"]}: <b>{r["altitud_m"]} {t["dato_unidad"]}</b></p>')


# ------------------------------------------------------------------ qué puedes hacer
def acciones(r, t):
    n = r["nivel"]
    senamhi = ("doc", "morado", t["a_senamhi"], t["a_senamhi_d"])
    if n == "rojo":
        cuadros = [("brote", "verde", t["a_cultivos"], t["a_cultivos_d"]), ("vaca", "azul", t["a_crias"], t["a_crias_d"]), senamhi]
    elif n == "ambar":
        cuadros = [("ojo", "verde", t["a_vigila"], t["a_vigila_d"]), ("vaca", "azul", t["a_crias_frio"], t["a_crias_frio_d"]), senamhi]
    else:
        cuadros = [("visto", "verde", t["a_nada"], t["a_nada_d"]), senamhi]
    return ('<div class="c-card"><h3>' + t["que_puedes"] + '</h3><div class="c-acciones">'
            + "".join(f'<div class="acc {c}"><span class="acc-ico">{ico(i, 30)}</span><div><b>{a}</b><p>{d}</p></div></div>' for i, c, a, d in cuadros)
            + f'</div><p class="c-aviso">{ico("info", 20)}<span>{t["a_nota"]}</span></p></div>')


# ------------------------------------------------------------------ próximas noches
def proximas(dias, t):
    """dias: [(etiqueta, fecha_texto, tmin, nivel)]."""
    cuadros = ""
    for et, fecha, tmin, n in dias:
        cuadros += (f'<div class="pn n-{n}"><span class="pn-ico">{ico(ICONO_NIVEL[n], 34)}</span><div><b>{escape(et)}</b><small>{escape(fecha)}</small>'
                    f'<strong>{_n(tmin)} °C</strong><span class="insignia">{t["b_" + n]}</span></div></div>')
    return f'<div class="c-card"><h3>{t["proximas"]}</h3><div class="c-proximas">{cuadros}</div></div>'


# ------------------------------------------------------------------ gráfica de la noche
def _curva(pts):
    """Camino suave que pasa por todos los puntos (Catmull-Rom con tensión baja: no se pasa de los valores)."""
    if len(pts) < 3:
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for k in range(len(pts) - 1):
        p0, p1, p2, p3 = pts[max(k - 1, 0)], pts[k], pts[k + 1], pts[min(k + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def _marcas(lo, hi, n=6):
    r = (hi - lo) or 1
    paso = next(k * m for m in (0.1, 1, 10, 100) for k in (1, 2, 5) if r / (k * m) <= n)
    v, out = int(lo // paso) * paso, []
    while v <= hi + 1e-9:
        if v >= lo - 1e-9:
            out.append(round(v, 6))
        v += paso
    return out


def _tx(x, y, s, ancla="middle", tam=14, color=SUAVE, peso=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam}" fill="{color}" font-weight="{peso}" text-anchor="{ancla}" {extra}>{escape(str(s))}</text>'


_COLORES_SERIE = ["#17608F", "#8E5BD9"]


def grafica(horas, series, unidad, titulo, t, ahora=None, umbral=True, subtitulo="", variable="tmin"):
    """horas: ['18:00', ...]. series: [(nombre, valores)]. Una serie lleva relleno y la franja de helada; dos, líneas.

    umbral: dibuja la línea de 0 °C (solo para temperatura)."""
    n = len(horas)
    W, H, L, R, T, B = 760, 330, 52, 16, 50, 44
    todos = [v for _, vs in series for v in vs]
    lo, hi = min(todos), max(todos)
    if umbral:
        lo, hi = min(lo, 0) - 1.5, max(hi, 0) + 1.5
    else:
        pad = (hi - lo) * .12 or 1
        lo = max(0, lo - pad) if lo >= 0 else lo - pad
        hi = hi + pad
    ancho, alto = W - L - R, H - T - B
    x = lambda k: L + k * ancho / max(n - 1, 1)
    y = lambda v: T + (hi - v) * alto / (hi - lo)
    c = ('<defs><linearGradient id="rel" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8CC4EA" stop-opacity=".55"/>'
         '<stop offset="1" stop-color="#8CC4EA" stop-opacity=".08"/></linearGradient></defs>')
    for v in _marcas(lo, hi, 6):
        c += (f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GUIA}"/>'
              + _tx(L - 10, y(v) + 5, str(v).replace(".0", "").replace("-", "−"), "end", 14))
    c += _tx(L - 10, T - 14, unidad, "end", 14, TINTA, 700)
    for k in range(n):
        if k % 2 == 0:
            c += f'<line x1="{x(k):.1f}" x2="{x(k):.1f}" y1="{T}" y2="{T + alto}" stroke="{GUIA}"/>' + _tx(x(k), H - 14, horas[k], "middle", 14, TINTA)
    # iconos arriba: temperatura = luna/sol; humedad = gota (más llena cuanto más húmedo); viento = ráfaga
    vs0 = series[0][1]
    for k in range(n):
        if k % 2 == 0:
            h = int(horas[k][:2])
            if variable == "hum":
                ic_, col_ = "gota", "#3D7391"
            elif variable == "viento":
                ic_, col_ = "viento", "#3D7391"
            else:
                ic_, col_ = ("sol" if 7 <= h < 17 else "luna"), ("#E7A92F" if 7 <= h < 17 else "#7C9CCB")
            c += f'<g transform="translate({x(k) - 10:.1f} {T - 38})" color="{col_}">{ico(ic_, 20, grosor=2.2)}</g>'
    if len(series) == 1:
        vs = series[0][1]
        pts = [(x(k), y(v)) for k, v in enumerate(vs)]
        base = T + alto
        trazo = _curva(pts)
        c += f'<path d="{trazo} L{x(n - 1):.1f},{base} L{x(0):.1f},{base} Z" fill="url(#rel)"/>'
        if umbral:
            bajo = [k for k, v in enumerate(vs) if round(v, 1) <= 0]
            if bajo:                                        # franja rosada entre la primera y la última hora bajo 0 °C
                a, b = x(max(bajo[0] - .5, 0)), x(min(bajo[-1] + .5, n - 1))
                c += f'<rect x="{a:.1f}" y="{y(0):.1f}" width="{b - a:.1f}" height="{base - y(0):.1f}" fill="{COL["rojo"]}" fill-opacity=".16"/>'
        c += f'<path d="{trazo}" fill="none" stroke="{_COLORES_SERIE[0]}" stroke-width="3.2" stroke-linecap="round"/>'
    else:
        for s, (nombre, vs) in enumerate(series):
            pts = [(x(k), y(v)) for k, v in enumerate(vs)]
            extra = 'stroke-dasharray="7 6"' if s else ""
            c += f'<path d="{_curva(pts)}" fill="none" stroke="{_COLORES_SERIE[s]}" stroke-width="3" stroke-linecap="round" {extra}/>'
    if umbral:
        c += (f'<line x1="{L}" x2="{W - R}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{COL["rojo"]}" stroke-width="2" stroke-dasharray="7 6"/>'
              + _tx(W - R - 4, y(0) - 8, t["g_umbral"], "end", 13, COL["rojo"], 700, 'paint-order="stroke" stroke="#fff" stroke-width="4"'))
    c += f'<line x1="{L}" x2="{W - R}" y1="{T + alto}" y2="{T + alto}" stroke="#9FB6C4"/><line x1="{L}" x2="{L}" y1="{T}" y2="{T + alto}" stroke="#9FB6C4"/>'
    if ahora is not None:
        c += (f'<line x1="{x(ahora):.1f}" x2="{x(ahora):.1f}" y1="{T}" y2="{T + alto}" stroke="{TINTA}" stroke-width="2" stroke-dasharray="3 5"/>'
              + _tx(x(ahora), T + 14, t["g_ahora"], "middle", 13, TINTA, 800, 'paint-order="stroke" stroke="#fff" stroke-width="4"'))
    for s, (nombre, vs) in enumerate(series):
        col = _COLORES_SERIE[s]
        for k, v in enumerate(vs):
            c += f'<circle cx="{x(k):.1f}" cy="{y(v):.1f}" r="{4.5 if k % 2 == 0 else 3.2}" fill="{col}" stroke="#fff" stroke-width="1.6"><title>{escape(nombre)} {horas[k]}: {v:.1f} {unidad}</title></circle>'
        k = min(range(n), key=lambda q: vs[q]) if umbral else max(range(n), key=lambda q: vs[q])
        etiqueta = f'{vs[k]:.1f}'.replace("-", "−").replace(".", ",") + (" °C" if umbral else f" {unidad}")
        bx = min(max(x(k), L + 44), W - R - 44)
        by = y(vs[k]) - 48
        if len(series) > 1:                     # la curva más fría lleva su cifra debajo; la otra, arriba
            otra = series[1 - s][1]
            by = y(vs[k]) + 16 if vs[k] <= otra[k] else y(vs[k]) - 48
        c += (f'<rect x="{bx - 40:.1f}" y="{by:.1f}" width="80" height="30" rx="9" fill="#fff" stroke="{col}" stroke-width="1.6"/>'
              + _tx(bx, by + 21, etiqueta, "middle", 15, TINTA, 800))
    leyenda = ""
    if len(series) > 1:
        leyenda = '<div class="c-ley">' + "".join(
            f'<span><svg width="44" height="12" viewBox="0 0 44 12"><path d="M1 6h42" stroke="{_COLORES_SERIE[s]}" stroke-width="3" {"stroke-dasharray=" + chr(34) + "7 6" + chr(34) if s else ""}/><circle cx="22" cy="6" r="4.5" fill="{_COLORES_SERIE[s]}"/></svg>{escape(nm)}</span>'
            for s, (nm, _) in enumerate(series)) + "</div>"
    voz = "; ".join(f'{nm}: ' + ", ".join(f"{h} {v:.1f}" for h, v in zip(horas, vs)) for nm, vs in series)
    svg = (f'<div class="desliza g-svg" tabindex="0" role="group" aria-label="{escape(titulo)}"><svg viewBox="0 0 {W} {H}" style="min-width:560px" width="100%" '
           f'role="img" aria-label="{escape(titulo + ". " + voz)}">{c}</svg></div>')
    return svg, leyenda


def tarjeta_grafica(titulo, subtitulo, cuerpo, ley="", pestanas=False):
    return (f'<div class="c-card c-graf"><div class="cg-cab"><div><h3>{escape(titulo)}</h3><p class="c-sub">{escape(subtitulo)}</p></div>{ley}</div>{cuerpo}</div>')


# ------------------------------------------------------------------ comparar
def tarjeta_cmp(r, rango, t):
    n = r["nivel"]
    icono_n = {"rojo": "copo", "ambar": "alerta", "verde": "sol"}[n]
    tmin = _n(r["tmin_c"])
    if rango:
        bajo = f'<div class="cm-fila">{ico("reloj", 30)}<div><small>{t["bajo_cero"]}</small><b>{rango[0]} – {rango[1]}</b></div></div>'
    else:
        bajo = f'<div class="cm-fila">{ico("no", 30)}<div><b>{t["sin_bajo_cero"]}</b></div></div>'
    return (f'<div class="c-cmp n-{n}"><div class="cm-izq"><span class="cm-ico">{ico(icono_n, 46, grosor=1.8)}</span><span class="insignia">{t["b_" + n]}</span>'
            f'<h3>{escape(r["lugar"])}</h3><small>{t["minima_prevista"]}</small><b class="cm-t">{tmin} °C</b></div>'
            f'<div class="cm-der"><div class="cm-fila">{ico("reloj", 30)}<div><small>{t["mas_frio_dos"]}</small><b>{r["hora_tmin"]}</b></div></div>{bajo}</div></div>')


def banner_cmp(a, b, t):
    d = round(a["tmin_c"] - b["tmin_c"], 1)
    if not d:
        txt = t["cmp_igual"].format(a=a["lugar"], b=b["lugar"])
    else:
        frio, otro = (a, b) if d < 0 else (b, a)
        txt = t["cmp_dif"].format(a=frio["lugar"], d=str(abs(d)).replace(".", ","), b=otro["lugar"])
    return f'<div class="c-banner">{ico("compartir", 34) if False else ""}<svg class="ic" width="34" height="34" viewBox="0 0 24 24" fill="#17608F" aria-hidden="true"><rect x="3" y="12" width="4.5" height="9" rx="1.2"/><rect x="9.8" y="4" width="4.5" height="17" rx="1.2"/><rect x="16.6" y="9" width="4.5" height="12" rx="1.2"/></svg><span>{txt}</span></div>'


def acciones_cmp(a, b, t):
    def cuadro(r):
        n = r["nivel"]
        i, c, tx = {"rojo": ("brote", "verde", t["cmp_a_helada"]), "ambar": ("ojo", "azul", t["cmp_a_vigila"]),
                    "verde": ("visto", "verde", t["cmp_a_ok"])}[n]
        return f'<div class="acc {c}"><span class="acc-ico">{ico(i, 32)}</span><div><b>{t["en_lugar"].format(lugar=escape(r["lugar"]))}</b><p>{tx}</p></div></div>'
    return (f'<div class="c-card"><h3>{t["que_puedes"]}</h3><div class="c-acciones dos">{cuadro(a)}{cuadro(b)}</div>'
            f'<p class="c-aviso">{ico("info", 20)}<span>{t["cmp_nota"]}</span></p></div>')


def serie_hora(variable, c, temps, t):
    if variable == "tmin":
        return temps, "°C", t["temp_tab"], t["temp_durante"], True
    if variable == "hum":
        return [float(x) for x in c[:, 0]], "%", t["hum_rel"], t["hum_durante"], False
    if variable == "viento":
        valores = [math.hypot(float(u), float(v)) * 3.6 for u, v in zip(c[:, 2], c[:, 3])]
        return valores, "km/h", t["viento"], t["viento_durante"], False
    raise ValueError(f"Variable de gráfica no reconocida: {variable}")
