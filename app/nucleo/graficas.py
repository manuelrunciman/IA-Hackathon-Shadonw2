"""shadonw · Gráficas del panel de municipio (SVG propio, sin librerías: ligeras para el navegador).

Solo dibujan lo que reciben; no calculan pronóstico. Colores y umbrales iguales al semáforo de toda la página.
"""
from html import escape

COL = {"rojo": "#CF7187", "ambar": "#E7B94F", "verde": "#7CB9A4"}
TINTA, SUAVE, GUIA = "#2B4250", "#5B7585", "#E3EEF4"
UMBRAL_ROJO, UMBRAL_AMBAR = 0.0, 4.0


def _nivel(v):
    return "rojo" if v <= UMBRAL_ROJO else "ambar" if v <= UMBRAL_AMBAR else "verde"


def _marcas(lo, hi, n=5):
    """Marcas redondas para un eje: pasos de 1, 2, 5, 10, 20, 50... que dejen unas n marcas."""
    r = (hi - lo) or 1
    paso = next(k * m for m in (0.1, 1, 10, 100, 1000) for k in (1, 2, 5) if r / (k * m) <= n)
    v = int(lo // paso) * paso
    out = []
    while v <= hi + 1e-9:
        if v >= lo - 1e-9:
            out.append(round(v, 6))
        v += paso
    return out


def _num(v, d=1):
    return f"{v:.{d}f}".rstrip("0").rstrip(".") if d else f"{v:.0f}"


def _svg(ancho, alto, cuerpo, etiqueta, minimo=480):
    return (f'<div class="desliza g-svg" tabindex="0" role="group" aria-label="{escape(etiqueta)}">'
            f'<svg viewBox="0 0 {ancho} {alto}" style="min-width:{minimo}px" width="100%" role="img" aria-label="{escape(etiqueta)}">{cuerpo}</svg></div>')


def _tx(x, y, s, ancla="start", tam=13, color=SUAVE, peso=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam}" fill="{color}" font-weight="{peso}" '
            f'text-anchor="{ancla}" {extra}>{escape(str(s))}</text>')


def _tarjeta(titulo, cuerpo, nota="", leyenda=""):
    return (f'<div class="g-card"><div class="g-t" role="heading" aria-level="3">{titulo}</div>{leyenda}{cuerpo}'
            + (f'<p class="g-n">{nota}</p>' if nota else "") + "</div>")


def _forma(cx, cy, nivel, r=7.5, extra=""):
    """Helada = rombo, frío = círculo, sin helada = triángulo: el estado no depende solo del color."""
    col = COL[nivel]
    if nivel == "rojo":
        return f'<polygon points="{cx:.1f},{cy - r - 2:.1f} {cx + r + 2:.1f},{cy:.1f} {cx:.1f},{cy + r + 2:.1f} {cx - r - 2:.1f},{cy:.1f}" fill="{col}" stroke="#fff" stroke-width="2.2" {extra}>'
    if nivel == "verde":
        return f'<polygon points="{cx:.1f},{cy - r - 1:.1f} {cx + r + 1.5:.1f},{cy + r:.1f} {cx - r - 1.5:.1f},{cy + r:.1f}" fill="{col}" stroke="#fff" stroke-width="2.2" {extra}>'
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#fff" stroke-width="2.2" {extra}>'


def _cierra(nivel):
    return "</polygon>" if nivel in ("rojo", "verde") else "</circle>"


def _leyenda(items):
    return '<div class="g-ley">' + "".join(
        f'<span><i style="background:{c}"></i>{escape(n)}</span>' for c, n in items) + "</div>"


def _voz(filas, t):
    return "; ".join(f'{f["lugar"]} {f["tmin_c"]} °C, {t[f["nivel"]]}' for f in filas)


# ------------------------------------------------------------------ ranking
def ranking(filas, t):
    """Barras horizontales: la mínima de la noche de cada pueblo, del más frío al menos frío."""
    fs = sorted(filas, key=lambda f: f["tmin_c"])
    W, L, R, T, Fh = 640, 150, 52, 30, 28
    H = T + Fh * len(fs) + 34
    lo = min(min(f["tmin_c"] for f in fs), 0) - 1
    hi = max(max(f["tmin_c"] for f in fs), 4) + 1
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    c = ""
    for v in _marcas(lo, hi):
        c += f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T - 6}" y2="{H - 34}" stroke="{GUIA}"/>' + _tx(x(v), H - 14, f"{_num(v)}°", "middle")
    for v, k, txt in ((UMBRAL_ROJO, "rojo", t["rojo"]), (UMBRAL_AMBAR, "ambar", t["ambar"])):
        c += (f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T - 8}" y2="{H - 34}" stroke="{COL[k]}" stroke-width="2" stroke-dasharray="5 4"/>'
              + _tx(x(v), T - 13, f"{_num(v)}° {txt}", "middle", 12, COL[k] if k == "rojo" else "#9A7420", 700))
    for n, f in enumerate(fs):
        y = T + n * Fh
        x0, x1 = x(lo), x(f["tmin_c"])
        c += (_tx(L - 10, y + Fh / 2 + 4.5, f["lugar"], "end", 13, TINTA, 600)
              + f'<rect x="{x0:.1f}" y="{y + 5}" width="{max(x1 - x0, 2):.1f}" height="{Fh - 10}" rx="5" fill="{COL[f["nivel"]]}"/>'
              + _tx(x1 + 8, y + Fh / 2 + 4.5, f'{f["tmin_c"]}°', "start", 13, TINTA, 700))
    c += f'<line x1="{L}" x2="{L}" y1="{T - 6}" y2="{H - 34}" stroke="#9FB6C4"/>'
    return _tarjeta(t["g_rank"], _svg(W, H, c, t["g_rank"] + ". " + _voz(fs, t)), t["g_rank_n"])


# ------------------------------------------------------------------ altura
def altura(filas, t):
    """Puntos: altura del pueblo (m) frente a su mínima. Franjas de helada, frío y sin helada, y la tendencia."""
    fs = [f for f in filas if f.get("altitud_m") is not None]
    W, H, L, R, T, B = 640, 340, 54, 18, 16, 46
    xs, ys = [f["altitud_m"] for f in fs], [f["tmin_c"] for f in fs]
    x0, x1 = (min(xs) // 250) * 250 - 250, (max(xs) // 250 + 1) * 250 + 250
    y0, y1 = min(min(ys), 0) - 1.5, max(max(ys), 4) + 1.5
    x = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    c = ""
    for a, b, k in ((y0, UMBRAL_ROJO, "rojo"), (UMBRAL_ROJO, UMBRAL_AMBAR, "ambar"), (UMBRAL_AMBAR, y1, "verde")):
        c += f'<rect x="{L}" y="{y(b):.1f}" width="{W - L - R}" height="{y(a) - y(b):.1f}" fill="{COL[k]}" fill-opacity=".16"/>'
    for v in _marcas(y0, y1):
        c += f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#fff" stroke-opacity=".9"/>' + _tx(L - 8, y(v) + 4.5, f"{_num(v)}°", "end")
    for v in _marcas(x0, x1, 6):
        c += _tx(x(v), H - B + 20, f"{v:,.0f}".replace(",", " "), "middle")
    c += _tx((L + W - R) / 2, H - 6, t["g_alt_x"], "middle", 13, TINTA, 600)
    pend = None
    if len(fs) >= 4 and max(xs) - min(xs) > 300:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        pend = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
        a0, a1 = min(xs), max(xs)
        c += (f'<line x1="{x(a0):.1f}" x2="{x(a1):.1f}" y1="{y(my + pend * (a0 - mx)):.1f}" y2="{y(my + pend * (a1 - mx)):.1f}" '
              f'stroke="{TINTA}" stroke-width="1.6" stroke-dasharray="6 5" stroke-opacity=".7"/>')
    marcados = {f["lugar"] for f in sorted(fs, key=lambda f: f["tmin_c"])[:4]} | {max(fs, key=lambda f: f["altitud_m"])["lugar"]}
    for f in fs:
        cx, cy = x(f["altitud_m"]), y(f["tmin_c"])
        c += _forma(cx, cy, f["nivel"]) + f'<title>{escape(f["lugar"])}: {f["tmin_c"]} °C, {f["altitud_m"]} m</title>' + _cierra(f["nivel"])
        if f["lugar"] in marcados:
            izq = cx > W - 110
            c += _tx(cx + (-11 if izq else 11), cy - 9, f["lugar"], "end" if izq else "start", 12, TINTA, 700, 'paint-order="stroke" stroke="#fff" stroke-width="3"')
    nota = t["g_alt_n"] + (" " + t["g_alt_pend"].format(p=_num(abs(pend) * 100, 1)) if pend is not None and pend < 0 else "")
    ley = _leyenda([(COL["rojo"], "◆ " + t["rojo"]), (COL["ambar"], "● " + t["ambar"]), (COL["verde"], "▲ " + t["verde"])])
    return _tarjeta(t["g_alt"], _svg(W, H, c, t["g_alt"] + ". " + _voz(fs, t)), nota, ley)


# ------------------------------------------------------------------ hora por hora
_ESCALA = [(-3, "#A93E62", "#fff"), (0, "#CF7187", "#fff"), (2, "#EFC66E", TINTA), (4, "#F7E4AB", TINTA), (99, "#C6E3D8", TINTA)]


def _color(v):
    return next((c, tc) for lim, c, tc in _ESCALA if v <= lim)


def calor(filas, matriz, horas, t):
    """matriz[pueblo] = temperaturas por hora de la noche. Cada celda: una hora; debajo, cuántos pueblos están en riesgo."""
    fs = sorted(filas, key=lambda f: f["tmin_c"])
    n = len(horas)
    W, L, R, T = 640, 140, 10, 28
    cw, ch = (W - L - R) / n, 24
    ya = T + ch * len(fs) + 26                 # donde empieza el gráfico de pueblos en riesgo
    Hb = 80
    H = ya + Hb + 30
    c = ""
    for k, h in enumerate(horas):
        c += _tx(L + (k + .5) * cw, T - 10, h, "middle", 12)
    for r, f in enumerate(fs):
        y = T + r * ch
        c += _tx(L - 8, y + ch / 2 + 4.5, f["lugar"], "end", 12.5, TINTA, 600)
        for k, v in enumerate(matriz[f["lugar"]]):
            col, tc = _color(round(v, 1))
            c += (f'<rect x="{L + k * cw + 1:.1f}" y="{y + 1}" width="{cw - 2:.1f}" height="{ch - 2}" rx="4" fill="{col}"><title>{escape(f["lugar"])} {horas[k]}: {v:.1f} °C</title></rect>'
                  + (_tx(L + (k + .5) * cw, y + ch / 2 + 4, f"{v:.0f}", "middle", 11.5, tc, 600) if cw >= 26 else ""))
    # pueblos en riesgo por hora
    nr = [sum(round(matriz[f["lugar"]][k], 1) <= UMBRAL_ROJO for f in fs) for k in range(n)]
    na = [sum(UMBRAL_ROJO < round(matriz[f["lugar"]][k], 1) <= UMBRAL_AMBAR for f in fs) for k in range(n)]
    tope = max([a + b for a, b in zip(nr, na)] + [1])
    base = ya + Hb
    for v in _marcas(0, tope, 4):
        yy = base - v / tope * Hb
        c += f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GUIA}"/>' + _tx(L - 8, yy + 4.5, _num(v, 0), "end")
    c += _tx(L - 8, ya - 8, t["g_cuantos"], "end", 12, TINTA, 700, 'style="text-anchor:end"')
    for k in range(n):
        xb = L + k * cw + 3
        hr, ha = nr[k] / tope * Hb, na[k] / tope * Hb
        c += (f'<rect x="{xb:.1f}" y="{base - hr:.1f}" width="{cw - 6:.1f}" height="{hr:.1f}" fill="{COL["rojo"]}"/>'
              f'<rect x="{xb:.1f}" y="{base - hr - ha:.1f}" width="{cw - 6:.1f}" height="{ha:.1f}" rx="3" fill="{COL["ambar"]}"/>')
    c += f'<line x1="{L}" x2="{W - R}" y1="{base}" y2="{base}" stroke="#9FB6C4"/>'
    ley = _leyenda([("#A93E62", "≤ −3°"), ("#CF7187", "−3° a 0°"), ("#EFC66E", "0° a 2°"), ("#F7E4AB", "2° a 4°"), ("#C6E3D8", "> 4°")])
    return _tarjeta(t["g_calor"], _svg(W, H, c, t["g_calor"] + ". " + _voz(fs, t), 600), t["g_calor_n"], ley)


# ------------------------------------------------------------------ noches
def noches(por_noche, t):
    """por_noche: [(nombre, filas)]. Barra de 100 % por noche con los pueblos en helada, frío y sin helada."""
    W, L, R, T, Fh = 640, 130, 64, 8, 52
    H = T + Fh * len(por_noche) + 6
    c, voz = "", []
    for r, (nombre, filas) in enumerate(por_noche):
        y, n = T + r * Fh, len(filas) or 1
        c += _tx(L - 12, y + 29, nombre, "end", 14, TINTA, 700)
        x = L
        for k in ("rojo", "ambar", "verde"):
            q = sum(f["nivel"] == k for f in filas)
            w = (W - L - R) * q / n
            if q:
                c += (f'<rect x="{x:.1f}" y="{y + 10}" width="{w:.1f}" height="30" fill="{COL[k]}"/>'
                      + (_tx(x + w / 2, y + 30, q, "middle", 14, "#fff" if k == "rojo" else TINTA, 700) if w > 22 else ""))
            x += w
        c += f'<rect x="{L}" y="{y + 10}" width="{W - L - R}" height="30" rx="8" fill="none" stroke="#fff" stroke-width="3"/>'
        mn = min(f["tmin_c"] for f in filas)
        c += _tx(W - R + 12, y + 31, f"{mn}°", "start", 14, TINTA, 700)
        voz.append(f'{nombre}: ' + ", ".join(f'{t[k]} {sum(f["nivel"] == k for f in filas)}' for k in ("rojo", "ambar", "verde")))
    ley = _leyenda([(COL["rojo"], t["rojo"]), (COL["ambar"], t["ambar"]), (COL["verde"], t["verde"])])
    return _tarjeta(t["g_noches"], _svg(W, H, c, t["g_noches"] + ". " + "; ".join(voz), 420), t["g_noches_n"], ley)


# ------------------------------------------------------------------ cuándo: pueblos en riesgo por hora
def riesgo_horas(matriz, horas, t, ahora=None):
    """Columnas apiladas: cuántos pueblos están en helada (rojo) o en frío (amarillo) a cada hora de la noche."""
    n = len(horas)
    nombres = list(matriz)
    nr = [sum(round(matriz[p][k], 1) <= UMBRAL_ROJO for p in nombres) for k in range(n)]
    na = [sum(UMBRAL_ROJO < round(matriz[p][k], 1) <= UMBRAL_AMBAR for p in nombres) for k in range(n)]
    tot = [a + b for a, b in zip(nr, na)]
    W, H, L, R, T, B = 640, 300, 50, 14, 16, 52
    tope = max(tot + [1])
    tope = max(tope, 4)
    x = lambda k: L + k * (W - L - R) / n
    bw = (W - L - R) / n
    y = lambda v: T + (H - T - B) * (1 - v / tope)
    c = ""
    for v in _marcas(0, tope, 4):
        c += f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GUIA}"/>' + _tx(L - 8, y(v) + 4.5, _num(v, 0), "end")
    for k in range(n):
        c += (f'<rect x="{x(k) + 3:.1f}" y="{y(nr[k]):.1f}" width="{bw - 6:.1f}" height="{y(0) - y(nr[k]):.1f}" fill="{COL["rojo"]}"><title>{horas[k]}: {nr[k]} {t["rojo"]}, {na[k]} {t["ambar"]}</title></rect>'
              f'<rect x="{x(k) + 3:.1f}" y="{y(tot[k]):.1f}" width="{bw - 6:.1f}" height="{y(nr[k]) - y(tot[k]):.1f}" rx="3" fill="{COL["ambar"]}"/>')
        if tot[k]:
            c += _tx(x(k) + bw / 2, y(tot[k]) - 6, tot[k], "middle", 12, TINTA, 700)
        c += _tx(x(k) + bw / 2, H - B + 20, horas[k], "middle", 12, TINTA if k == ahora else SUAVE, 800 if k == ahora else 400)
    if ahora is not None:
        xa = x(ahora) + bw / 2
        c += (f'<line x1="{xa:.1f}" x2="{xa:.1f}" y1="{T}" y2="{y(0)}" stroke="{TINTA}" stroke-width="2" stroke-dasharray="3 4"/>'
              + _tx(xa, T + 2, t["g_ahora"], "middle", 12, TINTA, 800, 'paint-order="stroke" stroke="#fff" stroke-width="4"'))
    c += f'<line x1="{L}" x2="{W - R}" y1="{y(0)}" y2="{y(0)}" stroke="#9FB6C4"/>'
    c += _tx((L + W - R) / 2, H - 8, t["g_ejex_h"], "middle", 13, TINTA, 600)
    c += f'<text transform="translate(14 {(T + H - B) / 2}) rotate(-90)" font-size="14" fill="{TINTA}" font-weight="600" text-anchor="middle">{escape(t["g_ejey"])}</text>'
    pico = max(range(n), key=lambda k: (tot[k], nr[k])) if any(tot) else None
    ini = next((horas[k] for k in range(n) if tot[k]), None)
    datos = ""
    if pico is not None:
        datos = ('<p class="g-dato"><b>' + t["g_hor_pico"].format(h=horas[pico] + ":00", n=tot[pico], r=nr[pico]) + "</b> "
                 + t["g_hor_ini"].format(h=ini + ":00") + "</p>")
    ley = _leyenda([(COL["rojo"], t["rojo"]), (COL["ambar"], t["ambar"])])
    return _tarjeta(t["g_hor_t"], datos + _svg(W, H, c, t["g_hor_t"] + ". " + datos, 520), t["g_hor_n"], ley)


# ------------------------------------------------------------------ cuánto: horas de helada y de frío
def duracion(filas, t):
    """Una fila por pueblo: horas en frío (barra amarilla, hasta 4 °C) y dentro de ellas las horas de helada (roja)."""
    fs = sorted(filas, key=lambda f: (-f["horas_riesgo"], -f["horas_helada"], f["tmin_c"]))
    W, L, R, T, Fh = 640, 150, 96, 12, 28
    H = T + Fh * len(fs) + 40
    tope = max(max(f["horas_riesgo"] for f in fs), 4)
    x = lambda v: L + v / tope * (W - L - R)
    c = ""
    for v in _marcas(0, tope, 6):
        c += f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T - 4}" y2="{H - 38}" stroke="{GUIA}"/>' + _tx(x(v), H - 22, _num(v, 0), "middle")
    c += _tx((L + W - R) / 2, H - 4, t["g_dur_h"], "middle", 13, TINTA, 600)
    for r, f in enumerate(fs):
        y = T + r * Fh
        c += _tx(L - 10, y + Fh / 2 + 4.5, f["lugar"], "end", 13, TINTA, 600)
        c += f'<rect x="{L}" y="{y + 6}" width="{max(x(f["horas_riesgo"]) - L, 0):.1f}" height="{Fh - 12}" rx="5" fill="{COL["ambar"]}" fill-opacity="{1 if f["horas_riesgo"] else 0}"/>'
        if f["horas_helada"]:
            c += f'<rect x="{L}" y="{y + 6}" width="{x(f["horas_helada"]) - L:.1f}" height="{Fh - 12}" rx="5" fill="{COL["rojo"]}"/>'
        c += _tx(x(f["horas_riesgo"]) + 8, y + Fh / 2 + 4.5, f'{f["horas_riesgo"]} h' + (f' ({f["horas_helada"]} h)' if f["horas_helada"] else ""), "start", 12.5, TINTA, 700)
    c += f'<line x1="{L}" x2="{L}" y1="{T - 4}" y2="{H - 38}" stroke="#9FB6C4"/>'
    ley = _leyenda([(COL["ambar"], t["ambar"]), (COL["rojo"], t["rojo"])])
    voz = "; ".join(f'{f["lugar"]}: {f["horas_riesgo"]} h en riesgo, {f["horas_helada"]} h en helada' for f in fs)
    return _tarjeta(t["g_dur_t"], _svg(W, H, c, t["g_dur_t"] + ". " + voz, 440), t["g_dur_n"], ley)


# ------------------------------------------------------------------ condiciones: viento y humedad
def viento_humedad(filas, t):
    W, H, L, R, T, B = 640, 320, 54, 18, 16, 46
    xs, ys = [f["viento_max_kmh"] for f in filas], [f["humedad_pct"] for f in filas]
    x0, x1 = 0, max(max(xs) + 2, 6)
    y0, y1 = max(0, min(ys) - 10), min(100, max(ys) + 10)
    x = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    c = f'<rect x="{L}" y="{T}" width="{(x(min(x1, 8)) - L):.1f}" height="{H - T - B}" fill="#DCEAF1" fill-opacity=".55"/>'
    for v in _marcas(y0, y1, 5):
        c += f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GUIA}"/>' + _tx(L - 8, y(v) + 4.5, f"{_num(v, 0)}", "end")
    for v in _marcas(x0, x1, 6):
        c += _tx(x(v), H - B + 20, _num(v, 0), "middle")
    c += _tx((L + W - R) / 2, H - 6, t["g_vh_x"], "middle", 13, TINTA, 600)
    c += f'<text transform="translate(14 {(T + H - B) / 2}) rotate(-90)" font-size="14" fill="{TINTA}" font-weight="600" text-anchor="middle">{escape(t["g_vh_y"])}</text>'
    marcados = {f["lugar"] for f in sorted(filas, key=lambda f: f["tmin_c"])[:3]}
    for f in filas:
        cx, cy = x(f["viento_max_kmh"]), y(f["humedad_pct"])
        c += _forma(cx, cy, f["nivel"]) + f'<title>{escape(f["lugar"])}: {f["viento_max_kmh"]} km/h, {f["humedad_pct"]} %</title>' + _cierra(f["nivel"])
        if f["lugar"] in marcados:
            izq = cx > W - 120
            c += _tx(cx + (-11 if izq else 11), cy - 9, f["lugar"], "end" if izq else "start", 12, TINTA, 700, 'paint-order="stroke" stroke="#fff" stroke-width="3"')
    ley = _leyenda([(COL["rojo"], "◆ " + t["rojo"]), (COL["ambar"], "● " + t["ambar"]), (COL["verde"], "▲ " + t["verde"])])
    voz = "; ".join(f'{f["lugar"]}: viento {f["viento_max_kmh"]} km/h, humedad {f["humedad_pct"]} %' for f in filas)
    return _tarjeta(t["g_vh_t"], _svg(W, H, c, t["g_vh_t"] + ". " + voz, 480), t["g_vh_n"], ley)


# ------------------------------------------------------------------ dónde: por provincia
def provincias(grupos, t):
    """grupos: {provincia: filas}. Barra de pueblos por estado, una por provincia."""
    W, L, R, T, Fh = 640, 120, 40, 8, 54
    H = T + Fh * len(grupos) + 4
    c, voz = "", []
    for r, (prov, fs) in enumerate(sorted(grupos.items())):
        y, n = T + r * Fh, len(fs) or 1
        c += _tx(L - 12, y + 31, prov, "end", 14, TINTA, 700)
        x = L
        for k in ("rojo", "ambar", "verde"):
            q = sum(f["nivel"] == k for f in fs)
            w = (W - L - R) * q / max(max(len(g) for g in grupos.values()), 1)
            if q:
                c += (f'<rect x="{x:.1f}" y="{y + 10}" width="{w:.1f}" height="30" fill="{COL[k]}"><title>{escape(prov)}: {q} {t[k]}</title></rect>'
                      + (_tx(x + w / 2, y + 30, q, "middle", 14, "#fff" if k == "rojo" else TINTA, 700) if w > 20 else ""))
            x += w
        c += _tx(x + 10, y + 31, f"{n}", "start", 13, SUAVE, 600)
        voz.append(f'{prov}: ' + ", ".join(f'{t[k]} {sum(f["nivel"] == k for f in fs)}' for k in ("rojo", "ambar", "verde")))
    ley = _leyenda([(COL["rojo"], t["rojo"]), (COL["ambar"], t["ambar"]), (COL["verde"], t["verde"])])
    return _tarjeta(t["g_prov_t"], _svg(W, H, c, t["g_prov_t"] + ". " + "; ".join(voz), 480), t["g_prov_n"], ley)


# ------------------------------------------------------------------ toda la zona: histograma
def histograma(minimas, t):
    """minimas: mínima de la noche de cada celda de 3 km (lista de °C). Barras de 1 °C coloreadas por estado."""
    n = len(minimas)
    lo, hi = int(min(minimas) // 1), int(max(minimas) // 1) + 1
    cubos = [0] * (hi - lo)
    for v in minimas:
        cubos[min(int(v // 1) - lo, len(cubos) - 1)] += 1
    pct = [100 * q / n for q in cubos]
    W, H, L, R, T, B = 640, 300, 50, 14, 14, 56
    tope = max(max(pct), 5)
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    y = lambda v: T + (H - T - B) * (1 - v / tope)
    bw = (W - L - R) / (hi - lo)
    c = ""
    for v in _marcas(0, tope, 4):
        c += f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GUIA}"/>' + _tx(L - 8, y(v) + 4.5, f"{_num(v, 0)}%", "end")
    for k, q in enumerate(pct):
        if q:
            col = COL[_nivel(lo + k + .5)]
            c += f'<rect x="{x(lo + k) + 1:.1f}" y="{y(q):.1f}" width="{bw - 2:.1f}" height="{y(0) - y(q):.1f}" rx="2" fill="{col}"><title>{lo + k} a {lo + k + 1} °C: {q:.1f} %</title></rect>'
    for v in _marcas(lo, hi, 8):
        c += _tx(x(v), H - B + 20, f"{_num(v, 0)}°", "middle")
    c += f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{T}" y2="{y(0)}" stroke="{COL["rojo"]}" stroke-width="2" stroke-dasharray="5 4"/>'
    c += f'<line x1="{x(4):.1f}" x2="{x(4):.1f}" y1="{T}" y2="{y(0)}" stroke="{COL["ambar"]}" stroke-width="2" stroke-dasharray="5 4"/>'
    c += f'<line x1="{L}" x2="{W - R}" y1="{y(0)}" y2="{y(0)}" stroke="#9FB6C4"/>'
    c += _tx((L + W - R) / 2, H - 6, t["g_zona_x"], "middle", 13, TINTA, 600)
    ph = 100 * sum(v <= UMBRAL_ROJO for v in minimas) / n
    pa = 100 * sum(UMBRAL_ROJO < v <= UMBRAL_AMBAR for v in minimas) / n
    ley = _leyenda([(COL["rojo"], f'{t["rojo"]} {ph:.0f} %'), (COL["ambar"], f'{t["ambar"]} {pa:.0f} %'), (COL["verde"], f'{t["verde"]} {100 - ph - pa:.0f} %')])
    return _tarjeta(t["g_zona_t"], _svg(W, H, c, t["g_zona_t"] + f". {t['rojo']} {ph:.0f} %, {t['ambar']} {pa:.0f} %", 480), t["g_zona_n"], ley)


def zona_cifras(z, t):
    """Cuatro cifras de toda la zona del modelo, en una tarjeta."""
    cajas = [(t["zona_minima"], f'{z["minima_c"]} °C'), (t["zona_media"], f'{z["media_c"]} °C'),
             (t["rojo"], f'{z["pct_helada"]} %'), (t["ambar"], f'{z["pct_riesgo"] - z["pct_helada"]} %')]
    return _tarjeta(t["zona_titulo"], '<div class="ficha-cifras">' + "".join(f"<div><span>{a}</span><b>{b}</b></div>" for a, b in cajas) + "</div>")


_F = "font-family:Nunito,system-ui,sans-serif"


def comparar_resoluciones(filas, t):
    """filas: [(lugar, gfs_min, gfs_max, mod_min, mod_max)] en °C. Barra clara = rango nocturno del GFS (27 km); punto = mínima de Shadonw (3 km)."""
    W, H0, L0, R0, T0, B0 = 460, 56, 128, 16, 26, 52
    lo = min(min(f[1], f[3]) for f in filas) - 2
    hi = max(max(f[2], f[4]) for f in filas) + 2
    paso = 26
    A = T0 + paso * len(filas) + B0
    x = lambda v: L0 + (v - lo) * (W - L0 - R0) / (hi - lo)
    o = [f'<svg viewBox="0 0 {W} {A}" role="img" aria-label="{t["mu_cmp_res_t"]}" style="width:100%;max-width:400px;height:auto;display:block;margin:0 auto">']
    paso_x = 5 if hi - lo > 14 else 2
    v = int(lo // paso_x * paso_x)
    while v <= hi:
        if v >= lo:
            o.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T0}" y2="{A - B0 + 4}" stroke="#E3EEF4"/>'
                     f'<text x="{x(v):.1f}" y="{A - B0 + 20}" text-anchor="middle" font-size="12" fill="#4D6878" style="{_F}">{v}</text>')
        v += paso_x
    o.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{T0 - 4}" y2="{A - B0 + 4}" stroke="#4D6878" stroke-dasharray="3 3"/>'
             f'<text x="{x(0):.1f}" y="{T0 - 10}" text-anchor="middle" font-size="12" fill="#16365C" style="{_F}">{t["mu_umbral"]}</text>')
    for k, (nombre, g0, g1, m0, m1) in enumerate(filas):
        y = T0 + paso * k + paso / 2
        o.append(f'<text x="{L0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#16365C" style="{_F}">{nombre}</text>'
                 f'<rect x="{x(g0):.1f}" y="{y - 7:.1f}" width="{max(x(g1) - x(g0), 2):.1f}" height="14" rx="3" fill="#D5E3EE"/>'
                 f'<line x1="{x(m0):.1f}" x2="{x(m1):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#16365C" stroke-width="2.5"/>'
                 f'<circle cx="{x(m0):.1f}" cy="{y:.1f}" r="5" fill="{"#D9546E" if m0 <= 0 else "#17608F"}" stroke="#fff" stroke-width="1.5"/>')
    ly = A - 12
    o.append(f'<rect x="{L0}" y="{ly - 9}" width="12" height="12" rx="3" fill="#D5E3EE"/><text x="{L0 + 17}" y="{ly + 1}" font-size="12" fill="#4D6878" style="{_F}">{t["mu_leg_gfs"]}</text>'
             f'<circle cx="{L0 + 205}" cy="{ly - 3}" r="5" fill="#17608F"/><text x="{L0 + 215}" y="{ly + 1}" font-size="12" fill="#4D6878" style="{_F}">{t["mu_leg_ia"]}</text></svg>')
    return "".join(o)


def humedad_rocio(horas, rh, rocio, t):
    """Humedad relativa (eje izquierdo, %) y punto de rocío (eje derecho, °C) durante la noche."""
    W, A, L0, R0, T0, B0 = 460, 220, 50, 56, 18, 56
    n = len(horas)
    x = lambda k: L0 + k * (W - L0 - R0) / max(n - 1, 1)
    yh = lambda v: T0 + (100 - v) * (A - T0 - B0) / 100
    lo, hi = min(rocio) - 2, max(rocio) + 2
    yr = lambda v: T0 + (hi - v) * (A - T0 - B0) / (hi - lo)
    pts = lambda f, s: " ".join(f"{x(k):.1f},{f(v):.1f}" for k, v in enumerate(s))
    o = [f'<svg viewBox="0 0 {W} {A}" role="img" aria-label="{t["mu_hum_t"]}" style="width:100%;max-width:400px;height:auto;display:block;margin:0 auto">']
    for v in (0, 25, 50, 75, 100):
        o.append(f'<line x1="{L0}" x2="{W - R0}" y1="{yh(v):.1f}" y2="{yh(v):.1f}" stroke="#E3EEF4"/>'
                 f'<text x="{L0 - 6}" y="{yh(v) + 4:.1f}" text-anchor="end" font-size="12" fill="#17608F" style="{_F}">{v} %</text>')
    paso_r = 5 if hi - lo > 12 else 2
    v = int(lo // paso_r * paso_r) + paso_r
    while v < hi:
        o.append(f'<text x="{W - R0 + 6}" y="{yr(v) + 4:.1f}" font-size="12" fill="#7A52C4" style="{_F}">{v} °C</text>')
        v += paso_r
    o.append(f'<polyline fill="none" stroke="#17608F" stroke-width="2.5" points="{pts(yh, rh)}"/>'
             f'<polyline fill="none" stroke="#7A52C4" stroke-width="2.5" stroke-dasharray="6 4" points="{pts(yr, rocio)}"/>')
    kh, kr = rh.index(max(rh)), rocio.index(min(rocio))
    o.append(f'<text x="{x(kh):.1f}" y="{yh(rh[kh]) - 8:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#17608F" style="{_F}">{round(rh[kh])} %</text>'
             f'<text x="{x(kr):.1f}" y="{yr(rocio[kr]) + 18:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#7A52C4" style="{_F}">{str(round(rocio[kr], 1)).replace("-", "−").replace(".", ",")} °C</text>')
    for k in range(0, n, max(n // 6, 1)):
        o.append(f'<text x="{x(k):.1f}" y="{A - B0 + 18}" text-anchor="middle" font-size="12" fill="#4D6878" style="{_F}">{horas[k]}</text>')
    o.append(f'<line x1="{L0 + 8}" x2="{L0 + 32}" y1="{A - 12}" y2="{A - 12}" stroke="#17608F" stroke-width="2.5"/><text x="{L0 + 38}" y="{A - 8}" font-size="12" fill="#4D6878" style="{_F}">{t["mu_leg_rh"]}</text>'
             f'<line x1="{L0 + 200}" x2="{L0 + 224}" y1="{A - 12}" y2="{A - 12}" stroke="#7A52C4" stroke-width="2.5" stroke-dasharray="6 4"/><text x="{L0 + 230}" y="{A - 8}" font-size="12" fill="#4D6878" style="{_F}">{t["mu_leg_rocio"]}</text></svg>')
    return "".join(o)
