"""Apariencia: CSS y piezas HTML. Aquí no se calcula ninguna predicción."""
from urllib.parse import quote

FUENTE_OPENMETEO = "https://open-meteo.com/"
FUENTE_MIDAGRI = ("https://andina.pe/agencia/noticia-bajas-temperaturas-midagri-aconseja-acciones-para-"
                  "reducir-impactos-agricultura-1071127.aspx")
AVISOS_SENAMHI = "https://www.gob.pe/9323-consultar-los-avisos-meteorologicos-mas-recientes-en-peru"


def _svg(ancho, alto, cuerpo):
    return "url(\"data:image/svg+xml," + quote(
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{ancho}' height='{alto}' viewBox='0 0 {ancho} {alto}' "
        f"preserveAspectRatio='none'>{cuerpo}</svg>") + "\")"


# dibujos propios: cristal de escarcha, cerros suaves y borde textil
def _cristal(x, y, r, opacidad):
    brazo = f"M0 0V-{r}M0 -{r * .6:.0f}l-{r * .25:.0f} -{r * .22:.0f}M0 -{r * .6:.0f}l{r * .25:.0f} -{r * .22:.0f}"
    return (f"<g transform='translate({x} {y})' stroke='#5B93AE' stroke-opacity='{opacidad}' stroke-width='1.4' "
            "stroke-linecap='round' fill='none'>"
            + "".join(f"<path transform='rotate({g})' d='{brazo}'/>" for g in range(0, 360, 60)) + "</g>")


ESCARCHA = _svg(240, 240, _cristal(40, 48, 20, .22) + _cristal(168, 128, 13, .18) + _cristal(76, 192, 8, .22)
                + _cristal(204, 30, 6, .22))
CERROS = _svg(400, 90, "<path fill='#C9DFEA' fill-opacity='.7' d='M0 90V60L50 32l34 22 50-42 44 44 34-18 48 34 54-54 48 46 38-14v40z'/>"
                       "<path fill='#B4D0DF' fill-opacity='.6' d='M0 90V74l66-20 56 24 78-30 70 30 60-22 70 24v10z'/>")
NEVADOS = _svg(400, 90, "<path fill='#ffffff' fill-opacity='.7' d='M0 90V62L48 34 76 52 128 8l40 46 30-20 52 40 56-62 46 54 22-14 26 22v16z'/>"
                        "<path fill='#ffffff' fill-opacity='.55' d='M0 90V72l62-22 58 30 74-34 66 32 62-24 78 26v10z'/>")
PALLAY = _svg(24, 8, "<path fill='#C9788A' d='M0 8V6h4V4h4V2h8v2h4v2h4v2z'/><path fill='#5B93AE' d='M10 8V5h4v3z'/>")

def _puya(x, base, alto):
    """Puya de Raimondi, planta de la puna de Áncash: roseta de hojas y gran espiga."""
    roseta = base - alto * .22
    hojas = "".join(f"<path d='M{x} {roseta}l{dx} {dy}'/>" for dx, dy in
                    ((-24, 6), (-21, -9), (-13, -19), (0, -22), (13, -19), (21, -9), (24, 6), (-17, 14), (17, 14)))
    espiga = (f"<path fill='#8FB3A3' stroke='none' d='M{x - 7} {roseta - 14}Q{x - 9} {base - alto * .8} {x} {base - alto}"
              f"Q{x + 9} {base - alto * .8} {x + 7} {roseta - 14}z'/>")
    return (f"<g stroke='#6F9A8A' stroke-width='3' stroke-linecap='round' fill='none'>"
            f"<path d='M{x} {base}V{roseta}'/>{hojas}{espiga}</g>")


PUYAS = ("url(\"data:image/svg+xml," + quote("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 120 170'>"
         + _puya(44, 168, 160) + _puya(92, 168, 96) + "</svg>") + "\")")

# paisaje de la cabecera (dibujo propio): nevado, casa de adobe con teja, eucaliptos, chacra y llama
PAISAJE = ("url(\"data:image/svg+xml," + quote(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 360 76'>"
    "<path fill='#C3DAE7' d='M0 62L52 30l24 14 44-38 40 40 26-16 50 36 40-26 44 32 40-18v22H0z'/>"
    "<path fill='#fff' d='M104 20l16-14 15 15-9-3-7 7-6-7zM39 38l13-8 11 7-9-1-5 4-4-3zM262 47l14-9 12 9-10-2-6 4-3-3z'/>"
    "<path fill='#B9D3B0' d='M0 76V62q90-14 180-2t180-4v20z'/>"
    "<path stroke='#92B58A' stroke-width='2' fill='none' d='M96 72q40-8 84-3M104 76q40-8 90-3'/>"
    "<path fill='#E4C39C' d='M34 46h34v22H34z'/><path fill='#B9655A' d='M28 48l23-16 23 16z'/>"
    "<path fill='#7A5646' d='M46 54h10v14H46z'/><path fill='#8FB3C6' d='M37 52h6v6h-6z'/>"
    "<g fill='#6F9A82'><ellipse cx='13' cy='46' rx='7' ry='21'/><ellipse cx='83' cy='51' rx='5' ry='16'/></g>"
    "<g stroke='#7A5646' stroke-width='2'><path d='M13 60v10M83 62v8'/></g>"
    "<g fill='#9B7560'><ellipse cx='305' cy='55' rx='16' ry='9'/><path d='M314 53l3-24h7l-3 28z'/>"
    "<path d='M316 32q0-7 9-6l6 4-3 4h-9zM318 27l-1-9 5 8zM324 27l3-8 1 9z'/>"
    "<path d='M292 58h4v15h-4zM299 60h4v13h-4zM309 60h4v13h-4zM315 58h4v15h-4z'/></g>"
    "<path stroke='#C9788A' stroke-width='3' d='M313 44l8 2'/></svg>") + "\")")

_VENTANAS = "".join(f"<path d='M{x} {y}h8v9h-8z'/>" for x in (132, 148, 204, 220) for y in (48, 64))
MUNICIPIO = ("url(\"data:image/svg+xml," + quote(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 360 96'><rect width='360' height='96' fill='#E3F0F7'/>"
    "<path fill='#B4D0DF' d='M0 74L52 34l26 18 48-40 42 38 28-18 52 38 44-34 40 30 28-16v46H0z'/>"
    "<path fill='#fff' d='M108 27l18-15 17 15-10-3-8 7-7-7zM40 43l12-9 11 8-9-2-5 4-4-3zM232 51l16-12 14 11-11-2-6 4-4-3z'/>"
    "<path fill='#B9D3B0' d='M0 96V78q90-10 180-2t180-4v24z'/><path fill='#E9E2D3' d='M96 96l36-14h96l36 14z'/>"
    "<path fill='#F3E3C6' d='M122 40h116v44H122z'/><path fill='#B9655A' d='M116 42l12-12h104l12 12z'/>"
    "<path fill='#F3E3C6' d='M162 24h36v18h-36z'/><path fill='#B9655A' d='M158 25l22-14 22 14z'/>"
    "<circle cx='180' cy='32' r='5' fill='#fff' stroke='#2B4250'/><path stroke='#2B4250' fill='none' d='M180 29v3h3'/>"
    "<g fill='#8FB3C6'>" + _VENTANAS + "</g><path fill='#7A5646' d='M170 84V66q10-10 20 0v18z'/>"
    "<path stroke='#7A5646' stroke-width='2' d='M262 84V34'/><path fill='#C9505F' d='M263 34h8v14h-8zM279 34h8v14h-8z'/>"
    "<path fill='#fff' d='M271 34h8v14h-8z'/>"
    "<g fill='#6F9A82'><ellipse cx='90' cy='60' rx='8' ry='24'/><ellipse cx='72' cy='68' rx='6' ry='17'/>"
    "<ellipse cx='312' cy='62' rx='8' ry='22'/></g></svg>") + "\")")

# chakana (cruz andina escalonada)
CHAKANA = _svg(36, 36, "<path fill='#C9788A' d='M12 0h12v6h6v6h6v12h-6v6h-6v6H12v-6H6v-6H0V12h6V6h6z'/>"
                       "<circle cx='18' cy='18' r='5' fill='#F7FAFC'/>")


def orden_hora(h):
    """Ordena horas de una noche: 23:00 va antes que 01:00."""
    n = int(h[:2])
    return n + 24 if n < 12 else n


# dibujos propios para cada hora: sol, luna, frío y escarcha
def _sol():
    rayos = "".join(f'<path transform="rotate({g})" d="M0 -9V-12"/>' for g in range(0, 360, 45))
    return f'<circle r="5.5" fill="#F2C562"/><g stroke="#E0A93B" stroke-width="2" stroke-linecap="round">{rayos}</g>'


def _copo(color, r):
    return (f'<g stroke="{color}" stroke-width="1.8" stroke-linecap="round" fill="none">' + "".join(
        f'<path transform="rotate({g})" d="M0 0V-{r}M0 -{r * .55:.1f}l-3 -2.5M0 -{r * .55:.1f}l3 -2.5"/>'
        for g in range(0, 360, 60)) + "</g>")


LUNA = '<path fill="#8FA9C4" d="M3 -10a10 10 0 1 0 7 15a8.5 8.5 0 0 1 -7 -15z"/>'


def icono(temp_c, hora):
    """El dibujo sale solo de la temperatura y de la hora: el modelo no predice nubes ni lluvia."""
    if temp_c <= 0:
        return _copo("#B4506A", 11)
    if temp_c <= 4:
        cielo_hora = _sol() if 6 <= hora < 18 else LUNA
        return cielo_hora + f'<g transform="translate(8 7)">{_copo("#B98A1E", 6)}</g>'
    return _sol() if 6 <= hora < 18 else LUNA


def _suave(pts):
    """Curva que pasa por todos los puntos (Catmull-Rom convertida a Bézier)."""
    d = f"M{pts[0][0]:.1f} {pts[0][1]:.1f}"
    for k in range(len(pts) - 1):
        p0, p1, p2, p3 = pts[max(k - 1, 0)], pts[k], pts[k + 1], pts[min(k + 2, len(pts) - 1)]
        # los controles no salen del tramo, para que la curva no baje de 0 °C donde los datos no bajan
        y = lambda v: min(max(v, min(p1[1], p2[1])), max(p1[1], p2[1]))
        d += (f"C{p1[0] + (p2[0] - p0[0]) / 6:.1f} {y(p1[1] + (p2[1] - p0[1]) / 6):.1f} "
              f"{p2[0] - (p3[0] - p1[0]) / 6:.1f} {y(p2[1] - (p3[1] - p1[1]) / 6):.1f} {p2[0]:.1f} {p2[1]:.1f}")
    return d


def _gota(pct):
    color = "#E3C48A" if pct < 40 else "#BFDCEA" if pct < 70 else "#7FB6D6"
    return (f'<path d="M0 -11C6 -3 9 1 9 5a9 9 0 0 1 -18 0C-9 1 -6 -3 0 -11z" fill="{color}" stroke="#3D7391" stroke-width="1.6"/>'
            f'<path d="M-4 3a4.5 4.5 0 0 0 3.5 4" fill="none" stroke="#fff" stroke-width="1.5" stroke-linecap="round"/>')


def _rafaga(kmh):
    lineas = ["M-11 -6H3a3.5 3.5 0 1 0 -3.5 -3.5", "M-11 0H9a3.5 3.5 0 1 1 -3.5 3.5", "M-11 6H0a3 3 0 1 1 -3 3"]
    n = 1 if kmh < 10 else 2 if kmh < 25 else 3
    return ('<g fill="none" stroke="#3D7391" stroke-width="2" stroke-linecap="round">' + "".join(f'<path d="{d}"/>' for d in lineas[:n]) + "</g>")


def panel_horas(valores, temps, horas, unidad, titulo, t, ahora=None, paso=30):
    """Gráfico por hora que se desliza de costado. valores: la variable elegida; temps: para el dibujo."""
    es_temp = unidad == "°C"
    dec = 1 if es_temp else 0
    bajo, alto = min(valores), max(valores)
    if es_temp:
        bajo, alto = min(bajo, 0), max(alto, 0)
    margen = max((alto - bajo) * .12, 1)
    bajo, alto = bajo - (margen if es_temp or bajo > 0 else 0), alto + margen
    x = lambda k: 30 + k * paso
    y = lambda v: 82 + (alto - v) * 70 / (alto - bajo)
    ancho = x(len(valores) - 1) + 28
    pts = [(x(k), y(v)) for k, v in enumerate(valores)]
    curva = _suave(pts)
    marcas, voz = "", []
    for k, h in enumerate(horas):
        if h.hour % 2:
            continue
        valor = f"{valores[k]:.{dec}f}{'°' if es_temp else ''}"
        voz.append(f"{h:%H:%M} {valores[k]:.{dec}f} {unidad}")
        marcas += (f'<line class="guia" x1="{x(k)}" x2="{x(k)}" y1="82" y2="154"/>'
                   f'<text x="{x(k)}" y="16" class="h">{h:%H}h</text>'
                   f'<g transform="translate({x(k)} 40)">{_gota(valores[k]) if unidad == "%" else _rafaga(valores[k]) if unidad == "km/h" else icono(temps[k], h.hour)}</g>'
                   f'<text x="{x(k)}" y="72" class="v">{valor}</text>')
    cero = (f'<line class="cero" x1="0" x2="{ancho}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>' if es_temp else "")
    pie = f'<small><i aria-hidden="true"></i>{t["linea_helada"]}</small>' if es_temp else f"<small>{unidad}</small>"
    return (f'<div class="panel"><div class="desliza" tabindex="0" role="group" aria-label="{titulo}">'
            f'<svg style="min-width:{ancho}px;max-width:{int(ancho*1.3)}px" width="{ancho}" height="162" viewBox="0 0 {ancho} 162" role="img" aria-label="{titulo}. {", ".join(voz)}.">'
            f'<path class="area" d="{curva}L{pts[-1][0]} 154L{pts[0][0]} 154Z"/>{marcas}{cero}'
            f'<path class="trazo" d="{curva}"/>'
            + (f'<circle class="ahora" cx="{pts[ahora][0]:.1f}" cy="{pts[ahora][1]:.1f}" r="7"/>' if ahora is not None else "")
            + f'</svg></div>{pie}</div>')


def css_dias(iconos):
    """Pone un dibujo propio encima de cada botón de día."""
    reglas = ""
    for n, dibujo in enumerate(iconos, 1):
        grupo = "<g transform='translate(15 15)'>" + dibujo.replace('"', "'") + "</g>"
        reglas += (f'.st-key-dias [role="radiogroup"] button:nth-of-type({n})::before '
                   f'{{content:""; width:30px; height:30px; background:{_svg(30, 30, grupo)} center/contain no-repeat}}')
    return f"<style>{reglas}</style>"


def tabla_pueblos(filas, t, es_hoy):
    """Tabla de Municipio / Resumen: una fila por lugar con su rango del día."""
    if not filas:
        return f'<p>{t["sin_filas"]}</p>'
    bajo = min(f["min_dia"] for f in filas)
    alto = max(max(f["max_dia"] for f in filas), bajo + 1)
    pos = lambda v: 100 * (v - bajo) / (alto - bajo)
    cuerpo = ""
    for f in filas:
        temp = (f'<b>{t["ahora_c"]} {f["ahora"]}°</b><br>' if es_hoy and f["ahora"] is not None else "")
        cuerpo += (
            f'<tr><th scope="row">{f["lugar"]}<small>{f["provincia"]} · {f["altitud_m"]} m</small></th>'
            f'<td>{temp}{f["min_dia"]}° .. {f["max_dia"]}°<span class="rango" aria-hidden="true">'
            f'<i style="left:{pos(f["min_dia"]):.0f}%;width:{max(pos(f["max_dia"]) - pos(f["min_dia"]), 4):.0f}%"></i></span></td>'
            f'<td>{f["hora_tmin"]}</td><td>{f["horas_helada"]} h</td>'
            f'<td><span class="chip {f["nivel"]}">{t[f["nivel"]]}</span></td></tr>')
    cab = "".join(f'<th scope="col">{t[k]}</th>' for k in ("tabla_lugar", "tabla_rango", "tabla_min", "tabla_horas", "estado_col"))
    return (f'<div class="desliza-tabla" tabindex="0"><table class="pueblos"><thead><tr>{cab}</tr></thead>'
            f'<tbody>{cuerpo}</tbody></table></div><p class="nota-cifras">{t["tabla_nota"]}</p>')


def _elegir_consejos(r):
    """Qué tarjetas (por orden de importancia) según la altura del lugar y el nivel del pronóstico."""
    alt, nivel = r["altitud_m"], r["nivel"]
    if nivel == "verde":
        return []
    if alt < 3500:
        orden = [0, 3, 2, 4, 5]
    elif alt < 4000:
        orden = [0, 4, 2, 1, 5, 3]
    else:
        orden = [4, 5, 1, 0, 2]
    return orden[:3] if nivel == "ambar" else orden


def consejos(r, t):
    """Tarjetas para el agricultor. Los textos son fijos (Midagri); cuáles salen y en qué orden depende del lugar y la noche."""
    cabeza = f'<span class="chip {r["nivel"]}">{t["riesgo_noche"].format(lugar=r["lugar"], estado=t[r["nivel"]])}</span>'
    datos = t["consejo_datos"].format(lugar=r["lugar"], alt=r["altitud_m"], t=r["tmin_c"], h=r["hora_tmin"],
                                      n=r["horas_helada"], hum=r["humedad_pct"], v=r["viento_max_kmh"])
    notas = ""
    if r["nivel"] != "verde":
        if r.get("hora_inicio_riesgo"):
            notas += " " + t["consejo_antes"].format(h=r["hora_inicio_riesgo"])
        if r["viento_max_kmh"] < 8:
            notas += " " + t["consejo_calma"]
    ids = _elegir_consejos(r)
    if not ids:
        cuerpo = f'<p>{t["consejo_verde"]}</p>'
    else:
        cuerpo = ('<ul class="consejos">' + "".join(
            f'<li><div><b>{t["consejos"][k][0]}</b></div><p>{t["consejos"][k][1]}</p></li>' for k in ids) + "</ul>")
    return (f'<p class="riesgo-hoy">{cabeza}</p><p>{datos}{notas}</p>{cuerpo}<p class="nota-cifras">'
            f'<a href="{FUENTE_MIDAGRI}" target="_blank">{t["fuente_consejos"]}</a></p>')


def tabla(filas, t):
    """Tabla en HTML puro, ligera y legible con lector de pantalla (título, encabezados y estado escrito)."""
    cuerpo = "".join(
        f'<tr><td><span class="punto-n {f["nivel"]}" aria-hidden="true"></span></td>'
        f'<th scope="row">{f["lugar"]}<small>{t[f["nivel"]]}</small></th>'
        f'<td class="num"><b>{f["tmin_c"]}°</b></td><td class="num">{f["hora_tmin"]}</td>'
        f'<td class="num">{f["altitud_m"]}</td></tr>' for f in filas)
    return (f'<table class="tabla"><caption class="solo-lector">{t["boletin"]}</caption>'
            f'<thead><tr><th scope="col"><span class="solo-lector">{t["estado_col"]}</span></th>'
            f'<th scope="col">{t["col_lugar"]}</th><th scope="col" class="num">{t["minima"]}</th>'
            f'<th scope="col" class="num">{t["col_hora"]}</th><th scope="col" class="num">{t["altura_m"]}</th></tr></thead>'
            f'<tbody>{cuerpo}</tbody></table>')


CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Merienda:wght@700&family=Nunito:wght@400;700&family=Lexend:wght@500;700&display=swap');
html, body, .stApp, .stMarkdown, label, button p, input {font-family:'Nunito',sans-serif}
.stApp {background:__ESCARCHA__ repeat, linear-gradient(180deg,#E3F0F7,#F7FAFC 55%,#EEF5F9)}
.stApp::before {content:""; position:fixed; left:0; right:0; bottom:0; height:min(22vh,190px); background:__CERROS__ center/100% 100%; pointer-events:none}
.stApp::after {content:""; position:fixed; right:0; bottom:0; width:120px; height:170px; background:__PUYAS__ no-repeat; opacity:.55; pointer-events:none}
@media (max-width:700px) {.stApp::after {width:70px; height:100px; background-size:contain; opacity:.4}}
.punto {background:#fff; border-radius:16px; padding:12px 14px; line-height:1.5; margin-bottom:8px} .punto b {font-size:1.2rem; color:#2C5871}
.marca i {display:inline-block; width:26px; height:26px; margin-right:10px; background:__CHAKANA__ center/contain no-repeat}
.paisaje {height:76px; background:__PAISAJE__ center bottom/cover no-repeat; border-radius:16px; position:relative; margin-bottom:14px}
.paisaje::after {content:""; position:absolute; left:12px; right:12px; bottom:-8px; height:8px; background:__PALLAY__ repeat-x}
.linea b, .num, [data-testid="stMetricValue"], .puntos b {font-family:'Lexend',sans-serif; font-variant-numeric:tabular-nums}
.stMarkdown table.tabla {width:100%; table-layout:fixed; border-collapse:separate; border-spacing:0; background:#fff; border:1px solid #D8E8F0; border-radius:16px; overflow:hidden; margin:10px 0 16px; direction:ltr}
.stMarkdown .tabla th, .stMarkdown .tabla td {border:0; border-bottom:1px solid #E4EEF4; padding:11px 8px; text-align:left; vertical-align:middle; line-height:1.3; overflow-wrap:break-word}
.stMarkdown .tabla thead th {background:#E3F0F7; color:#2C5871; font-size:.8rem; font-weight:700; padding-top:10px; padding-bottom:10px; vertical-align:bottom}
.stMarkdown .tabla tbody tr:nth-child(even) {background:#F7FBFD}
.stMarkdown .tabla tbody tr:last-child > * {border-bottom:0}
.stMarkdown .tabla tr > :first-child {width:30px; padding-left:12px; padding-right:0}
.stMarkdown .tabla tr > :nth-child(3) {width:23%}
.stMarkdown .tabla tr > :nth-child(4) {width:18%}
.stMarkdown .tabla tr > :nth-child(5) {width:20%; padding-right:12px}
.stMarkdown .tabla tr > .num {text-align:right}
.stMarkdown .tabla td.num {white-space:nowrap}
@media (max-width:480px) {[role="radiogroup"] button {padding-left:7px; padding-right:7px} [role="radiogroup"] button p {font-size:.84rem}}
.tabla tbody th {font-weight:700; font-size:.98rem}
.tabla tbody th small {display:block; font-weight:400; font-size:.78rem; color:#4D6878}
.tabla td.num {font-size:.92rem}
.solo-lector {position:absolute!important; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); white-space:nowrap}
.claves {font-size:.9rem; color:#4D6878} .claves i {display:inline-block; width:12px; height:12px; border-radius:50%; border:2px solid #2B4250; margin:0 6px 0 12px}
.claves .k-nevado {background:#fff} .claves .k-laguna {background:#3FA7D6} .claves .k-pueblo {background:#2B4250}
.punto-n {display:block; width:12px; height:12px; border-radius:50%}
.punto-n.verde {background:#7CB9A4} .punto-n.ambar {background:#EBC46A} .punto-n.rojo {background:#CF7187}
header[data-testid="stHeader"] {background:transparent}
.block-container {position:relative; padding:2.2rem clamp(1rem,3vw,3.5rem) 3rem; max-width:min(1760px,100%)}
.marca {font-family:'Merienda',cursive; font-weight:700; font-size:2.2rem; line-height:1; color:#2C5871}
.bajada {color:#4D6878; margin-top:4px}
.cielo {position:relative; overflow:hidden; border-radius:28px; padding:22px 20px 96px; isolation:isolate; border:1px solid #ffffff; box-shadow:0 10px 28px rgba(60,105,130,.14)}
.cielo.verde {background:linear-gradient(170deg,#EAF6F1,#BFE0D4); color:#1F4D40}
.cielo.ambar {background:linear-gradient(170deg,#FFF7E3,#F5DCA0); color:#5A4310}
.cielo.rojo {background:linear-gradient(170deg,#F4EDF6,#EFC3CE); color:#742A41}
.cielo::before {content:""; position:absolute; left:0; right:0; bottom:8px; height:84px; background:__NEVADOS__ center/100% 100%; z-index:-1}
.cielo::after {content:""; position:absolute; left:0; right:0; bottom:0; height:8px; background:__PALLAY__ repeat-x}
.cielo .estado {display:inline-block; border-radius:99px; padding:4px 14px; font-weight:800; background:#ffffffcc}
.cielo .grados {font-family:'Lexend',sans-serif; font-weight:700; font-size:clamp(4.2rem,22vw,6.2rem); line-height:1.05; margin:8px 0 0; white-space:nowrap}
.cielo .cuando {font-weight:600}
.cielo .dec {font-size:1.25rem; font-weight:700; line-height:1.4; margin-top:12px; max-width:26ch}
.cielo.chico {padding:16px 16px 48px; border-radius:20px}
.cielo.chico .grados {font-size:3rem}
.cielo.chico .dec {font-size:1.05rem}
.cielo.rojo i {position:absolute; top:-14px; width:7px; height:7px; border-radius:50%; background:#fff; z-index:-1; animation:caer 9s linear infinite}
@keyframes caer {to {transform:translate(14px,380px)}}
.titulo-noche {font-weight:700; font-size:1.05rem; color:#2C5871; margin:16px 0 8px}
.stMarkdown ul.noche {display:grid; grid-template-columns:repeat(3,1fr); gap:8px; list-style:none; padding:0; margin:0}
.stMarkdown ul.noche li {margin:0; padding:8px 4px; text-align:center; border-radius:14px; background:#fff; border:1px solid #D8E8F0; border-top:6px solid; line-height:1.35}
.noche span, .noche small {display:block; font-size:.85rem; color:#3F5A6B} .noche b {display:block; font:700 1.5rem 'Lexend',sans-serif; color:#2B4250}
.stMarkdown ul.noche li.verde {border-top-color:#7CB9A4} .stMarkdown ul.noche li.ambar {border-top-color:#EBC46A} .stMarkdown ul.noche li.rojo {border-top-color:#CF7187}
.stMarkdown ul.noche li.min {background:#E3F0F7; border-left-color:#2C5871; border-right-color:#2C5871; border-bottom-color:#2C5871}
.noche .min small {font-weight:700; color:#2C5871}
.puntos .verde {background:#7CB9A4} .puntos .ambar {background:#EBC46A} .puntos .rojo {background:#CF7187}
.linea {display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin:14px 0 4px; background:#ffffffb3; border-radius:16px; padding:10px 14px} .linea b {white-space:nowrap}
.puntos span {display:inline-block; width:12px; height:12px; border-radius:50%; margin:0 6px 0 14px}
.fuentes {background:#ffffffd9; border-radius:18px; padding:12px 14px; font-size:.92rem; line-height:1.6; color:#3F5A6B}
.stButton button, .stDownloadButton button, .stLinkButton a {width:100%; min-height:48px; border-radius:99px}
[role="radiogroup"] button {min-height:44px; background-color:#fff}
[role="radiogroup"] button[aria-checked="true"] {background-color:#D5E8F2}
[data-testid="stToggle"], [data-testid="stCheckbox"] {background:#ffffffd9; border-radius:99px; padding:6px 12px}
[data-testid="stExpander"] details {background:#ffffffcc; border-radius:16px}
.consejo {background:#fff; border:1px solid #D8E8F0; border-left:10px solid; border-radius:16px; padding:12px 16px; margin:10px 0}
.consejo > div {font-weight:700; color:#2C5871; font-size:.95rem} .stMarkdown .consejo p {font-size:1.2rem; line-height:1.45; margin:4px 0 0; color:#2B4250}
.consejo.verde {border-left-color:#7CB9A4} .consejo.ambar {border-left-color:#EBC46A} .consejo.rojo {border-left-color:#CF7187}
.stMarkdown ol.avisar {list-style:none; padding:0; margin:0}
.stMarkdown ol.avisar li {display:flex; justify-content:space-between; align-items:center; gap:10px; margin:0 0 8px; padding:10px 14px; background:#fff; border:1px solid #D8E8F0; border-left:8px solid; border-radius:14px}
.stMarkdown ol.avisar li.rojo {border-left-color:#CF7187} .stMarkdown ol.avisar li.ambar {border-left-color:#EBC46A}
.avisar small {display:block; color:#4D6878} .avisar span {font:700 1.3rem 'Lexend',sans-serif; white-space:nowrap}
.stMarkdown table.proximas {width:100%; background:#fff; border-collapse:collapse; margin-bottom:14px}
.stMarkdown .proximas th, .stMarkdown .proximas td {border:1px solid #E4EEF4; padding:8px; text-align:center}
.stMarkdown .proximas thead th {background:#E3F0F7; color:#2C5871; font-size:.85rem} .stMarkdown .proximas tbody th {text-align:left}
.cielo .espera {font-size:1.1rem; line-height:1.45; margin-top:12px; max-width:30ch}
.cielo .dec > span {display:block; font-size:.9rem; font-weight:800; border-top:2px solid #ffffff; padding-top:10px; margin-bottom:2px}
.stMarkdown dl.cifras {display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin:0}
.stMarkdown .cifras div {background:#fff; border:1px solid #D8E8F0; border-radius:14px; padding:8px 12px}
.stMarkdown .cifras dt {font-weight:400; font-size:.82rem; color:#3F5A6B} .stMarkdown .cifras dd {margin:0; font:700 1.25rem 'Lexend',sans-serif; color:#2B4250}
.nota-cifras {font-size:.82rem; color:#4D6878}
.st-key-dias [role="radiogroup"] {gap:8px; flex-wrap:nowrap}
.st-key-dias [role="radiogroup"] button {flex:1; flex-direction:column; min-height:112px; padding:8px 4px; border-radius:16px!important; margin:0!important; border:1px solid #D8E8F0!important}
.st-key-dias [role="radiogroup"] button[aria-checked="true"] {border:2px solid #3D7391!important}
.st-key-dias [role="radiogroup"] button p {white-space:pre-line; text-align:center; line-height:1.4; font-size:.88rem}
.panel {background:#fff; border:1px solid #D8E8F0; border-radius:16px; padding:8px 0 4px; margin:0 0 6px}
.st-key-tabs-hora, .st-key-tabs-tabla {margin-bottom:-14px}
.panel .desliza {overflow-x:auto; padding:0 4px} .panel svg {display:block; width:100%; min-width:560px; height:auto}
.panel text {text-anchor:middle; fill:#2B4250; font:500 13px 'Lexend',sans-serif} .panel text.h {fill:#4D6878; font-size:12px}
.panel .area {fill:#BFDCEA; fill-opacity:.6} .panel .trazo {fill:none; stroke:#3D7391; stroke-width:2.5}
.panel .guia {stroke:#E4EEF4} .panel .cero {stroke:#B4506A; stroke-width:1.5; stroke-dasharray:5 4}
.panel small {display:block; padding:4px 12px 0; color:#4D6878} .panel small i {display:inline-block; width:20px; border-top:2px dashed #B4506A; margin:0 6px 4px 0}
.grafica {background:#fff; border:1px solid #D8E8F0; border-radius:16px; padding:12px 14px; margin-bottom:12px} .grafica small {color:#4D6878}
.apilada {display:flex; height:22px; border-radius:99px; overflow:hidden; background:#EEF5F9}
.apilada i.rojo, .barras i.rojo, .ley i.rojo {background:#CF7187} .apilada i.ambar, .barras i.ambar, .ley i.ambar {background:#EBC46A} .apilada i.verde, .barras i.verde, .ley i.verde {background:#7CB9A4}
.stMarkdown ul.ley {display:flex; flex-wrap:wrap; gap:4px 14px; list-style:none; padding:0; margin:8px 0} .ley li {margin:0} .ley i {display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px}
.stMarkdown ul.barras, .stMarkdown ul.noches-g {list-style:none; padding:0; margin:0}
.stMarkdown .barras li {display:grid; grid-template-columns:minmax(0,34%) 1fr 3.4em; align-items:center; gap:8px; margin:0 0 6px}
.barras .n {font-size:.9rem; line-height:1.2; overflow-wrap:break-word} .barras b {font:700 .92rem 'Lexend',sans-serif; text-align:right}
.barras .pista {position:relative; height:18px; background:#F2F7FA; border-radius:4px}
.barras i {position:absolute; top:2px; bottom:2px; min-width:3px; border-radius:3px}
.barras s {position:absolute; top:-3px; bottom:-3px; border-left:2px solid #2B4250} .barras s.cuatro {border-left:1px dashed #6B8796}
.stMarkdown .noches-g li {margin:0 0 10px} .noches-g li > div:first-child {display:flex; justify-content:space-between; margin-bottom:3px}
/* navegación como en los bocetos: opción activa en rosado */
button[data-variant="segmented_control"][aria-checked="true"] {background:#EFE0E7!important; border-color:#C23F5C!important; color:#B02F4C!important}
button[data-variant="segmented_control"][aria-checked="true"] p {color:#B02F4C!important; font-weight:700}
[class*="st-key-fechas"] [role="radiogroup"] > div, .st-key-nav [role="radiogroup"] {flex-wrap:nowrap}
.st-key-nav button {flex:1; min-height:52px; padding:4px!important}
[class*="st-key-fechas"] [role="radiogroup"] {gap:8px}
[class*="st-key-fechas"] button {flex:1; min-height:66px; border-radius:14px!important; margin:0!important; border:1px solid #D8E8F0!important}
[class*="st-key-fechas"] button p {white-space:pre-line; text-align:center; font-weight:700; line-height:1.35}
.st-key-barra {align-items:flex-end}
.st-key-barra [data-testid="stHorizontalBlock"] {width:fit-content; margin-left:auto; gap:0; align-items:center; background:#F7FAFCe6; border-radius:0 0 22px 22px; padding:6px 14px; box-shadow:0 2px 10px #2b425018}
.st-key-barra [data-testid="stColumn"] {width:auto!important; flex:0 0 auto!important; min-width:0!important}
.st-key-barra button[data-variant="segmented_control"] {background:transparent!important; border:0!important; box-shadow:none!important; padding:4px 10px!important; min-height:0!important}
.st-key-barra button[data-variant="segmented_control"] p {color:#4D6878!important; font-weight:500}
.st-key-barra button[data-variant="segmented_control"][aria-checked="true"] {background:transparent!important; border:0!important}
.st-key-barra button[data-variant="segmented_control"][aria-checked="true"] p {color:#2B4250!important; font-weight:800}
.st-key-barra [data-testid="stColumn"]:last-child {border-left:1.5px solid #2B4250; margin-left:8px; padding-left:4px}
.st-key-barra [data-testid="stSelectbox"] {width:74px}
.st-key-barra [data-baseweb="select"] > div {background:transparent!important; border:0!important; box-shadow:none!important; min-height:0!important}
.st-key-tabs-hora [role="radiogroup"] button, .st-key-tabs-tabla [role="radiogroup"] button {border-radius:12px 12px 0 0!important; border-bottom:0!important; margin-right:2px!important; margin-bottom:-2px!important; position:relative; z-index:2}
.st-key-tabs-hora [role="radiogroup"] button[aria-checked="true"], .st-key-tabs-tabla [role="radiogroup"] button[aria-checked="true"] {background:#fff!important; border-color:#C9DCE7!important; color:#2B4250!important}
.st-key-tabs-hora [role="radiogroup"] button[aria-checked="true"] p, .st-key-tabs-tabla [role="radiogroup"] button[aria-checked="true"] p {color:#2B4250!important}
.paisaje-muni {height:150px; border-radius:6px; background:__MUNI__ center/cover no-repeat; margin:4px 0 10px}
.cielo .datos {position:absolute; left:12px; right:12px; bottom:16px; display:flex; justify-content:space-around; flex-wrap:wrap; gap:2px 10px; color:#2B4250; font-size:.84rem; line-height:1.3; text-shadow:0 0 6px #fff,0 0 3px #fff; z-index:1}
.cielo .datos div {text-align:center}
.panel .ahora {fill:#3D7391}
.letra {font:800 3rem 'Lexend',sans-serif; color:transparent; -webkit-text-stroke:2px #2B4250; line-height:1}
.desliza-tabla {overflow-x:auto; background:#fff; border:2px solid #C9DCE7; border-radius:0 12px 12px 12px}
.stMarkdown table.pueblos {width:100%; border-collapse:collapse; font-size:.82rem; margin:0}
.stMarkdown .pueblos th, .stMarkdown .pueblos td {border:0; border-bottom:1px solid #E4EEF4; padding:7px 8px; text-align:left; vertical-align:middle}
.pueblos th small {display:block; font-weight:400; color:#4D6878; font-size:.72rem} .pueblos thead th {color:#2C5871; font-size:.74rem}
.rango {display:block; position:relative; width:90px; height:6px; background:#EEF5F9; border-radius:9px; margin-top:3px}
.rango i {position:absolute; top:0; bottom:0; border-radius:9px; background:linear-gradient(90deg,#7FC4D9,#F2C9A0)}
.chip {display:inline-block; border-radius:99px; padding:3px 10px; font-weight:700; font-size:.76rem; color:#23343F; white-space:nowrap}
.chip.verde {background:#BFE0D4} .chip.ambar {background:#F6DE9E} .chip.rojo {background:#EDB6C3}
.riesgo-hoy .chip {white-space:normal; font-size:.9rem; padding:6px 14px}
.stMarkdown ul.consejos {list-style:none; padding:0; margin:0; display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:8px}
.stMarkdown .consejos li {margin:0; background:#DCEAF1; border-radius:14px; padding:10px 14px} .stMarkdown .consejos p {margin:4px 0 0; font-size:.9rem}
.malla {background:#0d1b2a; border-radius:8px; padding:12px; display:grid; grid-template-columns:1fr 1fr; gap:14px}
.malla figure {margin:0} .malla figcaption {color:#fff; font-size:.76rem; font-weight:700; margin-bottom:6px} .malla svg {width:100%; height:auto; display:block}
.dato-malla {background:#DCEAF1; border-radius:14px; padding:10px 14px; text-align:center; font-weight:700; color:#2C5871}
[data-testid="stBaseLinkButton-primary"] {background:#C23F5C!important; border-color:#C23F5C!important; color:#fff!important}
[data-testid="stBaseLinkButton-primary"] p {color:#fff!important}
[data-testid="stHeader"] {display:none}
[data-testid="stMainBlockContainer"] {padding-top:0!important}
.st-key-tabs-hora {margin-top:12px}
.st-key-barra {margin-top:-1rem}
[data-testid="stToggle"] {margin-top:22px}
.fuentes {margin-top:30px}
.titulo-noche {margin-top:18px}
.st-key-detalle {background:#E4EEF5; border-radius:20px; padding:6px 16px 12px; margin:28px 0 24px; border:1px solid #C9DCE7}
.st-key-detalle .titulo-noche {font-size:1.2rem; margin-top:10px}
.st-key-detalle .consejos li {background:#ffffffd9}
.subtitulo {font-weight:700; font-size:1.02rem; color:#2C5871; margin:6px 0 0}
.contadores {display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:8px 0 12px}
.cont {background:#fff; border:1px solid #D8E8F0; border-top:6px solid #7CB9A4; border-radius:18px; padding:8px 6px 10px; text-align:center; box-shadow:0 4px 14px rgba(60,105,130,.08)}
.cont.rojo {border-top-color:#CF7187} .cont.ambar {border-top-color:#EBC46A}
.cont b {display:block; font-family:'Lexend',sans-serif; font-size:clamp(1.7rem,5vw,2.3rem); color:#2B4250; line-height:1.15}
.cont span {font-weight:700; font-size:.92rem; color:#4D6878}
@media (min-width:900px) {.paisaje {height:clamp(170px,17vw,300px); background-size:cover} .paisaje-muni {height:clamp(170px,20vw,340px); background-size:cover} .st-key-dias button p {font-size:1rem}}
@media (min-width:900px) {.desliza-tabla {max-height:620px; overflow-y:auto}} @media (min-width:1300px) {.desliza-tabla {max-height:760px}}
[data-testid="stExpander"] {margin-top:18px}
.titulo-noche {margin-top:26px; margin-bottom:8px}
.st-key-nav {margin-top:8px; margin-bottom:6px}
[class*="st-key-fechas"] {margin:10px 0 6px}
[data-testid="stColumn"] [data-testid="stVerticalBlock"] {gap:.9rem}
/* escala tipográfica: mínimo 13 px, subtítulos 17-19 px; espacios en múltiplos de 4 */
.panel .desliza svg {width:100%; height:auto; margin:0 auto}
.panel .desliza {padding:4px 8px 0; scrollbar-width:thin}
.panel text {font-size:13px} .panel text.h {font-size:13px; font-weight:600}
.panel small, .grafica small, .nota-cifras {font-size:.88rem; line-height:1.5}
.panel small {padding:8px 16px 8px}
.grafica {border-radius:18px; padding:16px 18px; margin-bottom:16px; box-shadow:0 1px 0 #D8E8F0}
.apilada {height:26px}
.stMarkdown ul.ley {gap:6px 18px; margin:12px 0 8px; font-size:.95rem}
.stMarkdown .barras li {gap:12px; margin:0 0 10px; grid-template-columns:minmax(0,32%) 1fr 3.6em}
.barras .pista {height:20px; border-radius:99px} .barras .pista i {border-radius:99px}
.barras .n {font-size:.95rem} .barras b {font-size:1rem}
.stMarkdown table.pueblos {font-size:.92rem}
.stMarkdown .pueblos th, .stMarkdown .pueblos td {padding:10px 10px}
.pueblos th small {font-size:.8rem} .pueblos thead th {font-size:.82rem; letter-spacing:.02em}
.chip {font-size:.84rem; padding:4px 12px}
.tabla td.num {font-size:.98rem} .tabla tbody th small {font-size:.84rem} .stMarkdown .tabla thead th {font-size:.86rem}
.noche span, .noche small {font-size:.92rem} .stMarkdown .cifras dt {font-size:.9rem} .stMarkdown .cifras dd {font-size:1.3rem}
.malla figcaption {font-size:.88rem; margin-bottom:8px}
.cont span {font-size:.98rem} .claves {font-size:.95rem}
.stMarkdown .consejos p {font-size:1rem; line-height:1.5} .stMarkdown .consejos li {padding:12px 16px}
.titulo-noche {font-size:1.15rem; margin:24px 0 12px} .subtitulo {font-size:1.15rem; margin:12px 0 4px}
.stMarkdown .proximas thead th {font-size:.9rem}
.cielo .datos {font-size:.92rem}
.desliza-tabla {margin-bottom:16px; border-radius:16px} .stMarkdown .pueblos thead th {background:#fff; box-shadow:0 1px 0 #C9DCE7}
@media (min-width:900px) {.desliza-tabla thead th {position:sticky; top:0; z-index:2}}
.ficha-pasos {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:8px 0 20px; padding:0; list-style:none}
.stMarkdown .ficha-pasos li {margin:0; background:#fff; border:1px solid #D8E8F0; border-radius:18px; padding:16px; position:relative}
.ficha-pasos .n {display:inline-flex; width:28px; height:28px; border-radius:50%; background:#3D7391; color:#fff; font:700 .9rem 'Lexend',sans-serif; align-items:center; justify-content:center; margin-bottom:8px}
.ficha-pasos b {display:block; color:#2C5871; font-size:1.02rem; margin-bottom:4px} .ficha-pasos span {font-size:.92rem; line-height:1.45; color:#3F5A6B}
.ficha-cifras {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:8px 0 20px}
.ficha-cifras div {background:#DCEAF1; border-radius:16px; padding:12px 14px} .ficha-cifras span {display:block; font-size:.86rem; color:#3F5A6B; line-height:1.3}
.ficha-cifras b {display:block; font:700 1.25rem 'Lexend',sans-serif; color:#2B4250; margin-top:2px}
.ficha-limites {background:#FFF6DC; border-left:6px solid #EBC46A; border-radius:14px; padding:14px 18px; margin:8px 0 16px; font-size:.95rem; line-height:1.55; color:#4A3D14}
@media (max-width:900px) {.ficha-pasos {grid-template-columns:repeat(2,minmax(0,1fr))}} @media (max-width:520px) {.ficha-pasos {grid-template-columns:1fr}}
.stMarkdown table.vars {width:100%; table-layout:auto; border-collapse:separate; border-spacing:0; background:#fff; border:1px solid #D8E8F0; border-radius:16px; overflow:hidden; margin:8px 0 20px}
.stMarkdown .vars th, .stMarkdown .vars td {border:0; border-bottom:1px solid #E4EEF4; padding:12px 14px; text-align:left; font-size:.95rem; line-height:1.4}
.stMarkdown .vars tr:last-child th, .stMarkdown .vars tr:last-child td {border-bottom:0} .vars th {color:#2C5871; white-space:nowrap} .vars td.u {font-family:'Lexend',sans-serif; color:#3F5A6B; white-space:nowrap}
@media (max-width:520px) {.stMarkdown .vars th {white-space:normal}}
.g-card {background:#fff; border:1px solid #D8E8F0; border-radius:20px; padding:18px 20px 16px; margin:0 0 20px; box-shadow:0 2px 10px #2B425010; height:calc(100% - 20px)}
.g-t {font:700 1.12rem 'Lexend',sans-serif; color:#2C5871; margin:0 0 10px}
.g-n {font-size:.9rem; line-height:1.5; color:#5B7585; margin:12px 2px 0}
.g-ley {display:flex; flex-wrap:wrap; gap:6px 16px; font-size:.88rem; color:#3F5A6B; margin:0 0 8px}
.g-ley span {display:inline-flex; align-items:center; gap:6px} .g-ley i {width:14px; height:14px; border-radius:4px; display:inline-block}
.g-svg {overflow-x:auto; padding:0} .g-svg svg {display:block; height:auto; font-family:inherit}
.g-svg text {font-family:'Nunito',system-ui,sans-serif}
.g-svg {scrollbar-width:thin; scrollbar-color:#9FB6C4 transparent; padding-bottom:6px}
.g-dato {font-size:1rem; line-height:1.5; color:#2B4250; margin:0 0 10px; background:#F3F8FB; border-radius:12px; padding:10px 14px} .g-dato b {color:#2C5871}
.stSelectbox [data-testid="stWidgetLabel"] p {font-weight:800; font-size:1.1rem; color:#2C5871}
.st-key-barra [data-testid="stWidgetLabel"] p {font-size:inherit; font-weight:inherit}
[class*="st-key-clic-"] {position:absolute!important; left:-9999px; width:1px; height:1px; overflow:hidden; opacity:0}
/* ===== Ciudadano rediseñado: tarjetas ===== */
.c-titulo {font:800 clamp(1.7rem,3.2vw,2.3rem)/1.2 'Nunito',sans-serif; color:#16365C; margin:22px 0 2px}
.c-subtitulo {font-size:clamp(1rem,1.6vw,1.2rem); color:#5B7585; margin:0 0 18px}
.insignia {display:inline-block; font-weight:800; font-size:1rem; padding:6px 18px; border-radius:12px; margin:6px 0 8px}
.n-rojo .insignia {background:#F7C9D2; color:#8E1F3D} .n-ambar .insignia {background:#FBE3A6; color:#6B4A07} .n-verde .insignia {background:#BFE8D2; color:#12583A}
.c-helada {display:grid; grid-template-columns:1.5fr 1fr 1.1fr; align-items:center; border-radius:22px; border:2px solid; padding:20px 8px; margin:12px 0 18px; box-shadow:0 2px 12px #16365C10}
.c-helada.n-rojo {background:#FDECEF; border-color:#E8909F} .c-helada.n-ambar {background:#FFF6DC; border-color:#E9C46A} .c-helada.n-verde {background:#E8F6EE; border-color:#8CCDAA}
.c-helada > div {display:flex; align-items:center; gap:16px; padding:4px 22px} .c-helada > div + div {border-left:1.5px solid #16365C1F}
.ch-ico {display:inline-flex; width:84px; height:84px; flex:none; border-radius:50%; align-items:center; justify-content:center; background:#fff8}
.n-rojo .ch-ico {color:#D9546E} .n-ambar .ch-ico {color:#D9921C} .n-verde .ch-ico {color:#2E9A68}
.c-helada h2 {font:800 clamp(1.15rem,2vw,1.6rem)/1.2 'Nunito',sans-serif; color:#16365C; margin:0; padding:0} .c-helada p {margin:0; color:#3F5A6B; font-size:1.02rem; line-height:1.35}
.ch-med .ic, .ch-der .ic {color:#16365C; flex:none} .ch-med small {display:block; font-size:1.05rem; color:#3F5A6B}
.ch-med b {font:700 clamp(2.1rem,4vw,3.1rem)/1.05 'Lexend',sans-serif; color:#16365C; white-space:nowrap} .ch-der b {display:block; font-size:1.25rem; color:#16365C; margin-bottom:4px}
.c-datos {margin:-8px 4px 16px; color:#5B7585; font-size:.98rem} .c-datos b {color:#16365C}
.c-card {background:#ffffffD9; border:1px solid #D8E6EF; border-radius:22px; padding:20px 22px; margin:0 0 18px; box-shadow:0 2px 12px #16365C0D}
.lab-g h3 {font-size:1.05rem !important; margin-bottom:8px !important}
.c-card h3 {font:800 1.3rem 'Nunito',sans-serif; color:#16365C; margin:0 0 14px} .c-sub {color:#5B7585; margin:-8px 0 8px; font-size:1rem}
.c-acciones {display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px}
.acc {display:flex; align-items:center; gap:16px; border-radius:18px; padding:16px 18px}
.acc.verde {background:#E3F4E8} .acc.azul {background:#E2EEFB} .acc.morado {background:#EDE7FA}
.acc-ico {display:inline-flex; width:62px; height:62px; flex:none; border-radius:50%; background:#fff9; align-items:center; justify-content:center}
.acc.verde .acc-ico {color:#2E8B57} .acc.azul .acc-ico {color:#17608F} .acc.morado .acc-ico {color:#5B3FB0}
.acc b {display:block; font-size:1.15rem; line-height:1.25; color:#16365C; margin-bottom:4px} .acc p {margin:0; color:#4A6475; font-size:1rem; line-height:1.4}
.c-aviso {display:flex; align-items:center; gap:10px; background:#EAF0F7; border-radius:12px; padding:10px 14px; margin:14px 0 0; color:#4A6475; font-size:.98rem} .c-aviso .ic {color:#5B7585; flex:none}
.c-proximas {display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px}
.pn {display:flex; align-items:center; gap:16px; border-radius:18px; padding:16px 18px}
.pn.n-rojo {background:#FDE8EC} .pn.n-ambar {background:#FFF3D6} .pn.n-verde {background:#E3F4E8}
.pn-ico {display:inline-flex; width:66px; height:66px; flex:none; border-radius:50%; background:#fff9; align-items:center; justify-content:center}
.n-rojo .pn-ico {color:#D9546E} .n-ambar .pn-ico {color:#D9921C} .n-verde .pn-ico {color:#2E9A68}
.pn b {display:block; font-size:1.15rem; color:#16365C} .pn small {display:block; color:#4A6475; font-size:.98rem} .pn strong {display:block; font:700 2rem/1.15 'Lexend',sans-serif; color:#16365C; margin:2px 0}
.cg-cab {display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:8px}
.c-ley {display:flex; gap:20px; flex-wrap:wrap; color:#16365C; font-size:.98rem; align-items:center} .c-ley span {display:inline-flex; align-items:center; gap:8px}
.c-graf .g-svg {margin-top:4px}
.c-cmp {display:grid; grid-template-columns:1fr 1fr; border-radius:22px; border:2px solid; padding:18px 10px; height:100%; box-shadow:0 2px 12px #16365C10}
.c-cmp.n-rojo {background:#FDECEF; border-color:#E8909F} .c-cmp.n-ambar {background:#FFF6DC; border-color:#E9C46A} .c-cmp.n-verde {background:#E8F6EE; border-color:#8CCDAA}
.c-cmp .cm-izq {display:flex; flex-direction:column; align-items:center; text-align:center; padding:0 14px; gap:2px} .c-cmp .cm-izq h3 {margin:4px 0 0; font-size:1.5rem}
.c-cmp .cm-der {display:flex; flex-direction:column; justify-content:center; gap:18px; padding:0 14px; border-left:1.5px solid #16365C1F}
.cm-ico {display:inline-flex} .n-rojo .cm-ico {color:#D9546E} .n-ambar .cm-ico {color:#E39A00} .n-verde .cm-ico {color:#2E9A68}
.cm-izq small {color:#3F5A6B; font-size:1rem} .cm-t {font:700 clamp(2.2rem,4vw,3.2rem)/1.1 'Lexend',sans-serif; color:#16365C}
.cm-fila {display:flex; align-items:center; gap:12px; color:#16365C} .cm-fila small {display:block; color:#3F5A6B; font-size:1rem} .cm-fila b {font-size:1.2rem; line-height:1.25}
.c-banner {display:flex; align-items:center; justify-content:center; gap:14px; background:#D5E9F8; color:#16365C; border-radius:16px; padding:16px 20px; margin:16px 0; font-size:clamp(1.05rem,2vw,1.4rem); text-align:center}
.c-banner b {font-weight:800}
.letra-grande {font:700 clamp(2.6rem,6vw,4.2rem)/1 'Lexend',sans-serif; color:#16365C; border:2px solid #16365C; border-radius:10px; width:1.25em; height:1.25em; display:flex; align-items:center; justify-content:center; font-size:2.4rem; margin-top:26px}
.c-pie {text-align:center; color:#5B7585; font-size:.95rem; line-height:1.7; margin:22px 0 6px} .c-pie span + span::before {content:"|"; margin:0 14px; color:#9FB6C4}
.franja-pallay {height:20px; margin:18px -1rem 0; background:__PALLAY__ repeat-x; background-size:60px 20px; border-radius:2px}
.st-key-navc button {font-weight:700} .st-key-navc [role="radiogroup"] {max-width:760px; margin:0 auto}
@media (max-width:820px) {
  .c-helada {grid-template-columns:1fr; padding:16px 4px} .c-helada > div + div {border-left:0; border-top:1.5px solid #16365C1F; margin-top:10px; padding-top:14px}
  .ch-ico {width:64px; height:64px} .c-card {padding:16px 14px} .c-cmp {grid-template-columns:1fr} .c-cmp .cm-der {border-left:0; border-top:1.5px solid #16365C1F; margin-top:10px; padding-top:14px}
}

.m-kpis {display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:10px 0 16px}
.m-kpi {background:#fff; border-radius:16px; padding:14px 16px; box-shadow:0 2px 10px #16365C14; border-top:4px solid #17608F}
.m-kpi.rojo {border-top-color:#D9546E} .m-kpi.ambar {border-top-color:#E7A92F} .m-kpi.verde {border-top-color:#3FAE7A}
.m-kpi small {display:block; color:#5B7585; font-weight:700; font-size:.92rem} .m-kpi b {display:block; font:800 clamp(1.5rem,2.4vw,2rem)/1.2 'Lexend',sans-serif; color:#16365C} .m-kpi span {color:#5B7585; font-size:.9rem}
.m-cab {font:800 clamp(1.4rem,2.6vw,1.9rem)/1.2 'Nunito',sans-serif; color:#16365C; margin:18px 0 0; letter-spacing:.02em} .m-cab-sub {color:#5B7585; margin:0 0 6px}
.razones {list-style:none; padding:0; margin:0} .razones li {display:flex; gap:12px; align-items:flex-start; padding:10px 0; border-bottom:1px solid #E3EEF4; color:#16365C; line-height:1.45} .razones li:last-child {border-bottom:0}
.razones .ic {flex:none; margin-top:2px; color:#D9546E} .razones li.no .ic {color:#7CA08F}
.pasos {display:grid; grid-template-columns:repeat(3,1fr); gap:12px} .paso {background:#EEF5FA; border-radius:14px; padding:14px; color:#16365C} .paso b {display:block; margin-bottom:4px} .paso span {display:inline-flex; width:28px; height:28px; border-radius:50%; background:#17608F; color:#fff; align-items:center; justify-content:center; font-weight:800; margin-bottom:6px}
.prio1 {display:flex; flex-wrap:wrap; gap:16px; align-items:center; justify-content:space-between; background:#FDECEF; border:2px solid #E8909F; border-radius:20px; padding:18px 22px; margin:8px 0 14px}
.prio1 small {font-weight:800; letter-spacing:.06em; color:#9B3250} .prio1 h2 {margin:2px 0; font:800 clamp(1.8rem,3.4vw,2.6rem)/1.1 'Nunito',sans-serif; color:#16365C} .prio1 p {margin:0; color:#3F5A6B}
.prio1 .gran {font:800 2.6rem 'Lexend',sans-serif; color:#16365C}
.tabla-sencilla {width:100%; border-collapse:collapse; font-size:.98rem} .tabla-sencilla th {text-align:left; padding:8px 10px; background:#fff; border-bottom:2px solid #C9DCE7; color:#16365C} .tabla-sencilla td {padding:8px 10px; border-bottom:1px solid #E3EEF4} .tabla-sencilla td.n {text-align:right; font-variant-numeric:tabular-nums}
.lista-crit {margin:0; padding:0; list-style:none; display:grid; gap:8px} .lista-crit li {display:flex; justify-content:space-between; gap:10px; background:#fff; border-radius:12px; padding:10px 14px; border-left:6px solid #D9546E} .lista-crit li.ambar {border-left-color:#E7A92F} .lista-crit small {display:block; color:#5B7585}
@media (max-width:820px) {.m-kpis {grid-template-columns:repeat(2,1fr)} .pasos {grid-template-columns:1fr} .prio1 .gran {font-size:2rem}}

.c-acciones + .c-aviso, .c-acciones.dos + .c-aviso {margin-top:22px}
.c-graf svg {display:block; width:100%; max-width:880px; margin:0 auto}
@media (max-width:520px) {
  [class*="st-key-fechas"] [role="radiogroup"] {gap:6px}
  [class*="st-key-fechas"] button {min-height:76px; height:auto; padding:6px 4px!important}
  [class*="st-key-fechas"] button p {font-size:.8rem; line-height:1.3; overflow-wrap:anywhere}
  [class*="st-key-fechas"] button [data-testid="stIconMaterial"] {display:none}
}

/* Avisar (Municipio) */
.st-key-prioc, .st-key-msgcard {background:#fff; border-radius:18px; padding:14px 18px; box-shadow:0 2px 12px #16365C14; margin:6px 0 14px}
.st-key-prioc {border:2px solid #E8909F; background:#FFF8F9}
.prio-in small {font-weight:800; letter-spacing:.05em; color:#B33A55; font-size:.85rem} .prio-in h2 {margin:2px 0; font:800 clamp(1.6rem,3vw,2.2rem)/1.1 'Nunito',sans-serif; color:#16365C} .prio-in p {margin:2px 0; color:#3F5A6B}
.prio-est {text-align:right; margin-bottom:8px}
.cob-av {text-align:center; margin:4px 0 10px} .cob-av b {display:block; font-size:.95rem; color:#16365C} .cob-av svg {width:120px; height:auto} .cob-av small {display:block; color:#4D6878}
.tabla-av th, .tabla-av td {white-space:nowrap; padding:7px 6px} .tabla-av td:nth-child(2) {white-space:normal}
.st-key-msgcard [data-testid="stColumn"] button, .st-key-msgcard [data-testid="stColumn"] a {padding:4px 6px !important; min-height:2.3rem} .st-key-msgcard [data-testid="stColumn"] p {font-size:.78rem; white-space:normal; line-height:1.15}
@media (max-width:700px) {
 .tabla-av {font-size:.8rem} .tabla-av th, .tabla-av td {padding:6px 4px} .tabla-av .pill {font-size:.72rem; padding:2px 6px}
 .st-key-prioc {padding:12px} .prio-est {text-align:left}
 .st-key-msgcard {padding:12px}
}

/* Municipio: rediseño según las imágenes */
.m-banner {background:#fff; border-left:6px solid #E7C15A; border-radius:12px; padding:12px 18px; margin:0 0 12px; box-shadow:0 2px 10px #16365C14; color:#2B4250}
.m-act {text-align:right; font-size:.8rem; color:#4D6878; margin-bottom:6px}
.m-kpis2 {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:0 0 14px}
.m-kpi2 {display:flex; gap:14px; align-items:center; border-radius:14px; padding:12px 18px; border:1px solid #DCE8F0; min-width:0}
.m-kpi2 small {display:block; font-weight:700; line-height:1.25} .m-kpi2 b {display:block; font:800 clamp(1.4rem,2.3vw,2rem)/1.15 'Nunito',sans-serif; overflow-wrap:anywhere}
.m-kpi2 .k-ic {flex:none; display:flex}
.m-kpi2.rojo {background:#FDECEF; border-color:#F3C2CC; color:#B33A55} .m-kpi2.ambar {background:#FFF6DF; border-color:#F2D78F; color:#B7790B}
.m-kpi2.verde {background:#E8F6EE; border-color:#BFE3CF; color:#1F6B47} .m-kpi2.azul {background:#E8F2FA; border-color:#C5DDEE; color:#16365C} .m-kpi2.blanco {background:#fff; color:#16365C}
.m-kpis2.lab .m-kpi2 b, .m-kpis2.av .m-kpi2 b {font-size:clamp(1.3rem,2vw,1.8rem)} .m-kpis2.lab .m-kpi2 small {font-weight:600; color:#3F5A6B}
.fila-t {display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap} .fila-t a {font-size:.85rem; color:#17608F; font-weight:700}
.chip-s {font-size:.78rem; background:#E8F2FA; color:#17608F; border-radius:99px; padding:3px 10px; font-weight:700; display:inline-flex; gap:5px; align-items:center; text-transform:none; letter-spacing:0}
.chip-ambar {background:#FFF0C9; color:#7A5200; border-radius:99px; padding:3px 12px; font-size:.78rem; font-weight:800; text-transform:none; letter-spacing:0}
.lv-ic {display:inline-flex; vertical-align:middle} .lv-ic.rojo {color:#D9546E} .lv-ic.ambar {color:#E7A92F} .lv-ic.verde {color:#3FAE7A}
.tabla-prio td, .tabla-prio th {padding:7px 4px; white-space:nowrap; font-size:.82rem}
.st-key-prioritarias .desliza-tabla {overflow-x:auto}
.seg .seg-t {display:flex; gap:12px; align-items:center} .seg h3 {margin:0 !important} .seg p {margin:2px 0}
.seg-b {display:flex; align-items:center; gap:12px; margin:10px 0 6px} .barra-p {flex:1; height:14px; border-radius:99px; background:#E3EEF4; overflow:hidden} .barra-p i {display:block; height:100%; background:#5DB78F; border-radius:99px}
.seg-n {display:flex; gap:8px; color:#4D6878; font-size:.88rem; align-items:flex-start} .enlace-sen {text-align:right; margin:6px 0 0} .enlace-sen a {color:#17608F; font-weight:700}
.fila-tabla {display:grid; grid-template-columns:1.5fr 1fr 1fr 1fr 1.5fr; gap:8px; align-items:center; padding:9px 10px; border-bottom:1px solid #E3EEF4; font-size:.95rem; color:#16365C}
.fila-tabla.cab {background:#EEF4F8; border-radius:8px; font-weight:800; font-size:.88rem; border:0} .fila-tabla.sola {grid-template-columns:1fr; text-align:center}
.st-key-tablaloc [data-testid="stHorizontalBlock"] {flex-wrap:nowrap !important} .st-key-tablaloc [data-testid="stColumn"] {min-width:0 !important}
.st-key-tablaloc button p {font-size:.85rem}
@media (max-width:700px) {.st-key-tablaloc {overflow-x:auto} .st-key-tablaloc [data-testid="stVerticalBlock"] {min-width:640px}}
.pag-n {display:flex; gap:6px; justify-content:center} .pag-n span {min-width:30px; height:30px; border-radius:8px; display:flex; align-items:center; justify-content:center; border:1px solid #C9DCE7; font-weight:700; color:#16365C}
.pag-n span.on {background:#17608F; color:#fff; border-color:#17608F}
.sb2 {display:flex; height:22px; border-radius:99px; overflow:hidden; margin:10px 0} .sb2 i {display:block; height:100%} .sb2 i.rojo, .sb2-ley i.rojo {background:#E27C93} .sb2 i.ambar, .sb2-ley i.ambar {background:#EBC46A} .sb2 i.verde, .sb2-ley i.verde {background:#7CB9A4}
.sb2-ley {display:flex; gap:6px 18px; flex-wrap:wrap; font-weight:700; color:#16365C} .sb2-ley span {display:inline-flex; gap:6px; align-items:center} .sb2-ley i {width:14px; height:14px; border-radius:50%; display:inline-block}
.sb2-nota {color:#4D6878; font-size:.88rem; margin:8px 0} .sb2-k {display:grid; grid-template-columns:1fr 1fr; gap:10px} .sb2-k div {border:1px solid #DCE8F0; border-radius:12px; padding:10px 14px; background:#fff}
.sb2-k small {display:block; color:#4D6878} .sb2-k b {font:800 1.6rem Nunito,sans-serif; color:#16365C}
.enlace-pie {color:#17608F; font-weight:700; text-decoration:underline; font-size:.92rem}
.st-key-pie-res {margin-top:6px}
.pasos-av {display:flex; align-items:center; gap:10px; margin:2px 0 12px; color:#16365C; font-weight:700; flex-wrap:wrap} .pasos-av hr {flex:1; min-width:30px; border:0; border-top:2px solid #C9DCE7; margin:0}
.pasos-av i {display:inline-flex; width:28px; height:28px; border-radius:50%; background:#17608F; color:#fff; align-items:center; justify-content:center; font-style:normal; margin-right:8px} .pasos-av .on i {background:#D9546E} .pasos-av .on {color:#D9546E}
.caja-nv {display:grid; grid-template-columns:auto 1.2fr 1fr 1fr; gap:12px; align-items:center; border-radius:12px; padding:12px 16px; margin:8px 0 12px}
.caja-nv.rojo {background:#FDE8EC; color:#B33A55} .caja-nv.ambar {background:#FFF3D6; color:#9A6A00} .caja-nv small {display:block; font-weight:600; color:#3F5A6B} .caja-nv div b {font:800 1.3rem Nunito,sans-serif; color:#16365C} .caja-nv .cn {font-size:1.1rem}
@media (max-width:700px) {.caja-nv {grid-template-columns:auto 1fr; } .caja-nv div {grid-column:span 1}}
.nota-app {display:flex; gap:8px; align-items:center; background:#EEF4F8; border-radius:10px; padding:8px 12px; color:#3F5A6B; font-size:.88rem}
.m-sub-s {margin:-6px 0 8px; color:#4D6878} .tabla-hist td, .tabla-hist th {padding:6px 4px; font-size:.78rem} .tabla-hist td.n {white-space:normal; word-break:break-word}
.st-key-av-lista button p, .st-key-av-lista [data-testid="stSegmentedControl"] p {font-size:.82rem}
.st-key-av-lista [data-testid="stRadio"] [role="radiogroup"] {gap:8px} .st-key-av-lista [data-testid="stRadio"] label {border:1px solid #DCE8F0; border-radius:12px; padding:8px 12px; background:#fff; width:100%}
.st-key-av-lista [data-testid="stRadio"] label:has(input:checked) {border:2px solid #E8909F; background:#FFF3F5}
.met ul {margin:0; padding-left:18px} .met li {margin:6px 0; font-size:.92rem; color:#2B4250}
.pasos3 {grid-template-columns:repeat(3,minmax(0,1fr)) !important} @media (max-width:700px) {.pasos3 {grid-template-columns:1fr !important}}
.mapeo-vacio {text-align:center; color:#2B4250; margin:30px 10px}
.st-key-fechas-m button {min-height:44px}
@media (max-width:900px) {.m-kpis2 {grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:480px) {.m-kpi2 {padding:10px 12px; gap:10px} .m-kpi2 .k-ic svg {width:30px; height:30px}}

.m-head {display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; margin-top:6px}
.m-chip {display:inline-flex; align-items:center; gap:8px; background:#fff; border:1px solid #D8E8F0; border-radius:14px; padding:9px 16px; font-weight:700; color:#16365C; margin-top:18px; box-shadow:0 1px 6px #16365C14}
.st-key-mapacard, .st-key-mapeo, .st-key-prioritarias, .st-key-tablaloc, .st-key-superficie, .st-key-av-lista, .st-key-av-mapa, .st-key-av-prep, .st-key-av-hist {background:#fff; border-radius:18px; padding:14px 16px 8px; box-shadow:0 2px 12px #16365C14; margin:6px 0 14px}
.m-card-t {font:800 1.15rem 'Nunito',sans-serif; letter-spacing:.02em; color:#16365C; margin:0 0 10px; text-transform:uppercase}
.pill {display:inline-block; border-radius:99px; padding:3px 12px; font-weight:800; font-size:.88rem; white-space:nowrap}
.pill.rojo {background:#FDE0E6; color:#9B3250} .pill.ambar {background:#FFF0C9; color:#7A5200} .pill.verde {background:#DDF3E6; color:#1F6B47} .pill.gris {background:#E8EEF2; color:#3F5A6B}
.alertas {list-style:none; margin:0; padding:0} .alertas li {display:flex; gap:12px; align-items:flex-start; padding:7px 0; color:#16365C; line-height:1.4}
.dot {width:14px; height:14px; border-radius:50%; flex:none; margin-top:4px; background:#999} .dot.rojo {background:#D9546E} .dot.ambar {background:#E7A92F} .dot.verde {background:#3FAE7A} .dot.azul {background:#5B7585}
.crit {list-style:none; margin:0; padding:0; display:grid; gap:8px} .crit li {display:flex; align-items:center; gap:10px; justify-content:space-between} .crit li span.n {display:flex; align-items:center; gap:10px; font-weight:700; color:#16365C}
.sup-bar {display:flex; height:22px; border-radius:99px; overflow:hidden; margin:6px 0 12px} .sup-bar i {display:block; height:100%}
.sup-ley {display:flex; flex-wrap:wrap; gap:10px 36px} .sup-ley div {display:flex; gap:10px; align-items:flex-start; color:#16365C} .sup-ley small {display:block; color:#5B7585}
.tabla-sencilla tr.sel {background:#FDECEF} .tabla-sencilla .btn-av {background:#D9546E; color:#fff; border-radius:10px; padding:4px 12px; font-weight:800}
.prio1 .estado {align-self:flex-end}
.pasos4 {display:grid; grid-template-columns:repeat(4,1fr); gap:12px} .pasos4 .paso {position:relative}
@media (max-width:820px) {.pasos4 {grid-template-columns:1fr}}
[data-testid="stPills"] [role="radiogroup"], [data-testid="stPills"] > div > div {flex-wrap:wrap!important; gap:8px}
.m-kpi small {display:flex; gap:8px; align-items:center}
.pasos4 .paso:not(:last-child)::after {content:'→'; position:absolute; right:-11px; top:50%; color:#8AA3B3; font-weight:800}
.ficha-linea {background:#F1F6FA; border-radius:12px; padding:10px 14px; color:#3F5A6B; font-size:.93rem; line-height:1.6; margin-top:12px}
@media (prefers-reduced-motion:reduce) {.cielo i {animation:none} .cielo i {display:none}}
</style>""".replace("__CHAKANA__", CHAKANA).replace("__PAISAJE__", PAISAJE).replace("__PUYAS__", PUYAS).replace("__ESCARCHA__", ESCARCHA).replace("__CERROS__", CERROS).replace("__NEVADOS__", NEVADOS).replace("__PALLAY__", PALLAY).replace("__MUNI__", MUNICIPIO)


def cielo(r, t, decision, chico=False, espera="", datos=False, rotulo=""):
    copos = ""
    if r["nivel"] == "rojo" and not chico:
        copos = "".join(f'<i aria-hidden="true" style="left:{x}%;animation-delay:-{d}s"></i>'
                        for x, d in ((8, 0), (24, 3), (41, 5), (58, 1), (73, 4), (90, 2)))
    cuando = rotulo or t["cuando"].format(lugar=r["lugar"], h=r["hora_tmin"])
    fila = ("" if not datos else '<div class="datos">' + "".join(
        f"<div>{n} <b>{v}</b></div>" for n, v in ((t.get("dato_humedad", t["humedad"]), f'{r["humedad_pct"]} %'),
        (t.get("dato_viento", t["viento"]), f'{r["viento_max_kmh"]} km/h'),
        (t.get("dato_altura", t["altitud"]), f'{r["altitud_m"]} {t.get("dato_unidad", "m")}'))) + "</div>")
    consejo = (f'<div class="dec">{decision}</div>' if chico else
               f'<div class="dec"><span role="heading" aria-level="3">{t["que_hacer"]}</span>{decision}</div>')
    return (f'<div class="cielo {r["nivel"]}{" chico" if chico else ""}" role="group" aria-label="{t[r["nivel"]]}, {r["lugar"]}">{copos}'
            f'<span class="estado">{t[r["nivel"]]}</span><div class="grados">{r["tmin_c"]}°C</div>'
            f'<div class="cuando">{cuando}</div>'
            + (f'<div class="espera">{espera}</div>' if espera else "") + consejo + fila + "</div>")


def resumen_muni(filas, t):
    """Lo que la municipalidad necesita decir en una frase."""
    riesgo_ = [f for f in filas if f["nivel"] != "verde"]
    if not riesgo_:
        frases = [t["res_nada"]]
    else:
        frases = [t["res_cuenta"].format(r=sum(f["nivel"] == "rojo" for f in filas),
                                         a=sum(f["nivel"] == "ambar" for f in filas), n=len(filas)),
                  t["res_inicio"].format(h=min((f["hora_inicio_riesgo"] for f in riesgo_), key=orden_hora))]
    frio = min(filas, key=lambda f: f["tmin_c"])
    frases.append(t["res_frio"].format(lugar=frio["lugar"], t=frio["tmin_c"], h=frio["hora_tmin"]))
    nivel = "rojo" if any(f["nivel"] == "rojo" for f in filas) else "ambar" if riesgo_ else "verde"
    return (f'<div class="consejo {nivel}"><div role="heading" aria-level="3">{t["resumen_muni"]}</div>'
            f'<p>{" ".join(frases)}</p></div>')


def contadores(filas, t):
    """Tres cuadros: cuántos pueblos hay en helada, en frío y sin helada."""
    return ('<div class="contadores" role="group">' + "".join(
        f'<div class="cont {k}"><b>{sum(f["nivel"] == k for f in filas)}</b><span>{t[k]}</span></div>'
        for k in ("rojo", "ambar", "verde")) + "</div>")


def prioridad(filas):
    """Pueblos con riesgo: primero helada; dentro de cada nivel, el que empieza antes y el más frío."""
    return sorted((f for f in filas if f["nivel"] != "verde"),
                  key=lambda f: (f["nivel"] != "rojo", orden_hora(f["hora_inicio_riesgo"]), f["tmin_c"]))


def lista_avisar(filas, t):
    items = "".join(
        f'<li class="{f["nivel"]}"><div><b>{f["lugar"]}</b><small>{t[f["nivel"]]}. '
        f'{t["desde"].format(h=f["hora_inicio_riesgo"])}</small></div><span>{f["tmin_c"]}°</span></li>'
        for f in prioridad(filas))
    return f'<div class="titulo-noche" role="heading" aria-level="3">{t["avisar"]}</div><ol class="avisar">{items}</ol>'


def _cifras(titulo, pares, nota=""):
    cajas = "".join(f"<div><dt>{n}</dt><dd>{v}</dd></div>" for n, v in pares)
    return (f'<div class="titulo-noche" role="heading" aria-level="3">{titulo}</div><dl class="cifras">{cajas}</dl>'
            + (f'<p class="nota-cifras">{nota}</p>' if nota else ""))


def indicadores(z, t):
    return _cifras(t["zona_titulo"], ((t["zona_minima"], f'{z["minima_c"]} °C'), (t["zona_media"], f'{z["media_c"]} °C')))


def _apilada(partes):
    """Barra de 100 % en tramos. partes: [(nivel, cantidad)]."""
    total = sum(v for _, v in partes) or 1
    return ('<div class="apilada" aria-hidden="true">'
            + "".join(f'<i class="{n}" style="width:{100 * v / total:.1f}%"></i>' for n, v in partes if v) + "</div>")


def grafica_zona(z, t):
    partes = [("rojo", z["pct_helada"]), ("ambar", z["pct_riesgo"] - z["pct_helada"]), ("verde", 100 - z["pct_riesgo"])]
    leyenda = "".join(f'<li><i class="{n}" aria-hidden="true"></i>{t[n]} <b>{v} %</b></li>' for n, v in partes)
    return (f'<div class="titulo-noche" role="heading" aria-level="3">{t["graf_zona"]}</div><div class="grafica">'
            f'{_apilada(partes)}<ul class="ley">{leyenda}</ul><small>{t["zona_nota"]}</small></div>')


def grafica_pueblos(filas, t):
    """Barras desde 0 °C hasta la mínima de cada pueblo; el número va escrito al lado."""
    bajo = min(min(f["tmin_c"] for f in filas), 0) - 1
    alto = max(max(f["tmin_c"] for f in filas), 4) + 1
    pos = lambda v: 100 * (v - bajo) / (alto - bajo)
    items = "".join(
        f'<li><span class="n">{f["lugar"]}<span class="solo-lector">, {t[f["nivel"]]}</span></span>'
        f'<span class="pista" aria-hidden="true"><i class="{f["nivel"]}" style="left:{pos(min(f["tmin_c"], 0)):.1f}%;'
        f'width:{abs(pos(f["tmin_c"]) - pos(0)):.1f}%"></i><s style="left:{pos(0):.1f}%"></s>'
        f'<s class="cuatro" style="left:{pos(4):.1f}%"></s></span><b>{f["tmin_c"]}°</b></li>' for f in filas)
    return (f'<div class="titulo-noche" role="heading" aria-level="3">{t["graf_pueblos"]}</div><div class="grafica">'
            f'<ul class="barras">{items}</ul><small>{t["graf_lineas"]}</small></div>')


def grafica_noches(por_noche, t):
    """por_noche: [(nombre de la noche, filas)]. Cuántos pueblos hay en cada estado."""
    cuerpo = ""
    for nombre, filas in por_noche:
        partes = [(n, sum(f["nivel"] == n for f in filas)) for n in ("rojo", "ambar", "verde")]
        cuentas = ", ".join(f"{t[n]}: {v}" for n, v in partes)
        cuerpo += (f'<li><div><b>{nombre}</b><span>{min(f["tmin_c"] for f in filas)}°</span></div>'
                   f'{_apilada(partes)}<small>{cuentas}</small></li>')
    return (f'<div class="titulo-noche" role="heading" aria-level="3">{t["graf_noches"]}</div>'
            f'<div class="grafica"><ul class="noches-g">{cuerpo}</ul></div>')


def detalle(r, t):
    return _cifras(t["mas_datos"], (
        (t["horas_helada"], f'{r["horas_helada"]} h'), (t["horas_riesgo"], f'{r["horas_riesgo"]} h'),
        (t["humedad"], f'{r["humedad_pct"]} %'), (t["viento"], f'{r["viento_max_kmh"]} km/h'),
        (t["rocio"], f'{r["rocio_c"]} °C'), (t["altitud"], f'{r["altitud_m"]} m')))
