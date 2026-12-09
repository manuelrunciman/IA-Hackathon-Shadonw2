"""Apariencia: CSS y piezas HTML. Aquí no se calcula ninguna predicción."""
from urllib.parse import quote

FUENTE_OPENMETEO = "https://open-meteo.com/"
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

# chakana (cruz andina escalonada)
CHAKANA = _svg(36, 36, "<path fill='#C9788A' d='M12 0h12v6h6v6h6v12h-6v6h-6v6H12v-6H6v-6H0V12h6V6h6z'/>"
                       "<circle cx='18' cy='18' r='5' fill='#F7FAFC'/>")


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
@media (max-width:480px) {[data-testid="stButtonGroup"] button {padding-left:7px; padding-right:7px} [data-testid="stButtonGroup"] button p {font-size:.84rem}}
.tabla tbody th {font-weight:700; font-size:.98rem}
.tabla tbody th small {display:block; font-weight:400; font-size:.78rem; color:#4D6878}
.tabla td.num {font-size:.92rem}
.solo-lector {position:absolute!important; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); white-space:nowrap}
.claves {font-size:.9rem; color:#4D6878} .claves i {display:inline-block; width:12px; height:12px; border-radius:50%; border:2px solid #2B4250; margin:0 6px 0 12px}
.claves .k-nevado {background:#fff} .claves .k-laguna {background:#3FA7D6} .claves .k-pueblo {background:#2B4250}
.punto-n {display:block; width:12px; height:12px; border-radius:50%}
.punto-n.verde {background:#7CB9A4} .punto-n.ambar {background:#EBC46A} .punto-n.rojo {background:#CF7187}
header[data-testid="stHeader"] {background:transparent}
.block-container {position:relative; padding:2.2rem 1rem 3rem; max-width:620px}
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
[data-testid="stButtonGroup"] button {min-height:44px; background-color:#fff}
[data-testid="stButtonGroup"] button[kind$="Active"] {background-color:#D5E8F2}
[data-testid="stToggle"], [data-testid="stCheckbox"] {background:#ffffffd9; border-radius:99px; padding:6px 12px}
[data-testid="stExpander"] details {background:#ffffffcc; border-radius:16px}
@media (prefers-reduced-motion:reduce) {.cielo i {animation:none} .cielo i {display:none}}
</style>""".replace("__CHAKANA__", CHAKANA).replace("__PAISAJE__", PAISAJE).replace("__PUYAS__", PUYAS).replace("__ESCARCHA__", ESCARCHA).replace("__CERROS__", CERROS).replace("__NEVADOS__", NEVADOS).replace("__PALLAY__", PALLAY)


def cielo(r, t, decision, chico=False):
    copos = ""
    if r["nivel"] == "rojo" and not chico:
        copos = "".join(f'<i aria-hidden="true" style="left:{x}%;animation-delay:-{d}s"></i>'
                        for x, d in ((8, 0), (24, 3), (41, 5), (58, 1), (73, 4), (90, 2)))
    return (f'<div class="cielo {r["nivel"]}{" chico" if chico else ""}" role="group" aria-label="{t[r["nivel"]]}, {r["lugar"]}">{copos}'
            f'<span class="estado">{t[r["nivel"]]}</span><div class="grados">{r["tmin_c"]}°C</div>'
            f'<div class="cuando">{t["cuando"].format(lugar=r["lugar"], h=r["hora_tmin"])}</div>'
            f'<div class="dec">{decision}</div></div>')


def horas_noche(temps, horas, niveles, t):
    """Cada 3 horas (18, 21, 00, 03, 06) más la hora más fría, con el número escrito."""
    k_min = min(range(len(temps)), key=lambda k: temps[k])
    elegidas = sorted({k for k, h in enumerate(horas) if h.hour % 3 == 0} | {k_min})
    fichas = "".join(
        f'<li class="{niveles[k]}{" min" if k == k_min else ""}"><span>{horas[k]:%H:%M}</span><b>{temps[k]:.1f}°</b>'
        f'<small>{t["mas_fria"] if k == k_min else t[niveles[k]]}</small></li>' for k in elegidas)
    return f'<div class="titulo-noche" role="heading" aria-level="3">{t["temp_noche"]}</div><ul class="noche">{fichas}</ul>'

