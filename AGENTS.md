# AGENTS.md · Contexto para agentes de código (Antigravity, Claude, etc.)

Equipo **shadonw** · Hackathon IA PUCP 2026. Entrega final: **8 dic 2026, 23:59 (Lima)**.
Responder y comentar en **español**. Explicar en lenguaje simple: el equipo son estudiantes.

## Qué es el producto
App que le dice a un **ganadero/agricultor** de la Cordillera Blanca y el Callejón de Huaylas (Áncash) **qué lugar estará más
frío y a qué hora**, y le da a la **municipalidad** un boletín de heladas por provincia para difundir (WhatsApp, radio).
Núcleo obligatorio (bases): **nuestro modelo de Kaggle** (GFS 27 km → WRF 3 km) alimentado con el **GFS actual de Open-Meteo**.
Sin ese núcleo, el equipo queda descalificado.

## Cómo correrlo
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                        # 25 pruebas, sin internet
streamlit run app/streamlit_app.py
```
- `data/static.npz` (relieve y grilla) se baja de Kaggle (ver `data/README.md`). No se sube a GitHub.
- Pesos: `models/model_final.pt`, o la variable `SHADONW_PESOS=/ruta/al/modelo.pt`. Si faltan, la app entra en **modo de ejemplo** (`app/ejemplo.json`).

## Arquitectura (app/)
```
gfs_forecast.py  GFS actual de Open-Meteo (17×13, caché en disco)          ← plantilla oficial, no tocar
modelo.py        carga model_final.pt y predice IGUAL que el notebook        ← copia exacta de la red; no cambiar
servicio.py      GFS → modelo → mapas 3 km por hora; A/B; lo más frío en 24 h
consulta.py      lat/lon → celda, K → °C, hora de Lima, semáforo, frases     ← contrato JSON
boletin.py       ranking por provincia, texto e imagen del boletín, enlace wa.me
lugares.json     54 centros poblados de Áncash (OpenStreetMap) con distrito, provincia y altitud
main.py          interfaz Streamlit (pestañas «Comparar dos lugares» y «Municipalidad»)
config.py        rutas, versión del modelo, zona horaria
```
La interfaz **solo** usa `servicio`, `consulta` y `boletin`: se puede rediseñar `main.py` (o cambiar de framework) sin tocar el modelo.

## Contrato JSON (consulta.comparar)
```json
{"valid_time_utc": "2026-12-01T10:00:00Z", "retrieved_at_utc": "...", "model_version": "...", "resolution_km": 3,
 "points": [{"label": "A", "name": "Huaraz", "status": "ok", "cell": [27, 18], "temperature_c": 9.7, "level": "sin_helada"}]}
```
`status`: `ok` | `outside` (fuera de la grilla) | `missing`. `level`: `helada` (≤ 0 °C) | `riesgo` (0–3 °C) | `sin_helada`.

## Reglas que NO se rompen
1. **Grilla WRF 70×35: fila 0 = SUR, columna 0 = OESTE.** El GFS (17×13) va al revés: fila 0 = norte.
2. El modelo trabaja en **kelvin**. Se convierte a °C **una sola vez**, en `consulta.py`.
3. Horas del modelo en **UTC**. Al usuario se le muestra siempre la **hora de Lima** (`utc_a_lima`, `hora_dicha`).
4. **Hora dudosa 00 UTC (7 p. m. en Lima):** los datos WRF del concurso tienen un salto a esa hora y el modelo lo imita. No usarla para
   buscar el momento más frío (`servicio.hora_dudosa`) y avisar si el usuario la elige.
5. No subir `data/`, `.env`, claves ni tokens. Las claves van en `.env` (ver `.env.example`).
6. `gfs_forecast.py` es solo para el producto. Nunca usarlo para entrenar ni para la submission.
7. Cada cambio debe venir con su prueba en `tests/`, y `pytest` tiene que pasar antes de hacer push.

## Flujo de trabajo
- Ramas `equipo/<nombre>` o `tNN/<tema>` → **PR a `main`** revisado por otra persona. Nadie sube directo a `main`.
- Rama actual con todo integrado: `setup/estructura` (PR #1).
- Tablero: Trello «IA Hackathon PUCP». Tarjetas T21–T25 = producto para pobladores. **No hay roles fijos**: quien toma una tarjeta
  se agrega y la mueve a «En curso».

## Pendiente (diciembre)
- T24: aviso con IA (castellano y quechua). El LLM **solo redacta** a partir del JSON, nunca inventa números. Debe tener plantillas de
  respaldo si no hay clave o falla la API.
- T25: revisar el quechua con un hablante.
- T07: mapa interactivo (folium) con la misma escala de colores para GFS y 3 km.
- T16: publicar (Hugging Face Spaces) + README para correrla en local.
- Demo: modo «noche fría» con fechas pasadas del GFS (`get_gfs_forecast(start_date=..., end_date=...)`) para mostrar heladas.
