# Reporte del producto · Equipo shadonw

**Integrantes:** Carlos Miguel Bances Santamaria, Daniel Arturo Samanamud Patricio, Domingo Manuel Runciman Lavinto, Gracia Rebeca Contreras Trujillo
**Producto:** aplicación web para celular (Streamlit). Se ejecuta en local en 4 pasos: ver «Instalar y ejecutar» en el README.
**Video pitch:** https://youtu.be/0jJf4i7NZRI

---

## 1. ¿Qué modelo o arquitectura usaron?

Usamos **dos modelos**, cada uno para lo que sirve mejor:

**Envío final de Kaggle (0.51307 público).** Una mezcla ponderada de cinco familias de redes y dos correcciones con modelos de árboles:
`Base = 0.74·P + 0.03·1C (3 semillas) + 0.04·seq24 (3) + 0.05·v11 ConvNeXt diurno (5) + 0.14·v12 diurno (20)`;
después, T/U/V se corrigen con `0.65·V6-Tab + 0.35·V5-A` (LightGBM, XGBoost y CatBoost sobre residuales, con un factor
distinto para 00 UTC y para 03–21 UTC); RH se limita a [0, 100]. P es el blend anterior del equipo (0.51029). Son 247
pesos identificados por SHA-256. El CSV se verifica bit a bit con `train/final_051307/replay/replay_blend20.py`
(REPLAY_PASS, 646 800 filas sin diferencias).

**Modelo de la app (0.49704 público).** Ensamble de 7 CNN con bloques residuales dilatados (ancho 96): reciben el GFS en
t−2, t−1 y t, la hora del día y el relieve (DEM y sus derivadas); predicen la anomalía sobre la climatología horaria
y se promedian. Es el que corre en vivo porque es rápido en CPU y no necesita predicciones previas.

Validación: corte temporal (entrenamiento hasta mediados de junio, validación después) y la métrica **VAL3**, calculada
solo en las horas que califica Kaggle (00, 03, …, 21 UTC). Historial completo en `experimentos/registro.md`.

| Característica | Envío de Kaggle | App |
| :--- | :--- | :--- |
| **Arquitectura** | Blend de 5 familias de redes + 2 stackers de árboles | Ensamble de 7 CNN residuales dilatadas |
| **Parámetros / tamaño de los pesos** | 247 archivos, 1.1 GB (dataset de Kaggle `danielsamanamud/shadonw-blend-adaptador-completo`) | 1 552 436 parámetros por red × 7; 44.6 MB (`models/model_final.pt`) |
| **Score en el leaderboard público** | **0.51307** | 0.49704 |
| **Score en validación local** | Sin VAL3 independiente para la mezcla final; los componentes se eligieron con validación fuera de muestra (`reportes/`) | VAL3 ≈ 0.37–0.38 para sus redes (registro, exp. #11) |
| **Tiempo de inferencia (24 h) y hardware** | No es para tiempo real; el replay tarda unos 2 min en CPU | **7.8 s** para 24 horas en CPU (AMD Ryzen 5 7520U, sin GPU) |

## 2. ¿Para quién es y qué problema le resuelve?

El usuario principal es el agricultor o ganadero de la Cordillera Blanca y el Callejón de Huaylas. El pronóstico global GFS tiene una resolución aproximada de 27 km y puede representar con un mismo valor zonas cercanas que presentan diferencias importantes de temperatura. Esto dificulta decidir dónde resguardar el ganado, si proteger los cultivos o cuándo revisar las condiciones.

La aplicación también está dirigida a las municipalidades. Para los agricultores y ganaderos, permite comparar dos centros poblados,
identificar cuál tendría la temperatura mínima más baja durante las próximas 24 horas y consultar la hora correspondiente. Para las
municipalidades, ofrece un ranking de caseríos por provincia y un boletín que puede compartirse por WhatsApp, radio o perifoneo.

## 3. ¿Cuál es la propuesta de valor del producto?

Shadonw transforma pronósticos meteorológicos de resolución amplia en información local de mayor detalle para ayudar a identificar dónde y cuándo se esperan las temperaturas más bajas. De esta manera, agricultores, ganaderos y municipalidades pueden orientar mejor sus decisiones y la difusión de avisos preventivos.

## 4. ¿Por qué tu producto es diferente a algo usual?

Shadonw no se limita a mostrar un pronóstico general. Utiliza un modelo de downscaling que genera información en una grilla de aproximadamente 3 km e incorpora características del relieve, lo que permite representar diferencias entre zonas cercanas.

Además, la aplicación reúne la comparación de dos lugares, un semáforo de helada, mapas que permiten contrastar GFS y el modelo de mayor resolución, y una vista para municipalidades con rankings y boletines compartibles. La interfaz está diseñada para celulares, con números grandes y alto contraste.

## 5. ¿Cómo usa el producto la salida de tu modelo?

La aplicación descrita en la documentación obtiene el pronóstico GFS actual desde Open-Meteo y lo organiza para procesarlo con el modelo. La salida se utiliza para generar mapas de humedad, temperatura y viento en una grilla de aproximadamente 3 km. Después, la aplicación consulta los valores por ubicación, convierte la temperatura de kelvin a grados Celsius, muestra la hora en horario de Lima y presenta el nivel del semáforo. También permite comparar mapas GFS y de mayor resolución, y generar rankings y boletines para las municipalidades.

La app carga el adaptador `app/prediccion/adaptadores/blend_kaggle.py`. En las horas del periodo de prueba de Kaggle devuelve
exactamente la predicción del envío final **0.51307** (diferencia 0.0 contra el CSV enviado): el modo demo muestra la noche del
18 de julio de 2024 con ese modelo. Para el GFS de hoy usa el ensamble de 7 redes (0.49704, `models/model_final.pt`), cuya salida
es idéntica a la de `app/modelo.py`, el código que generó esa submission. El aviso opcional redactado por un
modelo de lenguaje no puede introducir cifras: sus valores se validan y, si no coinciden, no hay clave o tarda más de ocho
segundos, se usa una plantilla fija.

## 6. Limitaciones y próximos pasos

- El modelo emula al WRF; todavía no se ha validado contra estaciones meteorológicas en campo.
- La temperatura a 2 m no es la del suelo: los umbrales del semáforo (0 °C y 4 °C) deben ajustarse con agricultores y por cultivo.
- Con el GFS de hoy la app usa el ensamble de 0.49704: el blend de 0.51307 solo existe para el periodo de prueba (lo muestra el modo demo), porque necesita cientos de modelos y predicciones previas.
- El 74 % del blend final (P) es una predicción guardada; sus pesos originales no están en el paquete, así que el CSV se verifica exacto pero no se reentrena completo de cero.
- El quechua de Áncash está pendiente de revisión por hablantes.
- Próximos pasos: validar con estaciones, destilar el blend en una sola red para la app y enviar avisos programados a las municipalidades.
