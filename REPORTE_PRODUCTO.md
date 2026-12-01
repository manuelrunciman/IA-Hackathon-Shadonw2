# Reporte del producto · Shadonw2 (prototipo)

**Integrantes:** por completar por el equipo.

**Producto:** se ejecuta en local con `python app/ejemplo_producto.py`; instrucciones en `README.md`.

**Video pitch:** pendiente.

## 1. Modelo

El producto integra ahora el checkpoint del notebook `graciarebecontreras/fork-of-starter-notebook-35e18e/2`: CNN residual con relieve multiescala, viento-pendiente, interpolación geográfica, ventanas de tres horas y corrección de temperatura por altura. Entrenado con los datos oficiales; ensamble de 3 semillas, 16 épocas, EMA. La inferencia lee pesos y estadísticas de `models/model_final.pt` (SHA-256 `b66d7b74a34a7145356493a76ea8ed7d0362e9cc62ca7aa9729128fbd37e6204`). El checkpoint anterior está respaldado en `models/model_final_v2_045278.pt`.

| Medida | Valor observado |
|---|---|
| Score público de Gracia, fork V2 | 0.49423 (ref 58960732; no se hizo un nuevo submit) |
| Reproducción CSV | 646800 IDs; diferencias máximas RH 0.001004, T 0.001015, U 0.0010005, V 0.0010005 |
| Inferencia | CPU verificada con GFS actual vía caché de Open-Meteo, mapa y comparación de parcelas |
| Experimento día del año | Solo smoke test con 32 horas y 1 época; NO es validación comparable ni mejora confirmada |

El score privado se conocerá al cierre. Un score público más alto no cambia por sí solo el checkpoint cargado por el producto.

El experimento pendiente se entrena desde cero con datos anteriores al 16 de junio y compara baseline contra seno/coseno del día del año con mismo coste; evalúa las horas 00,03,…,21 y denominadores del overview. El checkpoint final original vio todas las horas de junio y **no sirve para estimar score local en ese split**. Sin GPU local no se ejecutaron las 16 épocas × 3 semillas por variante; score privado y beneficio real del experimento desconocidos.

## 2. Usuario y decisión

El prototipo apunta a agricultores y técnicos agropecuarios dentro del área cubierta: **¿qué parcelas revisar/proteger primero esta noche y a qué hora?** Acepta coordenadas, cultivo y etapa de un CSV local; aproxima cada parcela a la celda de 3 km más cercana y ordena según la mínima nocturna estimada. Presenta RH, viento, altura y hora de la mínima; cultivo y etapa se muestran como contexto, no determinan umbrales ni recomendaciones clínicas/agronómicas. No envía alertas.

## 3. Propuesta de valor

Transformar el pronóstico GFS de aproximadamente 27 km en un mapa de temperatura de 3 km que tenga en cuenta el relieve. El mapa destaca las celdas bajo el umbral de helada; no se ha medido todavía el beneficio operativo para agricultores.

## 4. Diferencia frente a un pronóstico general

Las estimaciones consideran diferencias de elevación dentro de las celdas gruesas del GFS y muestran zonas frías específicas en vez de un único valor regional. La evaluación de Kaggle compara contra WRF; no prueba por sí sola la precisión frente a observaciones meteorológicas reales.

## 5. Flujo de punta a punta

`app/gfs_forecast.py` solicita el GFS actual a Open-Meteo, construye ventanas de tres horas exactas y usa caché. `app/modelo.py` carga el mismo checkpoint que produjo el CSV original de Gracia, interpola y normaliza como el notebook y devuelve RH (%), T (K), U y V (m/s) en 70×35. `app/ejemplo_producto.py` calcula la mínima, zonas bajo 0 °C, mapa PNG en `app/salidas/` y comparación por parcela (ejemplo ficticio en `app/parcelas_ficticias.csv`).

## 6. Limitaciones y próximos pasos

No hay resolución meteorológica por predio, umbrales adaptados a cultivos, incertidumbre calibrada ni validación frente a estaciones reales. El score público compara con WRF, no garantiza daño por helada ni precisión en campo. Próximos pasos: entrenamiento completo de comparación controlada, verificar mejora real sobre el mismo split, preparar y cotejar CSV nuevo, pedir aprobación explícita del equipo antes de cualquier envío. Datos oficiales y pronósticos inter-equipos no se redistribuyen.

## Auditoría previa al candidato final (carga prevista: una persona/CLI local)

**Corregido:** Open-Meteo podía devolver una cantidad distinta de puntos o ejes horarios distintos y la ingestión los alineaba tácitamente con las posiciones solicitadas (`app/gfs_forecast.py`); ahora falla sin generar un mapa engañoso. La reproducción escribía el CSV antes de cotejar la referencia (`train/reproducir_submission.py`); ahora solo escribe si IDs, valores y tolerancia pasan.

**Pendiente:** El mapa clasifica bajo 0 °C por temperatura modelada en celda, no temperatura de tejido vegetal ni probabilidad de daño; una parcela cerca del borde puede compartir celda con otra y su microclima diferir. Solución antes de decisión operativa: contrastar estaciones y umbrales acordados con agrónomos de la zona. El producto no valida ni firma una descarga Open-Meteo, por lo que un proveedor que devolviera valores físicamente plausibles pero equivocados produciría un mapa equivocado; cotejar origen y frescura antes de producción multiusuario. No se auditó infraestructura de despliegue ni navegadores (no hay servicio web).
