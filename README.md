# Shadonw2 · Hackathon IA PUCP 2026

Modelo de downscaling GFS (17×13×4) → WRF (70×35×4) para la Cordillera Blanca. El producto muestra un mapa y prioriza parcelas introducidas por el usuario para revisar posible helada nocturna; usa GFS actual vía Open-Meteo y el checkpoint original del notebook de Gracia con score público **0.49423**.

## Estado verificado

- Notebook de Kaggle `graciarebecontreras/starter-notebook-35e18e`, versión 2, score **público** 0.45278.
- `train/submission_notebook.ipynb` es la copia de esa versión; el modelo se entrenó en CPU, con una semilla y 25 épocas. La validación local de la fase A fue 0.3325 (sobre todas las horas, no solo las horas de Kaggle).
- `models/model_final.pt` contiene el checkpoint de la fase B entrenada con toda la data y las estadísticas para inferir. `app/modelo.py` implementa su inferencia en el producto.
- `train/reproducir_submission.py` generó 646800 filas en el orden oficial y difirió como máximo ~0.001 por variable del `submission.csv` descargado de esa misma versión. Esta diferencia es de redondeo/cálculo, no una nueva submission.
- El candidato original de Gracia (`graciarebecontreras/fork-of-starter-notebook-35e18e/2`, ref 58960732) tiene score público **0.49423**. Su checkpoint SHA-256 `b66d7b74a34a7145356493a76ea8ed7d0362e9cc62ca7aa9729128fbd37e6204` fue reproducido antes de promoverlo a `models/model_final.pt`; el modelo anterior permanece en `models/model_final_v2_045278.pt` (SHA-256 `1422529fd3afbf0db4dc2cd1bad52ca0ccfdf2d8e13afdd9d1c42eb2ac73ecce`). **No reenviar** el CSV original.
- Reproducción: 646800 IDs ordenados, RH [0,100], valores finitos; diferencia máxima por canal RH 0.001004, T 0.001015, U 0.0010005, V 0.0010005 frente al CSV original. Archivo verificado: `data/kaggle_runs/gracia-original-v2/reproduced_submission.csv`. Son diferencias de redondeo/precisión, no una nueva métrica Kaggle.

## Dónde está cada cosa

| Ruta | Propósito |
|---|---|
| `train/submission_notebook.ipynb` | Entrenamiento original V2; usa solo los datos oficiales de Kaggle. |
| `models/model_final.pt` | Ensamble original de tres redes (0.49423), pesos y estadísticas; backup antiguo al lado. |
| `app/modelo.py` | Infere arquitectura vieja y nueva; día del año opcional solo para experimentos aún no aprobados. |
| `app/gfs_forecast.py` | Pronóstico GFS actual de Open-Meteo y ventanas de horas. |
| `app/ejemplo_producto.py` | Alerta de heladas y mapa para el usuario. |
| `train/reproducir_submission.py` | Regenera CSV y coteja con una referencia antes de escribir. |
| `train/experimento_doy.py` | Entrena baseline y seno/coseno anual con el mismo corte y coste; sin pesos finales filtrados. |
| `data/` | Datos de Kaggle, CSV de comprobación y previsualizaciones; ignorados por Git. |
| `.venv/` | Entorno local, incluido Kaggle CLI si se instala; ignorado por Git. |

## Instalar y probar (Windows / VS Code)

Abre la terminal en la raíz de este repositorio. Necesitas Python compatible con PyTorch (en la verificación local: Python 3.14, PyTorch 2.15 CPU y SciPy 1.18). Los archivos oficiales `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` se descargan de la pestaña *Data* de la competencia y se colocan en `data/`. No subas esos datos a GitHub.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app\ejemplo_producto.py --horas 24
```

El producto consulta el **GFS actual**, guarda un caché temporal en `app/gfs_cache.npz` y escribe `app/salidas/alerta_heladas.png`. La fila 0 del GFS es norte; la fila 0 del WRF y DEM es sur; la temperatura de salida está en Kelvin y se convierte a Celsius solo al informar al usuario. El caché y el mapa no se publican en Git.

Para regenerar el CSV del candidato **sin enviar nada a Kaggle**:

```powershell
.\.venv\Scripts\python.exe train\reproducir_submission.py --checkpoint data\kaggle_runs\gracia-original-v2\model_final.pt --reference data\kaggle_runs\gracia-original-v2\submission.csv --output data\kaggle_runs\gracia-original-v2\reproduced_submission.csv
```

Sin `--output`, el CSV queda en `data/reproduced_submission.csv` (ignorado por Git). Para cotejar el modelo antiguo con el paquete de resultados V2:

```powershell
.\.venv\Scripts\python.exe train\reproducir_submission.py --checkpoint models\model_final_v2_045278.pt --reference "C:\Users\USUARIO\Downloads\results.zip"
```

Si no extrajiste `sample_submission.csv`, lee la plantilla del ZIP oficial. La prueba anterior verifica *inferencia*, no vuelve a entrenar el notebook.

### Experimento controlado (validación privada en Kaggle, no submission)

```powershell
.\.venv\Scripts\python.exe train\experimento_doy.py --output data\experimentos\doy_completo_v1
.\.venv\Scripts\python.exe -m unittest discover -s scripts
```

Se entrenan desde cero baseline y versión con únicamente seno/coseno del día del año, con las mismas tres semillas y 16 épocas, usando datos oficiales anteriores al 16/06/2024; se valida del 16 al 30 de junio **solo 00,03,…,21 UTC**. Las estadísticas y climatología se calculan solo en entrenamiento; denominadores fijos del overview RH 25.360, T 2.0652, U 2.6776, V 2.0876. Produce `config.json`, `baseline.pt`, `doy.pt` y métricas JSON por variable, altura y hora. `--epochs 1 --seeds 0 --limit 32` es exclusivamente smoke test: los resultados en `data/experimentos/doy_smoke_20261126/` **no son validación comparable ni una mejora**; CPU local sin CUDA, entrenamiento completo pendiente. No hay CSV test de un experimento sin validación. No cambiar en paralelo contexto temporal, pérdida o ensamble.

Para esta comparación se preparó **una sola versión** del kernel privado `danielsamanamud/doy-baseline-t4-20261127/1` el 27/11/2026; la versión 1 estaba `QUEUED` tras el envío. El notebook autocontenido y su manifiesto SHA-256 están en `data/kaggle_runs/doy-t4-20261127/kernel/` (no se publican en Git). Sus fuentes versionables son `train/experimento_doy.py`, `train/ejecutar_doy_kaggle.py`, `train/preparar_doy_kaggle.py`, `app/modelo.py` y `app/gfs_forecast.py`. Solo monta `hackathon-ia-pucp-2026` y busca `train.npz/static.npz` bajo **ese** input; Internet desactivado, T4 requerida en tiempo de ejecución y salida solo en `/kaggle/working/doy_validacion/`. Ni el ZIP de visor/demo ni los NPZ locales se suben a Kaggle.

```powershell
# Para inspeccionar el código y recuperar la versión 1 ya lanzada; NO volver a hacer push.
.\.venv\Scripts\kaggle.exe kernels status danielsamanamud/doy-baseline-t4-20261127
.\.venv\Scripts\kaggle.exe kernels files danielsamanamud/doy-baseline-t4-20261127/1
# Solo si el estado es COMPLETE, descargar la versión exacta en el directorio ignorado por Git:
.\.venv\Scripts\kaggle.exe kernels output danielsamanamud/doy-baseline-t4-20261127/1 -p data\kaggle_runs\doy-t4-20261127\outputs
```

`train/preparar_doy_kaggle.py` genera una carpeta nueva una sola vez y rechaza sobrescribirla: **no volver a ejecutar `kernels push` para recuperar una ejecución incierta**. Si Kaggle devuelve ERROR, revisar el log/output de la versión 1; no iniciar CPU local pesada ni nueva versión por defecto. Solo comparar `baseline_metricas.json` con `doy_metricas.json` cuando haya `COMPLETE`, `config.json` indique `diagnostic_only: false`, tres semillas y 16 épocas. Estos pesos son exclusivamente de validación, no un modelo entrenado con todo train ni un CSV de test. Aunque DoY mejore en validación, para una submission haría falta otra fase de entrenamiento, predicción test, cotejo de IDs y aprobación explícita de un CSV concreto. La validación local no es score público.

### Producto: decisión por parcelas

```powershell
.\.venv\Scripts\python.exe app\ejemplo_producto.py --horas 24 --parcelas app\parcelas_ficticias.csv
```

CSV propio (no sirve para entrenamiento): `parcela,lat,lon,cultivo,etapa`. Ejemplos **ficticios** en esa ruta. Para cada ubicación en el dominio toma la celda WRF más cercana y presenta mínima estimada, hora Lima, RH, viento y altura de la celda en la próxima noche disponible (18–06 Lima); ordena por menor mínima, sin asignar umbrales distintos por cultivo/etapa. Varias parcelas pueden compartir celda: **no hay resolución meteorológica real por predio**, incertidumbre/estaciones no validadas. Solo orientar qué revisar primero; no declarar daño o recomendación agronómica universal.

## Próximo candidato y envío desde VS Code

Antes de solicitar aprobación del equipo para un CSV nuevo: entrenamiento completo y mejora real en validación comparable, pesos y código archivados, CSV 646800 IDs idénticos/en orden y finito (RH 0–100), reproducibilidad de inferencia y misma arquitectura en app. Score local ≠ leaderboard público. Pedir visto bueno explícito para **ruta y digest de CSV específico**; no automatizar el submit. La CLI se instala en `.venv/`; el inicio de sesión se hace manualmente con `kaggle auth login`. No compartir credenciales.

```powershell
.\.venv\Scripts\kaggle.exe auth login
.\.venv\Scripts\kaggle.exe competitions submissions hackathon-ia-pucp-2026
# Solo manualmente tras aprobación explícita de ese CSV por el equipo:
.\.venv\Scripts\kaggle.exe competitions submit hackathon-ia-pucp-2026 -f "data/nueva_submission.csv" -m "modelo-nuevo-validado"
```

La cuenta autenticada debe formar parte del equipo de Kaggle cuyo nombre coincida exactamente con el registro. Un submit consume un cupo diario; no se ejecuta automáticamente. Las credenciales se guardan en el perfil privado de la cuenta, fuera de este repositorio.

### Sincronizar envíos nuevos del equipo

La skill local `.opencode/skills/kaggle-team-sync/SKILL.md` explica el flujo. Reinicia OpenCode desde este proyecto para que aparezca en la lista de skills. Con tu sesión de Kaggle ya iniciada, desde la terminal de VS Code:

```powershell
.\.venv\Scripts\python.exe scripts\kaggle_sync.py --once  # primera consulta: registra los envíos actuales
.\.venv\Scripts\python.exe scripts\kaggle_sync.py         # revisa cada 10 minutos; Ctrl+C detiene
```

Solo mientras esa terminal siga abierta, los **envíos futuros** se guardarán en `data/kaggle_sync/<ref>/submission/`, con el notebook exacto en `notebook/` y sus pesos publicados en `weights/`. No se ejecutan ni se cargan automáticamente. Para notebooks nuevos, registra su título exacto y `owner/slug` en `scripts/kaggle_sources.json`; si un envío manual no identifica su notebook, se guarda el CSV y se informa que faltan notebook/pesos. Un notebook privado también puede requerir acceso otorgado por su autor. El watcher solo consulta y descarga: no contiene ningún comando `submit`.

Si Kaggle no ofrece el archivo de la submission para descargar, el sincronizador recupera `submission.csv` de los outputs de la **versión exacta** del notebook mapeado. Indica el origen de ese archivo: sin descargar el envío original no se puede afirmar que ambos CSV sean idénticos byte por byte.

## Entrega pendiente

Completar la identidad del equipo y el video pitch (máximo 5 minutos), verificar que el producto responda a una decisión de un usuario concreto y mantener actualizado `REPORTE_PRODUCTO.md`. Los cuatro entregables obligatorios son Kaggle, repositorio público, producto funcional y video. El cierre indicado en las bases es el **8 de diciembre de 2026 a las 23:59 (Lima)**.

La ejecución privada `danielsamanamud/shadonw-fork-gpu-20261126/1` estaba **QUEUED** al verificar; no se creó otra versión, no se descargaron outputs sin completar y no se efectuó submission. Volver a consultar su estado y, si COMPLETE, descargar sus outputs en `data/kaggle_runs/shadonw-fork-gpu-20261126/` sin reemplazar pesos automáticamente. Para futuros envíos, el watcher conserva cada ref en `data/kaggle_sync/<ref>/` (CSV, notebook exacto, pesos) y nunca los promueve sin validar.
