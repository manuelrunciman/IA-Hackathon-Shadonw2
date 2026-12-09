# Adaptador del blend 14 % v12 (paquete local)

El archivo `meta.json` identifica el CSV, sus 646800 filas y los SHA-256 de los 247 pesos: 12 de 1C, 3 de seq24, 20 de v11, 80 de v12, 24 de V6Tab630 y 108 de V5A422. `SHA256SUMS.json` permite comprobar las copias del paquete. `codigo/` y `reportes/` contienen scripts, manifiestos e informes relacionados; los informes no sustituyen los datos de entrada.

Fórmula literal del meta:

`Base=float32(0.74*P+0.03*1C_3s+0.04*seq24_3s+0.05*v11_5s+0.14*v12_20s); RH clip [0,100]; T/U/V=Base_float32+alpha*(0.65*corr_V6Tab630+0.35*corr_V5A422); alpha_00=(0.5625,0.75,0.75); alpha_03_21=(0.45,0.60,0.45); T107 UV92; serialize once to 3 decimals.`

**Límite esencial:** P es una predicción histórica. Sus pesos originales faltan del manifiesto heredado. Los 247 pesos no permiten reproducir P ni el resultado completo de forma autónoma. El CSV incluido con `--incluir-csv` es una salida autenticada por su hash, no una demostración de inferencia independiente. No hay puntuación de prueba verificada. Para ejecutar inferencia hay que disponer además de los datos y dependencias apropiados y validar el flujo.

Ejemplo local, sin contacto con Kaggle (desde la raíz del repositorio):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& '.\.venv\Scripts\python.exe' -B -u scripts/kaggle_publicar_dataset.py --meta data/experimentos_mejora/v12_diurnal_uno/faseb_20seeds/blend_v11_5_v12_20s_14_v6Tab65_v5A35.meta.json --slug equipo-neutral/blend-v12-14 --incluir-csv
```

**Solo texto para un futuro autorizado; no se ha ejecutado:** sustituir `<propietario-neutro>/<dataset-neutro>` por una identidad permitida antes de usar `--publicar`; el comando real no puede conservar la neutralidad si la cuenta contiene un nombre personal.

```powershell
& '.\.venv\Scripts\python.exe' -B -u scripts/kaggle_publicar_dataset.py --meta data/experimentos_mejora/v12_diurnal_uno/faseb_20seeds/blend_v11_5_v12_20s_14_v6Tab65_v5A35.meta.json --slug '<propietario-neutro>/<dataset-neutro>' --incluir-csv --actualizar --publicar
```
