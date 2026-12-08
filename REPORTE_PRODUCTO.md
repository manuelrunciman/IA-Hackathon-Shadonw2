# Reporte del producto · Equipo shadonw

**Integrantes:** Carlos Miguel Bances Santamaria, Daniel Arturo Samanamud Patricio, Domingo Manuel Runciman Lavinto, Gracia Rebeca Contreras Trujillo
**Producto:** Aplicación web para celular. La publicación con enlace
público está pendiente; para ejecutarla en local, consultar las
instrucciones del repositorio.
**Video pitch:** [Link Pendiente]

---

## 1. ¿Qué modelo o arquitectura usaron?

Para el nuevo archivo `blend_mix32_v7_8s_viento_fuerte.csv` se utilizó una arquitectura **U-Net residual multiescala con un mecanismo de atención** (`Net1B`). La red trabaja con 45 canales de características de entrada. Estos incluyen información de distintas horas del GFS, estadísticas de ventanas históricas de 24 y 48 horas, variables derivadas y características del relieve. También se aplica una corrección física de temperatura según la diferencia entre el DEM y su versión suavizada. El coeficiente de esta corrección se ajusta utilizando únicamente los datos de entrenamiento.

La predicción final no corresponde únicamente a la nueva red: se combina con el archivo previo `mix32`. La nueva predicción aporta un 12 % para humedad relativa (RH), 18 % para temperatura (T), 25 % para la componente U del viento y 25 % para la componente V. Para RH, además, se limita el resultado al rango de 0 a 100 %. El código configura ocho semillas (42, 101, 202, 303, 404, 505, 606 y 707). El puntaje público reportado para este CSV es **0.51003**. Los archivos proporcionados no permiten confirmar el valor de la función de pérdida final, el score de validación local de esta mezcla ni el tiempo de inferencia.

  ----------------------------------- ----------------------------------------

| Característica | Detalle |
| :--- | :--- |
| **Arquitectura** | U-Net residual multiescala con atención (`Net1B`), combinada con el archivo previo `mix32`. |
| **Parámetros / tamaño de los pesos** | 2 620 692 parámetros por red, calculados a partir de `Net1B(width=64)`. El tamaño de los archivos de pesos no está especificado. |
| **Score en el leaderboard público** | **0.51003**, para `blend_mix32_v7_8s_viento_fuerte.csv`, según el resultado compartido por el equipo. |
| **Score en validación local** | No especificado para esta mezcla en los archivos proporcionados. |
| **Tiempo de inferencia (24 horas de pronóstico) y hardware** | No especificados para esta versión. |

  ----------------------------------- ----------------------------------------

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

El archivo `blend_mix32_v7_8s_viento_fuerte.csv` corresponde a una nueva combinación de predicciones para Kaggle. Los scripts proporcionados explican cómo se construye esa combinación, pero no demuestran que sus ocho semillas y ponderaciones ya estén integradas en los pesos que carga la aplicación. La documentación anterior de la app describe un modelo de siete redes; por ello, esa actualización debe verificarse antes de afirmar que la aplicación utiliza la nueva versión. La documentación del producto también describe un aviso opcional redactado por un modelo de lenguaje: sus valores numéricos se validan y, si no coinciden con los datos, no hay clave disponible o la respuesta tarda más de ocho segundos, se utiliza una plantilla fija.

## 6. Limitaciones y próximos pasos

Durante el desarrollo se realizaron distintas pruebas y verificaciones para evaluar las arquitecturas, las características de entrada y el comportamiento del modelo. También se probaron diferentes configuraciones y combinaciones de predicciones para mejorar el resultado en Kaggle. El mejor puntaje público reportado hasta el momento es 0.51003.

A pesar de estas mejoras, todavía es necesario validar el desempeño del modelo con estaciones meteorológicas reales y comprobar que la aplicación utilice los pesos correspondientes a la versión más reciente.
