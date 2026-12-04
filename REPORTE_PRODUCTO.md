# Reporte del producto · [Nombre del equipo]

**Integrantes:** _PENDIENTE_
**Producto:** se ejecuta en local, ver README
**Video pitch:** _PENDIENTE_

## 1. ¿Qué modelo o arquitectura usaron?
_PENDIENTE: describir arquitectura, pérdida y corte temporal de validación del modelo final._

| | |
|---|---|
| Arquitectura | _PENDIENTE_ |
| Parámetros / tamaño de los pesos | _PENDIENTE_ |
| Score en el leaderboard público | _PENDIENTE_ |
| Score en validación local | _PENDIENTE_ |
| Tiempo de inferencia y hardware | _PENDIENTE_ |

## 2. ¿Para quién es y qué problema le resuelve?
Para agricultores del Callejón de Huaylas y sus municipalidades. El GFS da un valor por celda de ~27 km,
que mezcla valles y nevados; no sirve para decidir si cubrir una chacra esta noche.

## 3. ¿Cuál es la propuesta de valor del producto?
Una respuesta por lugar: color, temperatura mínima, y qué hacer antes de qué hora. La municipalidad
obtiene en un toque un boletín para reenviar.

## 4. ¿Por qué tu producto es diferente a algo usual?
No termina en un mapa: termina en una decisión y un mensaje compartible, en castellano y runasimi.
La IA, si se usa, no puede introducir cifras: cada número se valida y, si falla, se usa una plantilla.

## 5. ¿Cómo usa el producto la salida de tu modelo?
RH, T, U y V a 3 km para cada hora. La mínima nocturna de T en la celda de cada lugar define el semáforo,
la hora de riesgo y la frase; el mapa y el boletín salen de la misma predicción.

## 6. Limitaciones y próximos pasos
- El modelo emula al WRF; no se ha validado contra estaciones en campo.
- La temperatura a 2 m no es la del suelo; los umbrales deben ajustarse con agricultores y por cultivo.
- Quechua pendiente de revisión por hablantes.
- Próximos pasos: validar con estaciones, envío programado de avisos.
