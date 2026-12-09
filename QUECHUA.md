# Quechua de Áncash en Shadonw (por validar)

Variedad objetivo: quechua del Callejón de Huaylas. **Las frases las compusimos nosotros y falta que las
revise una persona quechuahablante de la zona.** Las palabras base salen de las fuentes de abajo.

| Castellano | En la app | Fuente |
|---|---|---|
| helada | qaha | Vocabulario comparativo (Qahapa); ejemplo en diccionario (qaha) |
| noche | paqas | Vocabulario comparativo |
| hoy / mañana | kanan / waray | Vocabulario comparativo |
| pueblo | marka | Vocabulario comparativo |
| viento | wayra | Vocabulario comparativo |
| chacra | chakra | Vocabulario comparativo |
| animal doméstico | wiwa | Vocabulario comparativo |
| cuidar | taapay | Vocabulario comparativo |
| frío | alalay | Vocabulario comparativo; diccionario de Áncash |

- Vocabulario comparativo: https://www.slideshare.net/slideshow/vocabulario-comparativo-quechua-ecuator-quechua-ancash-20-oct-06/26331258
- Diccionario de quechua de Áncash: https://www.slideshare.net/slideshow/dicconario-dequechuadeancash/250301553

## Frases para que revise el hablante

| Castellano | Runasimi |
|---|---|
| Heladas en el Callejón de Huaylas | Callejón de Huaylaschaw qaha |
| Sin helada / Cuidado / Helada | Manam qaha / Musyay / Qaha |
| Tapa tus cultivos y guarda a los animales tiernos antes de las {h}. | {h} hora manaraq kaptin, chakraykita, wiwaykikunatapis taapay. |
| Ten mantas listas antes de las {h}. | {h} hora manaraq kaptin, qataykikunata kamarikuy. |
| No hace falta cubrir por helada. | Manam qahapaq tsapanaykitsu. |
| {lugar}, lo más frío a las {h} | {lugar}: {h} horachaw masta alalan |
| Compara dos lugares o dos noches. | Ishkay markata, ishkay paqasta iwalatsiy. |
| Los dos enfrían igual. | A-wan B iwallam alalan. |
| Cerca de {lugar} | {lugar} kuchunchaw |
| Pronóstico automático, no es un aviso oficial; consulta a SENAMHI. | Shadonw automático pronósticom. Manam oficial willakuytsu; SENAMHI willakuyninta rikay. |
| Temperatura durante la noche | Paqas alalay |
| La más fría | Masta alalan |
| Comparar con el pronóstico de 27 km | 27 km pronósticowan iwalatsiy |
| Usar mi ubicación | Maychaw kanqaata rikay |
| Tu ubicación | Maychaw kanqayki |
| El mapa es visual; usa Municipio. | Mapaqa rikaylapaqmi. Datokunata liyipaq Municipio nishqanman yaykuy. |

Falta traducir la nota que explica el pronóstico general: «El pronóstico general promedia un área grande,
de unos 27 km, y puede no reflejar lo que pasa en tu chacra.» En runasimi no se muestra hasta tenerla.

También están en castellano, a la espera de traducción, los títulos y frases nuevas de «Mi lugar» y «Municipio»
(Qué hacer, Resumen para avisar, A quién avisar primero, Mensaje para los ciudadanos, Próximas noches y similares).

`Musyay` y las correcciones de "cerca de" y "A y B" vienen de la revisión del equipo.

El resto de textos de botones está en `app/nucleo/textos.py`.

## Páginas nuevas (diciembre): borrador sin revisar

Todo lo agregado al rediseñar (pestañas Laboratorio, Resumen, Avisar, Mallas espaciales; tabla; consejos del agricultor; mapa vivo; encabezados de Excel) está traducido como **borrador mío**. No es una traducción certificada: debe revisarla una persona quechuahablante de Áncash antes de la presentación. Los nombres de los días usan préstamos del castellano (Lunis, Martis…) y "Munisipyu" es provisional.

Para el revisor: "Mapa" quedó igual que en castellano porque es un préstamo de uso común en quechua; si existe una palabra mejor en Áncash, cambiarla en `pestanas_c` y `pestanas` (qu).

## Borradores nuevos (sin revisar por hablante nativo)
`comparar_titulo`, `mod_*` (ficha del modelo en Mallas espaciales): textos técnicos en borrador; necesitan revisión.

## Vistas rediseñadas (Ciudadano y Municipio)
Los textos nuevos están en `app/nucleo/textos2.py`. Los de Ciudadano (Mi lugar, Mapa, Comparar) y el mapa son borradores en quechua ancashino.
Los de Municipio (claves `mu_*`) están en su mayoría en castellano dentro de la versión quechua: faltan traducir y revisar con un hablante nativo.
