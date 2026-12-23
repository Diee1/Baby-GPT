# Baby GPT

Un modelo de lenguaje chico, hecho desde cero, que aprende a escribir código Python.
Regla del proyecto: **solo datos con licencia libre**, nada de destilar otros modelos ni zonas grises.

Máquina: GTX 1650 Ti (4 GB de VRAM, Turing `sm_75`, driver con CUDA 13.4). Python 3.12.9.

## Instalar

Las versiones están fijas en `requirements.txt`. Con GPU NVIDIA (lo que se usa desde el 21/12/2026):

```
py -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
```

Sin GPU, la versión para CPU (~200 MB): `--extra-index-url https://download.pytorch.org/whl/cpu` en lugar de lo de arriba.

- `tokenizers` **0.23.3** (pip había bajado la 1.0.0, que es experimental y no trae el entrenador: usar la 0.23).
- `torch` **2.16.0+cu132** (CUDA 13.2; incluye `sm_75`). Las librerías de CUDA vienen en paquetes aparte
  (`cuda-toolkit`, `nvidia-cudnn-cu13`, `nvidia-cusparselt-cu13`, `cuda-pathfinder`): **no instalar con `--no-deps`**,
  porque sin ellos torch no arranca ("DLL load failed while importing _C"). Todo junto son unos 2 GB.

**Velocidad medida** (modelo de 6,9M, contexto 256, entrenando con AdamW):

| | Tokens/s | Una pasada por los ~2,5M tokens de entrenamiento |
|---|---|---|
| CPU, lote 8 | 2.200 | 19 min |
| GPU fp32, lote 8 a 32 | **~30.000** (×13,5) | **1,4 min** |
| GPU fp16 (autocast), lote 8 o 32 | ~8.600 | más lento: las GTX 16 no tienen tensor cores |
| GPU fp32, lote 64 | 8.400 | usa 4.082 MB, pasa el tope de la placa y Windows desborda a la RAM |

Memoria en fp32: ~65 MB por secuencia de 256 (lote 32 = 2,1 GB). Conclusión: **fp32, lote hasta 32**.

Los datos no se suben al repo: los scripts los leen de la instalación de Python de cada máquina.

## Todo el GPT en un archivo: `baby_gpt.py`

Para estudiarlo de arriba a abajo: el mismo código de los pasos 2 a 9 juntado en orden de lectura (embeddings →
atención → bloque → GPT → datos → entrenamiento → generación), comentado. Solo necesita torch, numpy y tokenizers.
Verificado: mismos 6.895.616 parámetros y **salida idéntica bit a bit** a la de los pasos con el modelo del paso 9.

```
py baby_gpt.py                 escribe con el modelo entrenado (checkpoints/paso9_best.pt)
py baby_gpt.py "def suma"      idem, empezando con ese texto
py baby_gpt.py entrenar        entrena de cero como el paso 9 (necesita data/*.bin)
```

Los pasos siguen siendo la referencia (con sus pruebas); si se cambia el modelo, cambiarlo en los dos lados.

**Preguntarle a Qwen (Ollama, local) sobre el código:** `preguntar_qwen.ps1` le manda el archivo entero con el
contexto en 8192 (el de fábrica cortaba el principio sin avisar: Qwen veía solo la segunda mitad e inventaba el resto).
```
powershell -ExecutionPolicy Bypass -File "D:\baby gpt\preguntar_qwen.ps1" "¿qué hace la máscara?"
```

## Datos y licencias

**Lo que se usa:** la biblioteca estándar de Python (licencia PSF), sin `site-packages`, sin las carpetas de tests
y **sin los archivos autogenerados** (ver "Orden antes del paso 9"): 615 archivos `.py`, todos UTF-8; 558 para
entrenar (8,8 MB, **2,49 millones de tokens**) y 57 de prueba (~220 mil tokens). Es poco para el modelo.

**`site-packages`: revisado lo que declara cada paquete, todavía sin usar.** `revisar_licencias.py`
(20/12/2026) lee la licencia que declara cada uno de los 97 paquetes, si trae su archivo de licencia y cuánto `.py` aporta:

| Familia | Paquetes | MB de .py |
|---|---|---|
| BSD | 35 | 136,9 |
| Apache | 17 | 67,6 |
| MIT | 34 | 32,1 |
| PSF | 2 | 8,2 |
| ISC | 1 | 1,1 |
| LGPL / GPL / MPL (copyleft) | 6 | 3,1 |
| Sin declarar u otra | 2 | 0,6 |
| **Total** | **97** | **249,6** |

- La afirmación "casi todo MIT, BSD o Apache" **se confirma en lo declarado**: el 95 % del código es permisivo.
- **Candidatos:** 87 paquetes con licencia permisiva y su archivo de licencia incluido. Sin las pruebas (71,5 MB
  en total) ni el código de terceros metido adentro de otros paquetes (`_vendor` de pip, setuptools, torch, scipy...:
  8,1 MB, puede tener otra licencia), quedan **168,3 MB**, unas 15 veces la biblioteca estándar.
- **Quedan afuera:** pyflp (GPL-3), pygame-ce y soxr (LGPL), tqdm, bidict y certifi (MPL-2.0), peewee (no declara
  licencia), sqlcipher3-wheels (zlib, permisiva pero sin clasificar), y tokenizers y webencodings (no traen el
  archivo de licencia en la instalación).

**Lo que falta antes de usarlo:**
1. Lo declarado en los metadatos no reemplaza leer el archivo: un paquete puede tener archivos sueltos con otra
   licencia en su encabezado. Falta una pasada que busque encabezados de licencia (`GPL`, `Copyright`) archivo por archivo.
2. MIT, BSD y Apache piden conservar el aviso de autoría (Apache, además, su archivo NOTICE). Si algún día se
   publican el modelo o los datos, generar un `THIRD_PARTY_NOTICES` con cada paquete, versión, licencia y su texto.
   (Esto es una precaución, no una opinión legal.)

**Decisión: el modelo aprende que el código tiene autor, pero no nombres ni mails de personas reales** (21/12/2026,
reemplaza la decisión anterior del mismo día de dejar las firmas tal cual). Motivo: un modelo chico no recuerda quién
escribió qué; aprende "acá va un nombre" y los mezcla, o sea que firmaría código nuevo con nombres reales que no lo
escribieron, y repartiría los mails de personas reales. Visto en el paso 5: memorizando el comienzo de `textwrap.py`,
reprodujo la firma letra por letra. La autoría real se lleva aparte, en `CREDITOS.md`, armado desde los originales.

**Cómo se hace (`corpus.py`)**: los archivos originales **no se tocan**; `armar_corpus()` escribe una copia limpia en
`data/corpus/` (fuera de git, se regenera). Orden: **limpiar → entrenar el tokenizador → armar los `.bin`**, así el
vocabulario no gasta lugar en pedazos de nombres y los marcadores no se parten.

- **Mails, en todo el texto** (también docstrings y comentarios sueltos) → `<MAIL>`, incluidos los disfrazados
  como `<nick at gmail.com>`. 177 reemplazos en el corpus actual (179 con los 690 archivos; ~100 de ellos dentro de
  una firma, que quedó entera como `<AUTOR>`).
- **Firmas** → `<AUTOR>`, conservando la forma, los años y "All Rights Reserved": `Copyright (C) 1999-2001 <AUTOR>.`,
  `# Author: <AUTOR>`, `# Written by <AUTOR>`, `# GET/SETACL contributed by <AUTOR> April 2001.`,
  `(c) Copyright <AUTOR>, All Rights Reserved.` 311 reemplazos en el corpus actual (317 con los 690 archivos).
- En `__author__ = ...` cambia **solo lo que está entre comillas**, respetando comillas simples o dobles,
  paréntesis y líneas: `__author__ = '<AUTOR>'`, y las de varias líneas (`inspect.py`, `io.py`) quedan con una
  línea `'<AUTOR>'` por autor. Control permanente en `armar_corpus()`: la limpieza nunca agrega ni saca líneas
  (la primera versión escribía siempre comillas dobles y se comía las líneas de los autores de `inspect.py` e `io.py`).
- `<AUTOR>` y `<MAIL>` son un token entero cada uno (ids 8190 y 8191).
- Chequeos: **0 mails** en los `.bin` decodificados; revisadas a ojo las líneas que quedan con "copyright" o "author"
  sin marcador (el © de las tablas de caracteres, `authorization` del código web, "overwritten by child class",
  el texto de las licencias) y los cambios antes/después de `textwrap.py`, `imaplib.py`, `concurrent/futures/_base.py`
  y `pydoc.py`.

**Lo que se escapa (aviso honesto):** atrapa los patrones comunes. Un nombre suelto en un comentario ("gracias a
Fulano", "with additions by Guido") o el nombre de una organización dentro del texto de una licencia ("Secret Labs AB",
"Thanks to CWI, CNRI, BeOpen...") quedan. Por eso, cuando el modelo genere texto, va igual un **filtro de salida**
que borre o rechace líneas con nombres de firma, `Copyright`, `Author` y mails (pendiente).

Dato de paso: en Windows, los `.py` de la biblioteca estándar vienen con saltos de línea CRLF; se leen con
`read_text()`, que los pasa a LF. Todo el corpus queda en LF.

**`tok_py_8k.json`** (el tokenizador entrenado) está en el repo porque es chico. Se derivó de código de la
biblioteca estándar de Python, bajo la licencia de la Python Software Foundation (PSF License Agreement).

## Paso 1: tokenizador (`entrenar_tok.py` → `tok_py_8k.json`)

BPE a nivel de bytes, dígitos de a uno, vocabulario de 8192 (8190 aprendidos + `<AUTOR>` y `<MAIL>`),
token especial `<|endoftext|>`. Se entrena con la copia limpia del corpus (ver "Datos y licencias").
Una parte de los archivos queda aparte (nunca se usa para entrenar) para medir de verdad.

> **Los números de los pasos 1 a 8b son históricos**: se midieron con los 690 archivos y la partición vieja
> (uno de cada 20 por posición). Los actuales están en "Orden antes del paso 9". Comparar con cuidado: cambiaron
> los datos y qué archivos son de prueba.

| | Valor (corpus limpio, 21/12) | Antes (corpus original, 20/12) |
|---|---|---|
| Entrenamiento / prueba | 655 / 35 archivos | igual |
| Tokens de entrenamiento | 3.249.697 | 3.251.870 |
| Caracteres por token (entrenamiento) | 3,40 | 3,40 |
| Caracteres por token (archivos nunca vistos) | 3,28 | 3,28 |
| Ida y vuelta exacta | 690 de 690 | 690 de 690 |
| Tokens que aparecen menos de 10 veces | 666 de 8192 (8 %) | 663 |

**Trampa encontrada:** si `<AUTOR>` y `<MAIL>` se agregan *antes* de entrenar, el entrenador les reusa los números
0 y 1 (los de `<|endoftext|>` y `!`) y se pisan: la ida y vuelta fallaba en 232 archivos. Se agregan *después*,
y la medición se hace con el tokenizador releído del archivo, que es el que se usa.

Detalle: la sangría de 4 espacios sale como `ĠĠĠ` + `Ġ"""` (el último espacio se pega al token siguiente).
Es el estilo GPT-2; juntar el salto de línea con la sangría sería una mejora opcional.

## Paso 2: embeddings y atención causal de una cabeza (`paso2_atencion.py`)

Formas: `B` = lote, `T` = posición en el contexto, `C` = dimensión del vector de cada token.

Prueba de cordura (cambiar el token 7 no tiene que afectar a los anteriores):
con máscara, posiciones 0-6 cambian **exactamente 0** y 7-9 sí cambian → `True, True`.
Sin la máscara, todas cambian (el modelo "vería el futuro": aprendería a copiar el próximo token en vez de predecirlo).

## Paso 3: atención de varias cabezas (`paso3_cabezas.py`)

- Causalidad con 4 cabezas: `True, True`. Forma: entra `(1, 10, 32)`, sale `(1, 10, 32)`.
- Parámetros con `dim = 256`: `qkv` 256×768 + `out` 256×256 = **262.144** (= 4·256²), igual con 1, 4 u 8 cabezas.
- Tiempo en CPU (lote 8, contexto 512): 1 cabeza 33 ms, 4 cabezas 65 ms, 8 cabezas 102 ms.
  Más cabezas no suman parámetros, pero cada una arma su tabla T×T.
- `dim = 256` se eligió por la PC; las 4 cabezas salen de la costumbre de usar cabezas de 64 canales.

## Paso 4: el bloque Transformer (`paso4_bloque.py`)

`x = x + atención(LayerNorm(x))` y después `x = x + feed_forward(LayerNorm(x))`.
La atención mezcla información entre posiciones; la feed-forward (256 → 1024 → GELU → 256) procesa cada posición por separado.

- Forma: entra `(1, 10, 32)`, sale `(1, 10, 32)`. El bloque entero sigue siendo causal (0-6 idénticas al cambiar el token 7).
- Residual: con `attn.out.weight`, `mlp[2].weight` y `mlp[2].bias` en cero, la salida es **exactamente** la entrada (diferencia 0).
- Parámetros de un bloque con `dim = 256`: atención 262.144 + feed-forward 525.568 + 2 LayerNorm 1.024 = **788.736**.
  La feed-forward pesa el doble que la atención.

## Paso 5: el GPT completo (`paso5_gpt.py`)

Embeddings + 6 bloques + LayerNorm final + cabeza que comparte pesos con el embedding de entrada (weight tying).
`vocab 8192, ctx 256, dim 256, 6 capas, 4 cabezas`.

- Parámetros: **6.895.616** = 6 bloques × 788.736 + embedding de tokens 2.097.152 + posiciones 65.536 + LayerNorm final 512.
  La cabeza no suma: es el mismo tensor que el embedding.
- Weight tying: `head.weight is emb.tok.weight` → `True`.
- Pérdida inicial con tokens al azar: **9,060** (ln 8192 = 9,011).
- Memorizar un lote fijo (4 × 64 tokens de `textwrap.py`, AdamW lr 1e-3): 9,08 → 0,27 (paso 50) → 0,021 (100) → **0,0045** (300),
  40 s en CPU. Después, dándole los primeros 16 tokens, escribe solo los 48 que siguen **idénticos** al original.
- **Bug encontrado y arreglado:** `targets.view(-1)` falla cuando los objetivos salen de `datos[:, 1:]` (no son continuos en
  memoria). Se cambió por `targets.reshape(-1)`.

## Paso 6: los datos (`paso6_datos.py`)

Convierte los archivos a tokens una sola vez (`data/train.bin` y `data/val.bin`, `uint16`, fuera de git: se regeneran
corriendo el script) y saca lotes al azar con `get_batch`. Cada archivo termina con `<|endoftext|>`.
Misma partición que el tokenizador (655 / 35).

- Los `.bin` salen de la copia limpia (`data/corpus/`); `CREDITOS.md`, de los originales.
- Tokens de entrenamiento: **3.250.352** (3.249.697 del paso 1 + 655 `<|endoftext|>`, uno por archivo). Prueba: 207.042.
  (Con el corpus original eran 3.252.525 y 207.279.)
- `y` es `x` corrido un lugar: `x[:, 1:] == y[:, :-1]` → `True`.
- Una fila decodificada es código Python real (un pedazo del parser de `re`).
- En los `.bin`: 0 mails, 317 tokens `<AUTOR>` y 79 `<MAIL>`.
- **La partición 655/35 es la misma de siempre**: verificado archivo por archivo contra la lógica del primer commit
  (que además filtraba los no UTF-8: no hay ninguno). Las comparaciones con los números viejos valen.
- **`CREDITOS.md`** (en el repo): la fuente, su licencia y los 60 avisos de copyright distintos que aparecen en los
  encabezados, con sus archivos. Entiende también el formato `SPDX-FileCopyrightText:`.
- El paso 5 sigue dando bien con el tokenizador nuevo (pérdida 0,0045 al paso 300, texto idéntico).

## Paso 7: el ciclo de entrenamiento (`paso7_entrenar.py`)

Calendario de lr (calentamiento de 100 pasos y después baja en coseno), AdamW (betas 0,9/0,95, weight decay 0,1),
recorte de gradientes a 1,0, validación cada 50 pasos y guardar el mejor en `checkpoints/best.pt` (fuera de git).

- `get_lr`: paso 0 = **1,00e-5**, fin del calentamiento = **1,00e-3**, último paso = **1,00e-4**.
- Corrida corta en CPU (semilla 0): 300 pasos × 8 × 256 = 614.400 tokens (19 % de los datos), **314 s**.

| Paso | Train | Val | lr | Norma del gradiente (antes del recorte) |
|---|---|---|---|---|
| 0 | 9,038 | 9,019 | 1,0e-5 | 4,69 |
| 50 | 6,259 | 6,245 | 5,1e-4 | 1,38 |
| 100 | 5,265 | 5,275 | 1,0e-3 | 1,03 |
| 150 | 5,489 | 4,932 | 8,7e-4 | 1,29 |
| 200 | 4,433 | 4,857 | 5,5e-4 | 1,02 |
| 250 | 4,275 | 4,640 | 2,3e-4 | 1,17 |
| 299 | 4,233 | **4,570** | 1,0e-4 | 1,10 |

- Train y val bajan juntas; la validación mejoró en cada medición. El "train" es la pérdida de un solo lote (ruidosa:
  en el paso 150 sale más alta que val); la val promedia 20 lotes.
- Val 4,57 = e^4,57 ≈ 97: el modelo duda como si eligiera entre ~97 tokens, contra 8192 al principio.
- La norma del gradiente queda apenas arriba de 1: el recorte actúa en casi todos los pasos, pero recorta poco.
- Lo que escribe después de `def ` (eligiendo siempre lo más probable): `def 0x00x0000000000...`. Se traba repitiendo
  ceros: las tablas de `encodings/` están llenas de `0x00..` y, con dígitos de a uno, "0" es lo más probable una vez
  que empezó. Es normal a esta altura y con elección "siempre lo más probable"; mejora con más entrenamiento y
  muestreo con temperatura.

## Paso 8: que escriba sorteando (`paso8_generar.py`)

**Primero, train y val medidos igual** (modelo del paso 7, promedio de lotes con la misma semilla):

| Lotes promediados | Train | Val | Diferencia |
|---|---|---|---|
| 20 | 4,421 | 4,690 | +0,269 |
| 100 | 4,379 | 4,601 | +0,221 |

La diferencia **sigue** (~0,22) medida igual, así que es real. Con el 19 % de los datos visto una sola vez no es
memorización: lo más probable es que los 35 archivos de validación tengan otro tipo de código (pendiente: mirar la
pérdida archivo por archivo para ver cuáles).

**El inicio importa**: `"def "` se tokeniza como `def` + `Ġ` (un espacio suelto, raro en este tokenizador: el espacio
va pegado a la palabra siguiente). Con `"def"` el bucle de ceros del paso 7 **desaparece**; el modo "siempre lo más
probable" cae en otro bucle: `def _get_class_class_class_class...`.

**Experimentos** (semilla 0, inicio `"def"`, 100 tokens):

| Temperatura | top_k | Qué escribe |
|---|---|---|
| (siempre el más probable) | — | `def _get_class_class_class...` (bucle) |
| 0,2 | — | casi igual al anterior: `_class_class...` (bucle) |
| 0,8 | — | variado, con forma de Python (sangría, `self.`, comentarios), nombres inventados |
| 1,0 | — | más suelto; mezcla código con pedazos raros |
| 1,5 | — | ensalada de palabras: `Generleave was fileidate later="addTh...` |
| 1,0 | 50 | lo más "Python": `self._new()`, `None`, `def _dict(str, *self, None`, `__(self, other` |
| 0,8 | 50 | se fue a una tabla de `encodings/`: `0x0x19 -> BOX DRAWINGS VERTICAL SIGN` (vuelven los ceros) |

- **Para pensar** (temperatura → 0): el sorteo se vuelve "siempre el más probable", lo del paso 7. Se ve en la tabla:
  0,2 da casi lo mismo que el modo sin sorteo.
- top-k corta la cola de tokens improbables: a temperatura 1,0, con `top_k=50` el texto es claramente más coherente.
- El último ejemplo muestra que el modelo aprendió el "estilo" de las tablas de caracteres de `encodings/`: son
  muchos archivos casi iguales y pesan en los datos.

## Paso 8b: dos chequeos (`paso8b_analisis.py`)

Predicciones escritas **antes** de medir (commit aparte, antes de correr el script):

1. **Pérdida archivo por archivo** (con `best.pt`): los más difíciles tienen mucha prosa en inglés (docstrings largos)
   y los más fáciles son las tablas de `encodings/`. Si validación tiene, en proporción, más archivos difíciles que
   entrenamiento, eso explica la diferencia de 0,22. Ojo: en archivos muy cortos la pérdida sale más alta (el modelo
   arranca cada uno sin contexto), así que hay que mirar el tamaño antes de concluir.
2. **Qué viene después de un espacio suelto** (`Ġ` solo, en `train.bin`): la gran mayoría son dígitos.

### Resultados (medidos después del commit de las predicciones)

Pérdida de cada archivo entero, en ventanas de 256 sin solaparse (cada ventana arranca sin contexto), con el
`<|endoftext|>` del archivo anterior adelante, como en los `.bin`. Promedio por token: train **4,356**, val **4,597**
(diferencia 0,24, coherente con los 0,22 del paso 8).

**Más difíciles en train:** archivos chiquitos o raros. `wsgiref/__init__.py` (192 tokens, 6,96), `this.py` (630, 6,88:
es el Zen de Python cifrado en ROT13, texto sin sentido a propósito), `xml/etree/cElementTree.py` (26 tokens),
`msilib/text.py` (2.813, tablas de textos de instalador), `ctypes/wintypes.py` (2.171, nombres de tipos de Windows) y
cuatro archivos **vacíos** (1 token: predecir el fin justo después del fin, 6,34).
**Más fáciles en train:** los 10 son tablas de `encodings/` (`cp852`, `cp858`, `cp850`...), ~14.500 tokens cada una, 1,86-1,98.
**Más difíciles en val:** `unittest/__init__.py` (1.074, 6,32), `curses/panel.py` (33), `idlelib/macosx.py`, `hashlib.py`,
`json/__init__.py`... **Más fáciles en val:** `encodings/palmos.py` (2,08), `iso8859_8`, `cp1256`, `cp864`, y después
código chico y repetitivo (`asyncio/mixins.py`, `_weakrefset.py`).

| Predicción | Resultado |
|---|---|
| Los más fáciles son las tablas de `encodings/` | **Se cumple.** Los 10 más fáciles de train y los 4 primeros de val. |
| Los más difíciles tienen mucha prosa en inglés | **No se cumple como estaba dicha.** Los más difíciles son, sobre todo, archivos chicos, vacíos o raros (ROT13, tablas de Windows). Entre los de ≥ 1000 tokens, la pérdida baja cuando sube la "prosa" (correlación −0,45), pero la medida está contaminada: cuenta como prosa los comentarios y textos de las tablas de `encodings/` (~60 %), que son lo más fácil. Falta medirlo sin `encodings/`. |
| Los archivos cortos dan más pérdida | **Se cumple.** Mediana 5,10 en los de < 300 tokens contra 4,77 en los de ≥ 1000; correlación pérdida ~ log(tamaño) = −0,34. |
| Val tiene más archivos difíciles, y eso explica la diferencia | **Explica más o menos el 60 %.** Val tiene 56 % de sus tokens en archivos sueltos de la raíz (el grupo difícil, ~4,9) contra 37 % en train. Recalculando val con la mezcla de grupos de train: 4,449 (contra 4,597): la diferencia baja de 0,24 a **0,09**. Lo que queda: dentro del mismo grupo, val es un poco más difícil (`encodings` 2,22 → 2,62: las tablas de train son casi copias entre sí y las de val son otras; `idlelib` 4,85 → 5,25). |
| Después de un `Ġ` suelto vienen, en gran mayoría, dígitos | **A medias.** Son mayoría, **59,8 %** (`0` 30,4 %, `1` 12,9 %, `2` 6,0 %...), pero no "gran mayoría". El resto son **dobles espacios**: `ĠLATIN` 5,5 % y `ĠBOX` 2,8 % (comentarios de las tablas: `#  0xA9 -> LATIN...`), `Ġ#` 2,9 % (dos espacios antes de un comentario al final de la línea, como pide el estilo de Python) y `ĠThe` 1,7 % (dos espacios después de un punto en los docstrings). |

`Ġ` suelto aparece 36.099 veces (1,1 % de los tokens de train).

## Orden antes del paso 9 (21/12/2026, `corpus.py`)

Dos cambios al corpus, por lo que mostró el análisis por archivo del paso 8b: las tablas de `encodings/` eran lo más
fácil (casi copias entre sí, el modelo las aprendía de memoria) y la partición por posición dejaba que sacar un
archivo corriera a todos los demás.

**1. Afuera los archivos autogenerados.** Regla escrita en `corpus.py` (`es_generado`): en las primeras 5 líneas,
el archivo dice que lo generó un programa (`auto-generated`, `automatically generated`, `DO NOT EDIT`,
`generated from ...`, `generated on ...`, `is generated by ...`). `py corpus.py` imprime la lista completa.

| Qué sale | Archivos | Tamaño |
|---|---|---|
| Tablas de caracteres de `encodings/` (`cp*`, `iso8859_*`, `mac_*`, `koi8_r/u`...: "generated from ... with gencodec.py") | 66 | 1,24 MB |
| `pydoc_data/topics.py` ("Autogenerated by Sphinx": la ayuda de Python como un texto enorme) | 1 | 846 kB |
| `stringprep.py`, `re/_casefix.py`, `token.py`, `keyword.py` | 4 | 23 kB |
| Tablas de `encodings/` que no dicen ser generadas (regla 1b) | 4 | 97 kB |
| **Total** | **75 de 690** | **2,20 MB** |

**1b. Regla por lo que el archivo es** (21/12/2026): la regla del encabezado juzga por lo que el archivo dice de sí
mismo y falló en 4 casos: `encodings/cp1125.py`, `cp858.py` ("modified from cp850"), `koi8_t.py` y `palmos.py`
("Written by ...; based on iso8859_15.py"), tablas generadas retocadas a mano. Ahora también queda afuera todo
archivo de `encodings/` que define una tabla de caracteres (`decoding_table =` o `decoding_map =`). Verificado
comparando las listas antes y después: **saca esas 4 y nada más** (71 → 75); ninguna estaba en prueba.

Los codecs escritos a mano de `encodings/` (`utf_8.py`, `idna.py`, `punycode.py`...) se quedan: no tienen tabla.

**Casos dudosos que se quedan:** dicen "generated" pero hablan de otra cosa: `_compat_pickle.py` ("pickle streams
generated with Python 2"), `lib2to3/pgen2/parse.py` (el motor que *usa* las tablas que genera pgen), `ast.py`,
`difflib.py`, `xmlrpc/server.py`. Están escritos a mano. La regla usa frases estrictas justamente por estos.

**2. Partición por nombre, no por posición.** Un hash (`hashlib.sha256`, no `hash()`, que cambia en cada corrida)
de la ruta relativa a la carpeta de la biblioteca, con `/` y sin la carpeta del usuario, decide: va a prueba si el
hash da múltiplo de 10. Sacar o agregar archivos no mueve a los demás.
Se probó primero con 1 de cada 20, como antes: el sorteo dio solo **21 archivos (~51 mil tokens)**, la cuarta parte
de la prueba vieja, poco para medir. Con **1 de cada 10** quedan 57 archivos (~220 mil tokens, como antes), y los 21
siguen adentro (un múltiplo de 20 también lo es de 10). Es la constante `CADA` de `corpus.py`.

**Números nuevos** (regenerado en orden: corpus → tokenizador → `.bin`):

| | Ahora | Antes (paso 6) |
|---|---|---|
| Archivos entrenamiento / prueba | **558 / 57** | 655 / 35 |
| Tokens de entrenamiento (`train.bin`, con un `<|endoftext|>` por archivo) | **2.491.230** | 3.250.352 |
| Tokens de prueba (`val.bin`) | **219.790** | 207.042 |
| Caracteres por token: entrenamiento / nunca vistos | 3,54 / 3,38 | 3,40 / 3,28 |
| Tokens que aparecen menos de 10 veces | 614 de 8192 | 666 |
| Firmas → `<AUTOR>` / mails → `<MAIL>` | 310 / 176 | 317 / 179 |
| Avisos de copyright en `CREDITOS.md` | 59 | 60 |

Comprime mejor (3,54 contra 3,40) porque las tablas tenían muchos tokens cortos (`0x00a9`, dígitos de a uno).

**Pruebas repetidas:** ida y vuelta exacta en los 615 archivos; 0 mails en los `.bin`; la limpieza no agregó ni
sacó líneas en ningún archivo (control de `armar_corpus()`); `y` es `x` corrido un lugar; memorizar un lote
(paso 5): **0,0044** al paso 300, texto idéntico.

**`data/` se borró entera antes de regenerar** (si quedan copias viejas en `data/corpus/`, cualquier script que lea la
carpeta entera las vuelve a meter sin avisar). Después de regenerar, `data/corpus/` tiene exactamente 615 archivos.

## Paso 9: el modelo de referencia (`paso9_referencia.py`)

6 pasadas por los datos (2.491.230 tokens / (8 × 256) ≈ 1.216 pasos por pasada → **7.298 pasos**), sin dropout a
propósito, para ver cuándo el modelo empieza a memorizar. Calendario de lr del paso 7 (calentamiento 100, coseno de
1e-3 a 1e-4), recorte de gradientes a 1,0, **weight decay 0,1 solo para las matrices** (las ganancias y sesgos de
LayerNorm y los sesgos de las lineales, sin decay). En la GPU, fp32.

Cada 250 pasos: pérdida de entrenamiento y de validación promediadas sobre 50 lotes con la misma semilla (los mismos
lotes en cada medición), una muestra con la misma semilla (`temperature=0.8`, `top_k=50`, empezando con `def`) y una
medida de copia: qué porcentaje de las líneas largas (≥ 25 caracteres) de 4 muestras aparecen **tal cual** en los
datos de entrenamiento. Todo va a `resultados/paso9_curva.csv` y `resultados/paso9_muestras.txt`.
`checkpoints/paso9_best.pt` guarda el modelo con la configuración, la semilla y el paso.

### Preregistro (escrito y commiteado antes de correr)

- **Otro Claude:** la validación toca fondo entre la pasada 2 y la 4, y después sube.
- **Code:**
  1. La validación toca fondo **antes, cerca de la pasada 2** (entre la 1,5 y la 3). Motivo: 6,9 M de parámetros
     para 2,49 M de tokens (casi 3 por token), sin dropout: capacidad de sobra para memorizar.
  2. El mínimo de validación queda entre **3,0 y 3,6** (apuesta: ~3,3).
  3. Al final, entrenamiento por debajo de **2,0**, y validación al menos **0,3 por encima** de su mínimo.
  4. La copia: cerca del mínimo de validación, **menos del 10 %** de las líneas largas aparecen tal cual en los datos;
     al final, **más del 25 %**.

### Resultados (21/12/2026)

11 minutos en la GPU (en CPU habrían sido ~2 horas). Curva completa en `resultados/paso9_curva.csv` y
`resultados/paso9_curva.png`; las muestras en `resultados/paso9_muestras.txt`.

| Pasada | Train | Val | Brecha |
|---|---|---|---|
| 0 | 9,055 | 9,054 | 0,00 |
| 1 | 3,772 | 4,098 | 0,33 |
| 2 | 3,253 | 3,751 | 0,50 |
| 3 | 2,894 | 3,481 | 0,59 |
| 4 | 2,640 | 3,344 | 0,70 |
| 5 | 2,447 | 3,238 | 0,79 |
| 6 | 2,385 | **3,213** | 0,83 |

El mejor val fue **3,212 en el paso 7.250**; el final, 3,213 (plano). `checkpoints/paso9_best.pt` es ese.

| Predicción | Resultado |
|---|---|
| Otro Claude: val toca fondo entre la pasada 2 y la 4, y después sube | **No se cumple.** Val baja en todas las mediciones hasta la pasada 5,96 y recién se aplana al final. |
| Code 1: val toca fondo cerca de la pasada 2 | **No se cumple** (más lejos que la del otro Claude). |
| Code 2: mínimo de val entre 3,0 y 3,6 (apuesta 3,3) | **Se cumple**: 3,21. |
| Code 3: train final < 2,0 y val ≥ 0,3 por encima de su mínimo | **No se cumple**: train 2,38; val termina en su mínimo. |
| Code 4: copia < 10 % cerca del mínimo y > 25 % al final | **La mitad**: ~0 % en casi todas las mediciones, también al final. Hubo un pico suelto de 20 % en la pasada 3,1 (pocas líneas: es ruido). |

**Cómo se lee:**
- **La brecha sí crece** (de 0,33 a 0,83): el modelo aprende cosas de los datos de entrenamiento que no le sirven
  para los de prueba. Pero **todavía no empeora** en los de prueba. Eso es especializarse, no memorizar todavía.
- **El calendario de lr tapa el final:** en las últimas pasadas la lr baja a 1e-4 y los pasos son chicos. El
  aplanamiento de val puede ser eso, no el fondo. Para ver si sube hace falta más pasadas o una lr que no baje tanto.
- Coincide con lo que se sabe de entrenar con datos repetidos: hasta ~4 pasadas casi rinde como datos nuevos,
  y el daño aparece mucho más tarde.
- **Las muestras:** en la pasada 0,2 son "palabras de Python" pegadas (`self._get_cache_args_file`); en la 2, docstrings
  con forma de inglés pero sin sentido; en la 6, una función con estructura correcta (`def`, docstring, `if`, `return`
  bien indentados) que se traba repitiendo "code code code". No copia líneas de los datos: inventa con su estilo.

## Antes de hacerlo público (por ahora es privado: sin remoto)

- Rutas con el nombre de usuario en los scripts: **ninguna** (revisado el 20/12/2026; la biblioteca se busca con `sysconfig`). Volver a revisar.
- Mail de los commits: `Diee_1@localit` (inventado, no es un mail real). Si se sube a GitHub, se puede cambiar por el mail "noreply" que da GitHub.
- Revisar las licencias de cualquier dato nuevo antes de sumarlo (ver "Datos y licencias").

## Próximo

Paso 10 (lo arma el otro Claude). Pendientes: filtro de salida de autoría; medir la prosa sin `encodings/`.

## Entrenar en Colab (`colab.ipynb`)

`py armar_colab.py` arma `baby_gpt_colab.zip` (código, tokenizador, `.bin` y créditos). Se sube el zip a la raíz de
Google Drive, se abre `colab.ipynb` en Colab con GPU T4 y se corren las celdas en orden.

`baby_gpt.py entrenar` acepta `--pasadas N` y `--salida carpeta`. En la salida quedan `baby_gpt.pt` (el mejor) y
`ultimo.pt` (pesos, optimizador, azar y paso): si se corta, el mismo comando sigue desde ahí. Probado en CPU con un
modelo chico: cortar y reanudar da pesos idénticos a no cortar.

### Corrida de 20 pasadas (23/12/2026, Colab, T4)

20,9 minutos, 24.328 pasos. La validación tocó fondo en **3,076 (paso 15.250, ~12,5 pasadas)** y terminó en 3,209,
con entrenamiento en 1,464: de ahí en adelante memoriza. Curva en `resultados/colab_curva.csv` y `.png`. El mejor
modelo está en `checkpoints/baby_gpt_colab.pt` (fuera del repo); carga y escribe en la GTX 1650 Ti.
El calendario de lr depende del total de pasos, así que la curva no es la de 6 pasadas alargada.
