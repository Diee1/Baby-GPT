# Baby GPT

Un modelo de lenguaje chico, hecho desde cero, que aprende a escribir código Python.
Regla del proyecto: **solo datos con licencia libre**, nada de destilar otros modelos ni zonas grises.

Máquina: GTX 1650 Ti (4 GB de VRAM). Python 3.12.9. Por ahora todo corre en CPU.

## Instalar

Las versiones están fijas en `requirements.txt`:

```
py -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

- `tokenizers` **0.23.3** (pip había bajado la 1.0.0, que es experimental y no trae el entrenador: usar la 0.23).
- `torch` **2.16.0**, versión para CPU (~200 MB). La versión con CUDA para la GPU baja más de 2 GB: avisar antes de instalarla.

Los datos no se suben al repo: los scripts los leen de la instalación de Python de cada máquina.

## Datos y licencias

**Lo que se usa:** la biblioteca estándar de Python (licencia PSF), sin `site-packages` ni las carpetas de tests:
690 archivos `.py`, todos UTF-8, 11,1 MB para entrenar.
Es poco para el modelo (~3,25 millones de tokens).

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

**Decisión: los avisos de autoría se quedan en los datos** (21/12/2026). No se borran los encabezados de copyright
antes de entrenar: el modelo aprende que el código tiene autor y lo respeta ("que nazca honesto"). Además, se lleva
la cuenta aparte: una lista con cada fuente, su versión, su licencia y sus autores (el futuro `THIRD_PARTY_NOTICES`).
Visto en el paso 5: al memorizar el comienzo de `textwrap.py`, el modelo reprodujo la firma del autor letra por letra.

**`tok_py_8k.json`** (el tokenizador entrenado) está en el repo porque es chico. Se derivó de código de la
biblioteca estándar de Python, bajo la licencia de la Python Software Foundation (PSF License Agreement).

## Paso 1: tokenizador (`entrenar_tok.py` → `tok_py_8k.json`)

BPE a nivel de bytes, dígitos de a uno, vocabulario de 8192, token especial `<|endoftext|>`.
Uno de cada 20 archivos queda aparte (nunca se usa para entrenar) para medir de verdad.

| | Valor |
|---|---|
| Entrenamiento / prueba | 655 / 35 archivos |
| Tokens de entrenamiento | 3.251.870 |
| Caracteres por token (entrenamiento) | 3,40 |
| Caracteres por token (archivos nunca vistos) | 3,28 |
| Ida y vuelta exacta | 690 de 690 |
| Tokens que aparecen menos de 10 veces | 663 de 8192 (8 %) |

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

- Tokens de entrenamiento: **3.252.525** (3.251.870 del paso 1 + 655 `<|endoftext|>`, uno por archivo). Prueba: 207.279.
- `y` es `x` corrido un lugar: `x[:, 1:] == y[:, :-1]` → `True`.
- Una fila decodificada es código Python real (un pedazo del parser de `re`).
- **`CREDITOS.md`** (en el repo): la fuente, su licencia y los 60 avisos de copyright distintos que aparecen en los
  encabezados, con sus archivos. Entiende también el formato `SPDX-FileCopyrightText:`.

## Antes de hacerlo público (por ahora es privado: sin remoto)

- Rutas con el nombre de usuario en los scripts: **ninguna** (revisado el 20/12/2026; la biblioteca se busca con `sysconfig`). Volver a revisar.
- Mail de los commits: `Diee_1@localit` (inventado, no es un mail real). Si se sube a GitHub, se puede cambiar por el mail "noreply" que da GitHub.
- Revisar las licencias de cualquier dato nuevo antes de sumarlo (ver "Datos y licencias").

## Próximo

Paso 7.
