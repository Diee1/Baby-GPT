# Baby GPT

Un modelo de lenguaje chico, hecho desde cero, que aprende a escribir código Python.
Regla del proyecto: **solo datos con licencia libre**, nada de destilar otros modelos ni zonas grises.

Máquina: GTX 1650 Ti (4 GB de VRAM). Python 3.12.9. Por ahora todo corre en CPU.

## Instalado

- `tokenizers` **0.23.3** (pip había bajado la 1.0.0, que es experimental y no trae el entrenador: usar la 0.23).
- `torch` **2.16.0+cpu** (~200 MB). La versión con CUDA para la GPU baja más de 2 GB: avisar antes de instalarla.

## Datos

La biblioteca estándar de Python (licencia PSF), sin `site-packages` ni las carpetas de tests:
690 archivos `.py`, todos UTF-8, 11,1 MB para entrenar.
Es poco para el modelo (~3,25 millones de tokens). Para sumar más: `site-packages` tiene ~160 MB,
casi todo MIT, BSD o Apache, pero hay que revisar la licencia de cada paquete.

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

## Próximo

Paso 4.
