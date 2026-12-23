# Baby GPT

Un modelo de lenguaje chico (6,9 millones de parámetros), hecho desde cero en PyTorch, que aprende a escribir
código Python. Es un proyecto para entender cómo funciona un GPT por dentro: tokenizador, atención, entrenamiento y
el momento en que un modelo deja de aprender y empieza a memorizar.

## Resultados

![Curva de entrenamiento: la validación toca fondo cerca de la pasada 12,5 y después sube](resultados/colab_curva.png)

| Corrida | Pérdida de validación (menos es mejor) |
|---|---|
| 6 pasadas en una GTX 1650 Ti (4 GB), 11 minutos | 3,213 |
| 20 pasadas en Colab (T4), 21 minutos: mejor punto, pasada ~12,5 | **3,076** |
| 20 pasadas en Colab, al final | 3,209 |

Desde la pasada 12,5 la pérdida de entrenamiento sigue bajando (llega a 1,464) pero la de validación, medida sobre
código que el modelo nunca vio, sube: está memorizando.

Esto escribe el mejor modelo cuando se le pide seguir `def suma`:

```python
    def _get_fpfp(self, n):
        self.fp.close()
        if self.fp is not None:
            self.fp = None
        elif n < 1:
            raise ValueError("invalid file size")
```

Es un fragmento elegido de una salida más larga, en la que hay bastante sinsentido. Aprendió la forma de Python
(sangría, `self`, excepciones), no a programar.

## Predicciones anotadas antes de medir

Antes de correr cada experimento se escribió qué iba a pasar y se guardó en un commit aparte. Las hicieron los dos
asistentes de IA con los que se trabajó (uno de chat y un agente de código). Varias fallaron:

| Predicción | Resultado |
|---|---|
| La validación toca fondo entre la pasada 2 y la 4 | **Falló.** En 6 pasadas nunca tocó fondo; con 20, recién cerca de la 12,5 |
| La validación toca fondo cerca de la pasada 2 | **Falló** |
| El mínimo de validación queda entre 3,0 y 3,6 | Se cumplió (3,21 en 6 pasadas) |
| Tras 6 pasadas, el entrenamiento baja de 2,0 y la validación ya empeoró | **Falló** (2,38, y todavía mejoraba) |
| El modelo copia líneas de los datos cada vez más | **Falló a medias**: casi nunca copió |
| Los archivos más fáciles son las tablas de `encodings/` | Se cumplió |
| Los archivos más difíciles son los que tienen mucha prosa en inglés | **Falló**: son los chicos, vacíos o raros |

El detalle de cada paso, con sus pruebas y los errores encontrados, está en la [bitácora](BITACORA.md).

## Datos

Solo la biblioteca estándar de Python (licencia PSF): 615 archivos, unos 2,5 millones de tokens de entrenamiento.
Sin destilar otros modelos. Los datos no se suben: los scripts los leen de la instalación de Python de cada máquina.
El tokenizador (`tok_py_8k.json`) se derivó de ese código. La autoría está en [CREDITOS.md](CREDITOS.md).

Antes de entrenar, las firmas se reemplazan por `<AUTOR>` y los mails por `<MAIL>`: un modelo chico no recuerda quién
escribió qué, y firmaría código nuevo con nombres de personas reales.

## Limitaciones

- Es muy chico y vio pocos datos: el código que escribe no funciona.
- **Los encabezados que genere no son atribución confiable.** La limpieza atrapa los patrones comunes, no todos los
  nombres, y el filtro de salida todavía está pendiente.
- Los números se midieron con Python 3.12.9. Con otra versión cambian los datos y, por lo tanto, los resultados.
- El modelo entrenado no está en el repositorio: hay que entrenarlo (en una GPU son minutos; en CPU, horas).

## Cómo correrlo

En Windows, con Python 3.12 (en Linux o Mac, `python` en lugar de `py`).

```
py -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
py paso6_datos.py                                        arma los datos
py baby_gpt.py entrenar                                  entrena (6 pasadas)
py baby_gpt.py "def suma" --modelo checkpoints/baby_gpt.pt
```

Con GPU NVIDIA, cambiar `cpu` por `cu132` en la primera línea. Para Colab: `py armar_colab.py` arma un zip, se sube
a la raíz de Google Drive y se abre `colab.ipynb`.

`baby_gpt.py` tiene todo el modelo en un solo archivo, comentado, para leerlo de arriba a abajo. Los `paso*.py` son
el mismo camino por etapas, cada una con sus pruebas.

## Cómo se hizo

Dirigí el proyecto trabajando con agentes de IA, que escribieron el código (los commits dicen *co-authored by*). Yo
tomé las decisiones (qué datos usar, qué hacer con las firmas, cuándo seguir) y cada paso se verificó con pruebas
antes de avanzar.

## Licencia

Código bajo [licencia MIT](LICENSE). El código Python del que salen el tokenizador y los datos es de sus autores y
tiene su propia licencia (PSF).
