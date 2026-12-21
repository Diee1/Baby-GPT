# Tokenizador BPE para codigo Python, entrenado con la biblioteca estandar (licencia PSF).
# Cambios respecto del original:
#  - se separa un 5 % de archivos (uno de cada 20) que el tokenizador nunca ve, para medir de verdad
#  - los archivos se leen en UTF-8 estricto: los que no lo son se informan y quedan afuera
#  - la ida y vuelta se prueba en TODOS los archivos, no en uno
#  - (21/12/2026) se entrena con la copia LIMPIA del corpus (corpus.py: firmas -> <AUTOR>, mails -> <MAIL>),
#    y <AUTOR> y <MAIL> son un token entero cada uno. Orden: limpiar -> tokenizador -> .bin (paso6_datos.py)
import sys, pathlib, collections
from tokenizers import Tokenizer, AddedToken, models, trainers, pre_tokenizers, decoders
import corpus

sys.stdout.reconfigure(encoding="utf-8")
aqui = pathlib.Path(__file__).parent

lib, entreno, prueba, reemplazos = corpus.armar_corpus()
lib = corpus.CORPUS                        # de aca en adelante, las rutas son de la copia limpia
textos = {p: p.read_text(encoding="utf-8") for p in entreno + prueba}
print(len(entreno) + len(prueba), "archivos;", len(entreno), "para entrenar,", len(prueba), "de prueba;",
      f"reemplazos: {reemplazos['autor']} firmas, {reemplazos['mail']} mails")
mb = sum(len(textos[p].encode("utf-8")) for p in entreno) / 1e6
print(f"datos de entrenamiento: {mb:.1f} MB")

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Digits(individual_digits=True),
    pre_tokenizers.ByteLevel(add_prefix_space=False),
])
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=8192 - 2,                   # + <AUTOR> y <MAIL> = 8192
    special_tokens=["<|endoftext|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tok.train([str(p) for p in entreno], trainer)
# los marcadores van DESPUES de entrenar: agregados antes, el entrenador reusaba sus numeros (0 y 1) y se pisaban.
# No son "special": se escriben al decodificar, como cualquier texto.
tok.add_tokens([AddedToken(corpus.AUTOR, normalized=False, special=False),
                AddedToken(corpus.MAIL, normalized=False, special=False)])
tok.save(str(aqui / "tok_py_8k.json"))
tok = Tokenizer.from_file(str(aqui / "tok_py_8k.json"))   # se mide con el que quedo guardado, el que se usa
print("vocabulario:", tok.get_vocab_size())

def medir(lista):
    chars = toks = 0
    fallas = []
    usados = collections.Counter()
    for p in lista:
        t = textos[p]
        ids = tok.encode(t).ids
        usados.update(ids)
        chars += len(t); toks += len(ids)
        if tok.decode(ids) != t:
            fallas.append(p)
    return chars, toks, fallas, usados

c, t, f, usados = medir(entreno)
print(f"entrenamiento: {c} caracteres, {t} tokens, {c/t:.2f} car/token, ida y vuelta fallida en {len(f)}")
c2, t2, f2, _ = medir(prueba)
print(f"prueba (nunca vistos): {c2} caracteres, {t2} tokens, {c2/t2:.2f} car/token, ida y vuelta fallida en {len(f2)}")
for p in f + f2:
    print("   falla:", p.relative_to(lib))

# cuantos tokens del vocabulario casi no aparecen (el modelo los aprenderia mal)
raros = sum(1 for i in range(tok.get_vocab_size()) if usados[i] < 10)
print(f"tokens que aparecen menos de 10 veces en el entrenamiento: {raros} de {tok.get_vocab_size()}")

ej = 'def suma(a, b):\n    """Devuelve a + b."""\n    return a + b  # 2024\n'
print("ejemplo:", tok.encode(ej).tokens)
firma = "# Copyright (C) 2001 <AUTOR>. Written by <AUTOR> <<MAIL>>\n"
print("firma:", tok.encode(firma).tokens)
print("<AUTOR> y <MAIL> son un token cada uno:",
      len(tok.encode(corpus.AUTOR).ids) == 1 and len(tok.encode(corpus.MAIL).ids) == 1)
# pedazos de nombres que antes podian ganarse un lugar en el vocabulario
vocab = {k.replace("Ġ", "").lower() for k in tok.get_vocab()}
nombres = ["guido", "rossum", "lemburg", "warsaw", "quinlan", "lundh", "oudkerk", "sajip", "ward"]
print("nombres de autores enteros en el vocabulario:", [n for n in nombres if n in vocab] or "ninguno")
