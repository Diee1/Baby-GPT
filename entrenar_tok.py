# Tokenizador BPE para codigo Python, entrenado con la biblioteca estandar (licencia PSF).
# Cambios respecto del original:
#  - se separa un 5 % de archivos (uno de cada 20) que el tokenizador nunca ve, para medir de verdad
#  - los archivos se leen en UTF-8 estricto: los que no lo son se informan y quedan afuera
#  - la ida y vuelta se prueba en TODOS los archivos, no en uno
import sys, sysconfig, pathlib, collections
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

sys.stdout.reconfigure(encoding="utf-8")
aqui = pathlib.Path(__file__).parent

lib = pathlib.Path(sysconfig.get_paths()["stdlib"])
skip = {"site-packages", "test", "tests", "idle_test"}
todos = sorted(p for p in lib.rglob("*.py") if not skip & set(p.parts))

textos, malos = {}, []
for p in todos:
    try:
        textos[p] = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        malos.append(p)
files = [p for p in todos if p in textos]
prueba = files[::20]                       # 5 % que no se usa para entrenar
entreno = [p for p in files if p not in set(prueba)]
print(len(todos), "archivos;", len(malos), "no son UTF-8;", len(entreno), "para entrenar,", len(prueba), "de prueba")
for p in malos:
    print("   no UTF-8:", p.relative_to(lib))
mb = sum(len(textos[p].encode("utf-8")) for p in entreno) / 1e6
print(f"datos de entrenamiento: {mb:.1f} MB")

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Digits(individual_digits=True),
    pre_tokenizers.ByteLevel(add_prefix_space=False),
])
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=8192,
    special_tokens=["<|endoftext|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tok.train([str(p) for p in entreno], trainer)
tok.save(str(aqui / "tok_py_8k.json"))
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
