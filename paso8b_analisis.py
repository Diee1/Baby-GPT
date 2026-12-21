# Paso 8b: dos chequeos sobre el modelo del paso 7 (best.pt).
#  1) perdida por token de cada archivo (train y val): los mas dificiles y los mas faciles, con su tamano
#  2) que token viene despues de un espacio suelto ("Ġ" solo) en train.bin
import sys, io, tokenize as pytok, collections, statistics, numpy as np, torch, torch.nn.functional as F
from paso5_gpt import GPT
from paso6_datos import tok, EOT, DATA
from paso7_entrenar import CKPT
import corpus

sys.stdout.reconfigure(encoding="utf-8")
T = 256

@torch.no_grad()
def perdida_archivo(model, ids):
    """Perdida promedio por token de un archivo entero, en ventanas de 256 sin solaparse.
    Cada ventana arranca sin contexto (como cuando el modelo empieza un archivo)."""
    ids = torch.tensor(ids)
    total, n = 0.0, 0
    ventanas = [(s, min(s + T, len(ids) - 1)) for s in range(0, len(ids) - 1, T)]
    llenas = [s for s, e in ventanas if e - s == T]
    for i in range(0, len(llenas), 32):                      # las ventanas completas, de a 32
        x = torch.stack([ids[s:s + T] for s in llenas[i:i + 32]])
        y = torch.stack([ids[s + 1:s + T + 1] for s in llenas[i:i + 32]])
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    for s, e in ventanas:                                      # la ultima, si quedo corta
        if e - s < T:
            logits, _ = model(ids[s:e][None])
            total += F.cross_entropy(logits[0], ids[s + 1:e + 1], reduction="sum").item()
            n += e - s
    return total / n, n

def prosa(texto):
    """Fraccion de caracteres que son comentarios o textos entre comillas (docstrings incluidos)."""
    try:
        toks = list(pytok.generate_tokens(io.StringIO(texto).readline))
    except (pytok.TokenError, SyntaxError, IndentationError):
        return float("nan")
    c = sum(len(t.string) for t in toks if t.type in (pytok.COMMENT, pytok.STRING))
    return c / max(1, len(texto))

def grupo(rel):
    return "encodings" if rel.startswith("encodings/") else rel.split("/")[0] if "/" in rel else "(raiz)"

if __name__ == "__main__":
    model = GPT()
    model.load_state_dict(torch.load(CKPT / "best.pt"))
    model.eval()
    _, entreno, prueba, _ = corpus.armar_corpus()

    filas = []
    for conj, files in (("train", entreno), ("val", prueba)):
        for p in files:
            texto = p.read_text(encoding="utf-8")
            # como en los .bin: cada archivo viene despues del <|endoftext|> del anterior (y los vacios no rompen)
            ids = [EOT] + tok.encode(texto).ids + [EOT]
            l, n = perdida_archivo(model, ids)
            rel = p.relative_to(corpus.CORPUS).as_posix()
            filas.append(dict(conj=conj, rel=rel, loss=l, n=n, prosa=prosa(texto), grupo=grupo(rel)))

    print("=== 1) perdida por archivo ===")
    for conj in ("train", "val"):
        fs = [f for f in filas if f["conj"] == conj]
        prom = sum(f["loss"] * f["n"] for f in fs) / sum(f["n"] for f in fs)
        print(f"\n[{conj}] {len(fs)} archivos, {sum(f['n'] for f in fs):,} tokens, perdida promedio por token {prom:.3f}")
        fs.sort(key=lambda f: -f["loss"])
        for titulo, lista in (("mas dificiles", fs[:10]), ("mas faciles", fs[-10:][::-1])):
            print(f"  {titulo}:")
            for f in lista:
                print(f"    {f['loss']:.2f}  {f['n']:7,} tok  prosa {f['prosa']:4.0%}  {f['rel']}")

    # relacion con el tamano y con la prosa (sobre los archivos de mas de 1000 tokens, para no mezclar el efecto de ser corto)
    tr = [f for f in filas if f["conj"] == "train"]
    def corr(a, b):
        a, b = np.array(a), np.array(b); ok = ~(np.isnan(a) | np.isnan(b))
        return float(np.corrcoef(a[ok], b[ok])[0, 1])
    grandes = [f for f in tr if f["n"] >= 1000]
    print(f"\ncorrelacion perdida ~ log(tamano), train: {corr([f['loss'] for f in tr], [np.log(f['n']) for f in tr]):+.2f}")
    print(f"correlacion perdida ~ prosa, train (>=1000 tokens): {corr([f['loss'] for f in grandes], [f['prosa'] for f in grandes]):+.2f}")
    chicos = [f for f in tr if f["n"] < 300]
    print(f"archivos de menos de 300 tokens en train: {len(chicos)}, perdida mediana {statistics.median(f['loss'] for f in chicos):.2f} "
          f"(los de >=1000: {statistics.median(f['loss'] for f in grandes):.2f})")

    # de donde sale la diferencia train/val: composicion por grupo
    print("\nComposicion por grupo (porcentaje de los tokens de cada conjunto, y perdida promedio del grupo):")
    tot = {c: sum(f["n"] for f in filas if f["conj"] == c) for c in ("train", "val")}
    grupos = collections.defaultdict(lambda: {"train": [0, 0.0], "val": [0, 0.0]})
    for f in filas:
        g = grupos[f["grupo"]][f["conj"]]; g[0] += f["n"]; g[1] += f["loss"] * f["n"]
    for nombre, g in sorted(grupos.items(), key=lambda kv: -(kv[1]["train"][0] + kv[1]["val"][0]))[:12]:
        def celda(c):
            n, s = g[c]
            return f"{n / tot[c]:6.1%} {('%.2f' % (s / n)) if n else '  - '}"
        print(f"  {nombre:20} train {celda('train')}   val {celda('val')}")
    # que perdida tendria val si tuviera la misma mezcla de grupos que train
    ajustada = 0.0; peso = 0.0
    for g in grupos.values():
        if g["val"][0] and g["train"][0]:
            w = g["train"][0] / tot["train"]
            ajustada += w * g["val"][1] / g["val"][0]; peso += w
    print(f"  val con la mezcla de grupos de train (solo grupos presentes en los dos): {ajustada / peso:.3f}")
    prosa_tok = {c: sum(f["prosa"] * f["n"] for f in filas if f["conj"] == c and f["prosa"] == f["prosa"]) /
                    sum(f["n"] for f in filas if f["conj"] == c and f["prosa"] == f["prosa"]) for c in ("train", "val")}
    print(f"  prosa promedio (pesada por tokens): train {prosa_tok['train']:.0%}, val {prosa_tok['val']:.0%}")

    print("\n=== 2) que viene despues de un espacio suelto ===")
    data = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    esp = tok.token_to_id("Ġ")
    pos = np.nonzero(data[:-1] == esp)[0]
    sig = collections.Counter(data[pos + 1].tolist())
    print(f"'Ġ' suelto aparece {len(pos):,} veces ({len(pos) / len(data):.1%} de los tokens)")
    digitos = {tok.token_to_id(str(d)) for d in range(10)}
    for t, c in sig.most_common(10):
        print(f"  {c / len(pos):6.1%}  {tok.id_to_token(t)!r}")
    print(f"  dígitos en total: {sum(c for t, c in sig.items() if t in digitos) / len(pos):.1%}")
