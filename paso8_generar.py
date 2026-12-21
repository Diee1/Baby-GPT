# Paso 8: que escriba sorteando (temperatura y top-k). Antes, medir train y val de la misma forma.
import sys, numpy as np, torch, torch.nn.functional as F
from paso5_gpt import GPT
from paso6_datos import get_batch, tok, DATA
from paso7_entrenar import eval_loss, CKPT

sys.stdout.reconfigure(encoding="utf-8")

@torch.no_grad()
def generate(model, ids, n_new, temperature=1.0, top_k=None):
    model.eval()
    ctx = model.emb.pos.num_embeddings
    for _ in range(n_new):
        logits, _ = model(ids[:, -ctx:])          # no pasarse del contexto
        logits = logits[:, -1, :] / temperature   # solo la ultima posicion
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)   # el sorteo
        ids = torch.cat([ids, nxt], dim=1)
    return ids

@torch.no_grad()
def greedy(model, ids, n_new):
    """Siempre el mas probable (lo que se hizo en el paso 7), para comparar."""
    model.eval()
    ctx = model.emb.pos.num_embeddings
    for _ in range(n_new):
        logits, _ = model(ids[:, -ctx:])
        ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ids

def ceros(texto):
    """La racha mas larga de ceros seguidos: mide el bucle."""
    mejor = act = 0
    for c in texto:
        act = act + 1 if c == "0" else 0
        mejor = max(mejor, act)
    return mejor

if __name__ == "__main__":
    model = GPT()
    model.load_state_dict(torch.load(CKPT / "best.pt"))
    train_data = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")

    # 0) train y val medidos igual (promedio de lotes), con dos tamanos para ver cuanto se mueve
    print("0) perdida del modelo guardado, medida igual en los dos lados:")
    for iters in (20, 100):
        torch.manual_seed(1)
        tr = eval_loss(model, train_data, 8, 256, iters)
        torch.manual_seed(1)
        va = eval_loss(model, val_data, 8, 256, iters)
        print(f"   promedio de {iters:3} lotes: train {tr:.3f}  val {va:.3f}  diferencia {va - tr:+.3f}")

    start = torch.tensor([tok.encode("def").ids])   # sin espacio final
    print("\n   (el inicio 'def' es", tok.encode("def").tokens, "; 'def ' seria", tok.encode("def ").tokens, ")")

    print("\n-- comparacion: siempre el mas probable, empezando por 'def' (sin espacio):")
    t = tok.decode(greedy(model, start, 100)[0].tolist())
    print(t); print(f"   [racha de ceros: {ceros(t)}]")

    experimentos = [(0.2, None), (0.8, None), (1.5, None), (1.0, None), (1.0, 50), (0.8, 50)]
    for temp, k in experimentos:
        torch.manual_seed(0)
        t = tok.decode(generate(model, start, 100, temperature=temp, top_k=k)[0].tolist())
        print(f"\n-- temperatura {temp}, top_k {k}:")
        print(t); print(f"   [racha de ceros: {ceros(t)}]")
