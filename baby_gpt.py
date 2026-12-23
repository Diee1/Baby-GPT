"""
Baby GPT en un solo archivo, para estudiarlo de arriba a abajo.

Es el mismo codigo que esta repartido en los pasos (paso2 ... paso9), juntado en orden de lectura:

    1. Embeddings ............ que token es y en que posicion esta
    2. Atencion de varias cabezas  cada token mira a los anteriores (nunca a los siguientes)
    3. Bloque Transformer .... atencion + red feed-forward, con LayerNorm y residual
    4. GPT ................... embeddings + 6 bloques + cabeza que da un puntaje por token
    5. Datos ................. lotes al azar de los .bin
    6. Entrenamiento ......... calendario de lr, AdamW, recorte de gradientes
    7. Generacion ............ temperatura y top-k

Como usarlo (desde la carpeta del proyecto):
    py baby_gpt.py                 escribe con el modelo entrenado (checkpoints/paso9_best.pt)
    py baby_gpt.py "def suma"      idem, empezando con ese texto
    py baby_gpt.py entrenar        entrena de cero como el paso 9 (necesita data/*.bin: correr paso6_datos.py)
        --pasadas 20               cuantas vueltas a los datos (por defecto 6)
        --salida carpeta           donde guardar (por defecto checkpoints/). Si ahi hay un ultimo.pt, SIGUE desde ahi
    py baby_gpt.py --modelo ruta   escribe con otro checkpoint

Formas de los tensores, que es lo que mas confunde:
    B = lote (cuantas secuencias a la vez), T = posicion dentro del contexto,
    C = dimension del vector de cada token (dim = 256). Casi todo el modelo transforma tensores (B, T, C).
"""
import argparse, math, os, sys, time, pathlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

AQUI = pathlib.Path(__file__).parent

# Configuracion del modelo de referencia (paso 9): 6.895.616 parametros.
CONFIG = dict(vocab=8192, ctx=256, dim=256, layers=6, heads=4)


# =====================================================================================================================
# 1. EMBEDDINGS (paso 2)
# Cada token (un numero de 0 a 8191) se convierte en un vector de 256 numeros que el modelo aprende.
# Se le suma otro vector que dice en que posicion esta, porque la atencion por si sola no sabe del orden.
# =====================================================================================================================
class Embeddings(nn.Module):
    def __init__(self, vocab, ctx, dim):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)   # que token es:     tabla de 8192 x 256
        self.pos = nn.Embedding(ctx, dim)     # en que posicion:  tabla de 256 x 256

    def forward(self, ids):                   # ids: (B, T) numeros de token
        pos = torch.arange(ids.shape[1], device=ids.device)
        return self.tok(ids) + self.pos(pos)  # (B, T, C)


# =====================================================================================================================
# 2. ATENCION CAUSAL DE VARIAS CABEZAS (pasos 2 y 3)
# Cada token arma tres vectores:
#   q (query, "que busco"), k (key, "que ofrezco") y v (value, "que informacion llevo").
# scores = q @ k^T es una tabla T x T: la fila i dice cuanto le interesa al token i cada token j.
# La MASCARA tapa con -inf lo que esta a la derecha de la diagonal (el futuro); el softmax lo vuelve probabilidad 0.
# Sin la mascara el modelo haria trampa: veria el token que tiene que adivinar.
# Dividir por raiz(hd) evita que los numeros crezcan y el softmax se vuelva demasiado "duro".
#
# Varias cabezas: los 256 canales se parten en 4 grupos de 64 y cada grupo hace su propia atencion
# (cada cabeza puede fijarse en algo distinto). No suma parametros: los mismos canales, repartidos.
# =====================================================================================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, dim, ctx, heads):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)   # q, k y v juntos en una sola multiplicacion
        self.out = nn.Linear(dim, dim, bias=False)       # mezcla lo que encontraron las cabezas
        # tabla triangular de "si/no": True donde se puede mirar (el pasado y uno mismo). No se aprende.
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx)).bool())

    def forward(self, x):                                # x: (B, T, C)
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)           # tres tensores (B, T, C)
        hd = C // self.h                                 # canales por cabeza: 64
        # el truco: (B, T, C) -> (B, T, h, hd) -> (B, h, T, hd), asi cada cabeza trabaja por separado
        q, k, v = (t.view(B, T, self.h, hd).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)                     # (B, h, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))      # tapar el futuro
        y = F.softmax(scores, dim=-1) @ v                                    # promedio pesado de los v: (B, h, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                     # volver a pegar las cabezas
        return self.out(y)


# =====================================================================================================================
# 3. BLOQUE TRANSFORMER (paso 4)
#   x = x + atencion(LayerNorm(x))      la atencion MEZCLA informacion entre posiciones
#   x = x + feed_forward(LayerNorm(x))  la feed-forward PROCESA cada posicion por separado (256 -> 1024 -> 256)
# El "x + ..." es la conexion residual: como un envio a un bus de efectos, la señal seca pasa siempre y el bloque
# solo suma lo suyo encima. Asi cada capa arranca casi transparente y la informacion atraviesa muchas capas.
# LayerNorm antes de cada parte es el trim de ganancia: deja la señal a un nivel parejo.
# Parametros por bloque: atencion 262.144 + feed-forward 525.568 + 2 LayerNorm 1.024 = 788.736.
# =====================================================================================================================
class Block(nn.Module):
    def __init__(self, dim, ctx, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, ctx, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# =====================================================================================================================
# 4. EL GPT (paso 5)
# embeddings -> 6 bloques -> LayerNorm final -> cabeza: un puntaje ("logit") para cada uno de los 8192 tokens,
# en cada posicion. El puntaje mas alto es el token que el modelo cree que viene despues.
# Weight tying: la cabeza usa LA MISMA tabla que el embedding de tokens (no suma parametros). Tiene sentido:
# "que vector representa a este token" y "a que token se parece este vector" son la misma pregunta al reves.
# La perdida (cross entropy) mide cuanta probabilidad le dio al token correcto. Al empezar, ~ln(8192) = 9,01:
# reparte parejo entre todos. Con perdida L, duda como si eligiera entre e^L opciones (3,21 -> ~25).
# =====================================================================================================================
class GPT(nn.Module):
    def __init__(self, vocab=8192, ctx=256, dim=256, layers=6, heads=4):
        super().__init__()
        self.emb = Embeddings(vocab, ctx, dim)
        self.blocks = nn.ModuleList(Block(dim, ctx, heads) for _ in range(layers))
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.emb.tok.weight          # weight tying
        self.apply(self._init)

    def _init(self, m):
        # pesos iniciales chicos y al azar (desvio 0,02); sesgos en cero
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids, targets=None):               # ids: (B, T)
        x = self.emb(ids)                               # (B, T, C)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))                # (B, T, vocab)
        loss = None
        if targets is not None:
            # reshape y no view: los objetivos suelen venir de recortar (datos[:, 1:]) y no son continuos en memoria
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# =====================================================================================================================
# 5. DATOS (paso 6)
# Los archivos ya estan convertidos a tokens en data/train.bin y data/val.bin (uint16, un <|endoftext|> entre archivo
# y archivo). Un lote son B pedazos de T tokens tomados al azar; la respuesta "y" es "x" corrido un lugar:
# en cada posicion, el modelo tiene que adivinar el token que sigue.
# =====================================================================================================================
def get_batch(data, B, T, gen=None):
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + T + 1].astype(np.int64)) for i in ix])
    return x, y


# =====================================================================================================================
# 6. ENTRENAMIENTO (pasos 7 y 9)
# Calendario de lr: sube de a poco 100 pasos (fade in: al principio el modelo esta en cualquier lado) y despues
# baja en curva hasta un decimo (fade out: ajustes finos al final).
# AdamW con weight decay solo para las matrices: tira los pesos hacia 0 para que no crezcan de mas, pero las
# ganancias de LayerNorm tienen que rondar 1 (tirarlas a 0 seria bajarle el trim de a poco).
# Recorte de gradientes: un limitador; si un lote raro pide una correccion gigante, la recorta.
# =====================================================================================================================
def get_lr(step, max_steps, lr_max=1e-3, warmup=100, lr_min=1e-4):
    if step < warmup:
        return lr_max * (step + 1) / warmup
    t = (step - warmup) / max(1, max_steps - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t))

@torch.no_grad()
def eval_loss(model, data, B, T, iters=50, seed=1234):
    """Promedio sobre los MISMOS lotes cada vez (generador con semilla fija): asi las mediciones se comparan."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device
    ls = []
    for _ in range(iters):
        x, y = get_batch(data, B, T, gen)
        ls.append(model(x.to(dev), y.to(dev))[1].item())
    model.train()
    return sum(ls) / len(ls)

# Para REANUDAR no alcanza con los pesos: AdamW guarda un promedio de los gradientes anteriores (su "memoria"),
# el calendario de lr depende del paso, y los lotes salen del generador al azar. Con las tres cosas guardadas,
# cortar y seguir da lo mismo que no haber cortado.
def guardar_seguro(datos, ruta):
    """Escribe en un archivo aparte y recien despues lo renombra: si se corta a mitad, queda el anterior entero."""
    tmp = str(ruta) + ".tmp"
    torch.save(datos, tmp)
    os.replace(tmp, ruta)

def train(model, train_data, val_data, pasadas=6, B=8, T=256, eval_every=250, ckpt=None, estado=None):
    dev = next(model.parameters()).device
    pasos = round(pasadas * len(train_data) / (B * T))
    decay = [p for p in model.parameters() if p.dim() >= 2]       # matrices y tablas
    no_decay = [p for p in model.parameters() if p.dim() < 2]     # ganancias y sesgos
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=1e-3, betas=(0.9, 0.95))
    best, inicio = float("inf"), 0
    if estado and os.path.exists(estado):
        e = torch.load(estado, map_location="cpu", weights_only=True)
        if e["pasos"] != pasos or e["B"] != B or e["T"] != T:
            sys.exit(f"{estado} es de una corrida de {e['pasos']} pasos y esta es de {pasos}: "
                     "usa las mismas --pasadas, u otra --salida")
        model.load_state_dict(e["model"])
        opt.load_state_dict(e["opt"])
        torch.set_rng_state(e["azar"])
        best, inicio = e["best"], e["paso"]
        print(f"sigo desde el paso {inicio} de {pasos}", flush=True)
    t0 = time.time()
    for step in range(inicio, pasos + 1):
        if step % eval_every == 0 or step == pasos:
            tr, va = eval_loss(model, train_data, B, T), eval_loss(model, val_data, B, T)
            print(f"{step:5d}/{pasos}  train {tr:.3f}  val {va:.3f}  lr {opt.param_groups[0]['lr']:.2e}"
                  f"  {(time.time() - t0) / 60:.1f} min", flush=True)
            if va < best and ckpt:
                best = va
                guardar_seguro({"model": model.state_dict(), "config": CONFIG, "paso": step, "val": va}, ckpt)
            if estado:
                guardar_seguro({"model": model.state_dict(), "opt": opt.state_dict(), "azar": torch.get_rng_state(),
                                "paso": step, "pasos": pasos, "B": B, "T": T, "best": best}, estado)
        if step == pasos:
            break
        for g in opt.param_groups:
            g["lr"] = get_lr(step, pasos)
        x, y = get_batch(train_data, B, T)
        _, loss = model(x.to(dev), y.to(dev))       # 1) cuanto le erro
        opt.zero_grad(set_to_none=True)
        loss.backward()                             # 2) hacia donde mover cada peso (gradiente)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 3) limitador
        opt.step()                                  # 4) mover los pesos un poquito
    return best


# =====================================================================================================================
# 7. GENERACION (paso 8)
# Escribe de a un token: mira los ultimos 256, toma los puntajes de la ultima posicion y SORTEA el siguiente.
# Temperatura: divide los puntajes. Baja (0,2) = casi siempre lo mas probable (se loopea); alta (1,5) = ensalada.
# Top-k: sortea solo entre los k mas probables (un filtro que corta las notas fuera de escala).
# =====================================================================================================================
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


# =====================================================================================================================
# Para usarlo desde la linea de comandos
# =====================================================================================================================
def cargar(ruta=AQUI / "checkpoints" / "paso9_best.pt", dev="cpu"):
    # carga segura (weights_only): solo tensores y datos simples. El checkpoint del paso 9 trae la version de torch como
    # objeto TorchVersion; se habilita ese tipo puntual en lugar de apagar la proteccion.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(ruta, map_location=dev, weights_only=True)
    model = GPT(**ck["config"]).to(dev)
    model.load_state_dict(ck["model"])
    return model, ck

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(AQUI / "tok_py_8k.json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ap = argparse.ArgumentParser()
    ap.add_argument("texto", nargs="?", default="def", help='"entrenar", o el texto con el que empezar')
    ap.add_argument("--pasadas", type=float, default=6)
    ap.add_argument("--salida", type=pathlib.Path, default=AQUI / "checkpoints")
    ap.add_argument("--modelo", type=pathlib.Path, default=AQUI / "checkpoints" / "paso9_best.pt")
    args = ap.parse_args()

    if args.texto == "entrenar":
        torch.manual_seed(0)
        tr = np.memmap(AQUI / "data" / "train.bin", dtype=np.uint16, mode="r")
        va = np.memmap(AQUI / "data" / "val.bin", dtype=np.uint16, mode="r")
        model = GPT(**CONFIG).to(dev)
        print(f"{sum(p.numel() for p in model.parameters()):,} parametros, en {dev}")
        args.salida.mkdir(parents=True, exist_ok=True)
        train(model, tr, va, pasadas=args.pasadas, ckpt=args.salida / "baby_gpt.pt",
              estado=args.salida / "ultimo.pt")
    else:
        model, ck = cargar(args.modelo, dev=dev)
        print(f"modelo del paso {ck['paso']} (val {ck['val']:.3f})\n" + "-" * 60)
        torch.manual_seed(0)
        ids = torch.tensor([tok.encode(args.texto).ids], device=dev)
        print(tok.decode(generate(model, ids, 200, temperature=0.8, top_k=50)[0].tolist()))
