# Paso 5: el GPT completo (embeddings + pila de bloques + LayerNorm final + cabeza con weight tying).
import math, time, sysconfig, pathlib, torch, torch.nn as nn, torch.nn.functional as F
from paso2_atencion import Embeddings
from paso4_bloque import Block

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
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
    def forward(self, ids, targets=None):               # ids: (B, T)
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))                # (B, T, vocab)
        loss = None
        if targets is not None:
            # reshape y no view: los objetivos suelen venir de recortar (datos[:, 1:]) y no son continuos en memoria
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

if __name__ == "__main__":
    torch.manual_seed(0)
    m = GPT()
    n = sum(p.numel() for p in m.parameters())           # parameters() no cuenta dos veces el peso compartido
    print(f"parametros del modelo: {n:,}")

    # 3) weight tying
    print("3) weight tying: head.weight is emb.tok.weight ->", m.head.weight is m.emb.tok.weight)

    # 1) perdida inicial con tokens al azar
    ids = torch.randint(0, 8192, (8, 256))
    tgt = torch.randint(0, 8192, (8, 256))
    with torch.no_grad():
        _, loss = m(ids, tgt)
    print(f"1) perdida inicial: {loss.item():.3f}  (ln(8192) = {math.log(8192):.3f})")

    # 2) memorizar un solo lote fijo: 4 pedazos de 64 tokens de codigo real de la biblioteca estandar
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(pathlib.Path(__file__).parent / "tok_py_8k.json"))
    texto = (pathlib.Path(sysconfig.get_paths()["stdlib"]) / "textwrap.py").read_text(encoding="utf-8")
    datos = torch.tensor(tok.encode(texto).ids[:4 * 65]).view(4, 65)
    x, y = datos[:, :-1], datos[:, 1:]                   # y = x corrido un lugar: predecir el siguiente token
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    print("2) memorizar un lote de 4 x 64 tokens (textwrap.py), AdamW lr 1e-3:")
    t0 = time.perf_counter()
    for paso in range(301):
        _, loss = m(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if paso % 50 == 0:
            print(f"   paso {paso:3}: perdida {loss.item():.4f}")
    print(f"   ({time.perf_counter() - t0:.1f} s en CPU)")

    # y para ver que lo memorizo: le damos el comienzo y que siga solo (eligiendo siempre el mas probable)
    m.eval()
    ctx = x[0:1, :16]
    with torch.no_grad():
        for _ in range(48):
            logits, _ = m(ctx)
            ctx = torch.cat([ctx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    print("   texto original:  ", repr(tok.decode(x[0].tolist())))
    print("   lo que escribio: ", repr(tok.decode(ctx[0].tolist())))
    print("   identico:", torch.equal(ctx[0], x[0]))
