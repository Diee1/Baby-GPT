# Paso 2: embeddings + atencion causal de una cabeza, con la prueba de cordura.
import math, torch, torch.nn as nn, torch.nn.functional as F

class Embeddings(nn.Module):
    def __init__(self, vocab, ctx, dim):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)   # que token es
        self.pos = nn.Embedding(ctx, dim)     # en que posicion esta
    def forward(self, ids):                   # ids: (B, T)
        pos = torch.arange(ids.shape[1], device=ids.device)
        return self.tok(ids) + self.pos(pos)  # (B, T, C)

class CausalSelfAttention(nn.Module):         # una sola cabeza, a proposito
    def __init__(self, dim, ctx, usar_mascara=True):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.usar_mascara = usar_mascara
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx)).bool())
    def forward(self, x):                     # x: (B, T, C)
        B, T, C = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(C)           # (B, T, T)
        if self.usar_mascara:
            scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        return F.softmax(scores, dim=-1) @ v                      # (B, T, C)

def prueba(usar_mascara):
    torch.manual_seed(0)
    emb, att = Embeddings(100, 16, 32), CausalSelfAttention(32, 16, usar_mascara)
    a = torch.randint(0, 100, (1, 10))
    b = a.clone(); b[0, 7] = (b[0, 7] + 1) % 100      # cambio solo el token 7
    ya, yb = att(emb(a)), att(emb(b))
    print("  posiciones 0-6 iguales:  ", torch.allclose(ya[:, :7], yb[:, :7]))
    print("  posiciones 7-9 distintas:", not torch.allclose(ya[:, 7:], yb[:, 7:]))
    d = (ya - yb).abs().amax(dim=-1)[0]
    print("  diferencia maxima por posicion:", [f"{x:.1e}" for x in d.tolist()])

if __name__ == "__main__":
    print("CON mascara:")
    prueba(True)
    print("SIN mascara:")
    prueba(False)
