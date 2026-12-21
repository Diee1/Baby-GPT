# Paso 3: atencion de varias cabezas, con pruebas de causalidad, forma y parametros.
import math, time, torch, torch.nn as nn, torch.nn.functional as F
from paso2_atencion import Embeddings

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, ctx, heads):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)   # q, k, v juntos
        self.out = nn.Linear(dim, dim, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx)).bool())
    def forward(self, x):                                # (B, T, C)
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        hd = C // self.h
        q, k, v = (t.view(B, T, self.h, hd).transpose(1, 2) for t in (q, k, v))  # (B, h, T, hd)
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)                          # (B, h, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        y = F.softmax(scores, dim=-1) @ v                                         # (B, h, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)

if __name__ == "__main__":
    # 1) causalidad
    torch.manual_seed(0)
    emb, att = Embeddings(100, 16, 32), MultiHeadAttention(32, 16, 4)
    a = torch.randint(0, 100, (1, 10))
    b = a.clone(); b[0, 7] = (b[0, 7] + 1) % 100
    ya, yb = att(emb(a)), att(emb(b))
    print("1) posiciones 0-6 iguales:  ", torch.allclose(ya[:, :7], yb[:, :7]))
    print("   posiciones 7-9 distintas:", not torch.allclose(ya[:, 7:], yb[:, 7:]))
    # 2) forma
    print("2) forma de entrada:", tuple(emb(a).shape), " forma de salida:", tuple(ya.shape))
    # 3) parametros con dim=256
    print("3) parametros con dim=256:")
    for h in (1, 4, 8):
        m = MultiHeadAttention(256, 512, h)
        print(f"   {h} cabeza(s): {sum(p.numel() for p in m.parameters()):,}")
    # 4) cuanto tarda segun las cabezas (CPU), mismo dim
    print("4) tiempo en CPU, dim=256, contexto 512, lote 8:")
    x = torch.randn(8, 512, 256)
    for h in (1, 4, 8):
        m = MultiHeadAttention(256, 512, h)
        with torch.no_grad():
            m(x)
            t0 = time.perf_counter()
            for _ in range(10): m(x)
        print(f"   {h} cabeza(s): {(time.perf_counter() - t0) / 10 * 1000:.1f} ms")
