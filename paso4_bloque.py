# Paso 4: el bloque Transformer (atencion + red feed-forward, normalizacion antes, residual alrededor).
import torch, torch.nn as nn
from paso2_atencion import Embeddings
from paso3_cabezas import MultiHeadAttention

class Block(nn.Module):
    def __init__(self, dim, ctx, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, ctx, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # mezcla informacion entre posiciones
        x = x + self.mlp(self.ln2(x))    # procesa cada posicion por separado
        return x

if __name__ == "__main__":
    torch.manual_seed(0)
    emb, blk = Embeddings(100, 16, 32), Block(32, 16, 4)
    a = torch.randint(0, 100, (1, 10))
    x = emb(a)

    # 1) forma
    y = blk(x)
    print("1) forma de entrada:", tuple(x.shape), " forma de salida:", tuple(y.shape))

    # extra: el bloque entero sigue siendo causal
    b = a.clone(); b[0, 7] = (b[0, 7] + 1) % 100
    yb = blk(emb(b))
    print("   causal: posiciones 0-6 iguales:", torch.equal(y[:, :7], yb[:, :7]),
          "| 7-9 distintas:", not torch.allclose(y[:, 7:], yb[:, 7:]))

    # 2) residual: con las salidas en cero, el bloque devuelve exactamente su entrada
    with torch.no_grad():
        blk.attn.out.weight.zero_()
        blk.mlp[2].weight.zero_()
        blk.mlp[2].bias.zero_()
    y0 = blk(x)
    print("2) residual: salida == entrada exactamente:", torch.equal(y0, x),
          f"(diferencia maxima {(y0 - x).abs().max().item():.1e})")

    # 3) parametros de un bloque con dim=256
    m = Block(256, 512, 4)
    partes = {
        "atencion (qkv + out)": sum(p.numel() for p in m.attn.parameters()),
        "feed-forward (256->1024->256, con bias)": sum(p.numel() for p in m.mlp.parameters()),
        "2 LayerNorm (peso + bias)": sum(p.numel() for p in [*m.ln1.parameters(), *m.ln2.parameters()]),
    }
    print("3) parametros de un bloque con dim=256:")
    for k, v in partes.items():
        print(f"   {k:42} {v:>9,}")
    print(f"   {'TOTAL':42} {sum(p.numel() for p in m.parameters()):>9,}")
