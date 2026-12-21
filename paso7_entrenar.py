# Paso 7: el ciclo de entrenamiento (calendario de lr, recorte de gradientes, validacion, guardar el mejor).
# Corrida corta en CPU para ver que el aparato funciona; el entrenamiento real viene despues.
import math, time, pathlib, numpy as np, torch
from paso5_gpt import GPT
from paso6_datos import get_batch, tok, DATA

AQUI = pathlib.Path(__file__).parent
CKPT = AQUI / "checkpoints"                  # en .gitignore

def get_lr(step, max_steps, lr_max=1e-3, warmup=100, lr_min=1e-4):
    if step < warmup:
        return lr_max * (step + 1) / warmup                      # calentamiento: sube de a poco
    t = (step - warmup) / max(1, max_steps - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t))   # despues baja en curva

@torch.no_grad()
def eval_loss(model, data, B, T, iters=20):
    model.eval()
    ls = [model(*get_batch(data, B, T))[1].item() for _ in range(iters)]
    model.train()
    return sum(ls) / len(ls)

def train(model, train_data, val_data, steps=300, B=8, T=256, eval_every=50):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            betas=(0.9, 0.95), weight_decay=0.1)
    best = float("inf")
    CKPT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = get_lr(step, steps)
        x, y = get_batch(train_data, B, T)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norma = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # recorte: evita pasos gigantes
        opt.step()
        if step % eval_every == 0 or step == steps - 1:
            v = eval_loss(model, val_data, B, T)
            marca = ""
            if v < best:
                best = v
                torch.save(model.state_dict(), CKPT / "best.pt")
                marca = "  <- mejor, guardado"
            print(f"{step:4d} train {loss.item():.3f} val {v:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"grad {norma:.2f}  ({time.perf_counter() - t0:.0f} s){marca}", flush=True)
    return best

if __name__ == "__main__":
    # prueba 1: el calendario de lr
    S = 300
    print(f"get_lr: paso 0 = {get_lr(0, S):.2e} | fin del calentamiento (99) = {get_lr(99, S):.2e} | "
          f"ultimo paso ({S - 1}) = {get_lr(S - 1, S):.2e}")

    # pruebas 2 y 3: corrida corta
    torch.manual_seed(0)
    train_data = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    model = GPT()
    print(f"modelo: {sum(p.numel() for p in model.parameters()):,} parametros | "
          f"{S} pasos x 8 x 256 = {S * 8 * 256:,} tokens ({S * 8 * 256 / len(train_data):.0%} de los datos)")
    best = train(model, train_data, val_data, steps=S)
    print(f"mejor validacion: {best:.3f}")

    # de yapa: que escriba un poco el mejor modelo (eligiendo siempre lo mas probable)
    model.load_state_dict(torch.load(CKPT / "best.pt"))
    model.eval()
    ids = torch.tensor([tok.encode("def ").ids])
    with torch.no_grad():
        for _ in range(60):
            logits, _ = model(ids[:, -256:])
            ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    print("---- lo que escribe despues de 'def ':\n" + tok.decode(ids[0].tolist()) + "\n----")
