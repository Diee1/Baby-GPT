# Paso 9: el modelo de referencia. 6 pasadas por los datos, sin dropout a proposito, para ver cuando empieza a memorizar
# (la validacion deja de bajar y el entrenamiento sigue bajando). Las predicciones estan en el README (preregistro).
import sys, csv, json, math, time, pathlib, numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
from paso5_gpt import GPT
from paso6_datos import tok, DATA
from paso7_entrenar import get_lr, CKPT
from paso8_generar import generate
import corpus

AQUI = pathlib.Path(__file__).parent
RES = AQUI / "resultados"                     # en git: la curva y las muestras son chicas

CONFIG = dict(vocab=8192, ctx=256, dim=256, layers=6, heads=4)
HP = dict(seed=0, B=8, T=256, pasadas=6, lr_max=1e-3, lr_min=1e-4, warmup=100, weight_decay=0.1,
          betas=(0.9, 0.95), clip=1.0, eval_every=250, eval_iters=50, eval_seed=1234,
          muestra=dict(inicio="def", n=200, temperature=0.8, top_k=50, semilla=0, filas=4))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def lote(data, gen=None):
    B, T = HP["B"], HP["T"]
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + T + 1].astype(np.int64)) for i in ix])
    return x.to(DEV), y.to(DEV)

@torch.no_grad()
def medir(model, data):
    """Promedio sobre los MISMOS lotes en cada medicion (generador propio con semilla fija)."""
    model.eval()
    gen = torch.Generator().manual_seed(HP["eval_seed"])
    ls = [model(*lote(data, gen))[1].item() for _ in range(HP["eval_iters"])]
    model.train()
    return sum(ls) / len(ls)

def lineas_largas(texto):
    return [l.strip() for l in texto.split("\n") if len(l.strip()) >= 25]

def muestras(model, lineas_train):
    """4 muestras con la misma semilla; sin tocar el azar del entrenamiento. Devuelve (la primera, % de copia)."""
    m = HP["muestra"]
    with torch.random.fork_rng(devices=[0] if DEV == "cuda" else []):
        torch.manual_seed(m["semilla"])
        ids = torch.tensor([tok.encode(m["inicio"]).ids] * m["filas"], device=DEV)
        out = generate(model, ids, m["n"], temperature=m["temperature"], top_k=m["top_k"])
    model.train()                              # generate() deja el modelo en eval
    textos = [tok.decode(fila.tolist()) for fila in out]
    largas = [l for t in textos for l in lineas_largas(t)]
    copia = 100 * sum(l in lineas_train for l in largas) / max(1, len(largas))
    return textos[0], copia, len(largas)

def guardar(model, ruta, paso, tr, va):
    torch.save({"model": model.state_dict(), "config": CONFIG, "hp": HP, "paso": paso,
                "train": tr, "val": va, "torch": str(torch.__version__)}, ruta)   # str: torch.load seguro no acepta TorchVersion

if __name__ == "__main__":
    torch.manual_seed(HP["seed"])
    train_data = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    B, T = HP["B"], HP["T"]
    por_pasada = len(train_data) / (B * T)
    pasos = round(HP["pasadas"] * por_pasada)

    # lineas largas de los datos de entrenamiento (la copia limpia), para medir cuanto copia tal cual
    lib, entreno, _ = corpus.particion()
    lineas_train = set()
    for p in entreno:
        lineas_train.update(lineas_largas((corpus.CORPUS / p.relative_to(lib)).read_text(encoding="utf-8")))

    model = GPT(**CONFIG).to(DEV)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": HP["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=HP["lr_max"], betas=HP["betas"])
    print(f"dispositivo: {DEV} | {pasos} pasos ({por_pasada:.0f} por pasada) | "
          f"con decay: {sum(p.numel() for p in decay):,} parametros, sin decay: {sum(p.numel() for p in no_decay):,}")
    print(f"lineas largas distintas en entrenamiento: {len(lineas_train):,}")

    RES.mkdir(exist_ok=True); CKPT.mkdir(exist_ok=True)
    f_csv = open(RES / "paso9_curva.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(f_csv); w.writerow(["paso", "pasada", "lr", "train", "val", "copia_pct", "lineas", "segundos"])
    f_txt = open(RES / "paso9_muestras.txt", "w", encoding="utf-8", newline="\n")
    best, t0 = float("inf"), time.time()
    for step in range(pasos + 1):
        if step % HP["eval_every"] == 0 or step == pasos:
            tr, va = medir(model, train_data), medir(model, val_data)
            texto, copia, n = muestras(model, lineas_train)
            lr = opt.param_groups[0]["lr"]
            w.writerow([step, f"{step / por_pasada:.3f}", f"{lr:.3e}", f"{tr:.4f}", f"{va:.4f}", f"{copia:.1f}", n,
                        f"{time.time() - t0:.0f}"]); f_csv.flush()
            f_txt.write(f"===== paso {step} (pasada {step / por_pasada:.2f}) train {tr:.3f} val {va:.3f} "
                        f"copia {copia:.0f}% =====\n{texto}\n\n"); f_txt.flush()
            marca = ""
            if va < best:
                best = va; guardar(model, CKPT / "paso9_best.pt", step, tr, va); marca = " *mejor"
            print(f"{step:5d} pasada {step / por_pasada:4.2f}  train {tr:.3f}  val {va:.3f}  "
                  f"brecha {va - tr:+.3f}  copia {copia:4.0f}% ({n:2d})  {time.time() - t0:5.0f}s{marca}", flush=True)
        if step == pasos:
            break
        for g in opt.param_groups:
            g["lr"] = get_lr(step, pasos, HP["lr_max"], HP["warmup"], HP["lr_min"])
        x, y = lote(train_data)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), HP["clip"])
        opt.step()
    guardar(model, CKPT / "paso9_final.pt", pasos, tr, va)
    f_csv.close(); f_txt.close()
    print(f"listo en {time.time() - t0:.0f}s; mejor val {best:.3f}")

    # grafico
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    filas = list(csv.DictReader(open(RES / "paso9_curva.csv", encoding="utf-8")))
    px = [float(r["pasada"]) for r in filas]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(px, [float(r["train"]) for r in filas], label="entrenamiento")
    ax.plot(px, [float(r["val"]) for r in filas], label="validación")
    ax.set_xlabel("pasadas por los datos"); ax.set_ylabel("pérdida"); ax.set_title("Paso 9: modelo de referencia")
    ax.grid(alpha=.3); ax.legend()
    ax2 = ax.twinx(); ax2.plot(px, [float(r["copia_pct"]) for r in filas], "k:", alpha=.5, label="copia %")
    ax2.set_ylabel("% de líneas copiadas tal cual", alpha=.6)
    fig.tight_layout(); fig.savefig(RES / "paso9_curva.png", dpi=110)
