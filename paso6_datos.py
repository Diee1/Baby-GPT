# Paso 6: los datos. Convierte los archivos a tokens una sola vez (data/train.bin, data/val.bin)
# y saca lotes al azar. Tambien arma la lista de creditos (decision del usuario: el modelo aprende
# autoria y nosotros llevamos la cuenta aparte).
import sys, re, sysconfig, pathlib, collections, numpy as np, torch
from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")
AQUI = pathlib.Path(__file__).parent
DATA = AQUI / "data"                         # en .gitignore: se regenera con este script

tok = Tokenizer.from_file(str(AQUI / "tok_py_8k.json"))
EOT = tok.token_to_id("<|endoftext|>")

def particion():
    """La misma particion que entrenar_tok.py: mismos archivos, mismo orden, uno de cada 20 para prueba."""
    lib = pathlib.Path(sysconfig.get_paths()["stdlib"])
    skip = {"site-packages", "test", "tests", "idle_test"}
    files = sorted(p for p in lib.rglob("*.py") if not skip & set(p.parts))
    prueba = files[::20]
    entreno = [p for p in files if p not in set(prueba)]
    return lib, entreno, prueba

def build_bin(files, out_path):
    assert tok.get_vocab_size() <= 65536     # uint16 alcanza
    chunks = []
    for p in files:
        text = p.read_text(encoding="utf-8")  # estricto: los 690 son UTF-8 (paso 1)
        chunks.append(np.array(tok.encode(text).ids + [EOT], dtype=np.uint16))
    np.concatenate(chunks).tofile(out_path)

def get_batch(data, B, T):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([torch.from_numpy(data[i:i+T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+T+1].astype(np.int64)) for i in ix])
    return x, y

# "Copyright (C) 2001 X", "Copyright 2001 X" y el formato SPDX "SPDX-FileCopyrightText: Copyright (c) 2001 X"
COPY = re.compile(r"copyright(?:text)?:?\s*(\(c\)|©)?\s*(?:copyright\s*(?:\(c\)|©)?\s*)?(.+)", re.I)

def creditos(lib, files, out_path):
    """Lista de creditos: la fuente con su licencia y cada aviso de copyright que aparece en los archivos."""
    avisos = collections.defaultdict(list)
    for p in files:
        for linea in p.read_text(encoding="utf-8").splitlines()[:60]:   # los encabezados estan arriba
            m = COPY.search(linea)
            if m and re.search(r"\d{4}", linea):                        # con anio: es un aviso, no codigo
                avisos[m.group(2).strip(" .#*\"'")].append(p.relative_to(lib).as_posix())
    v = sys.version.split()[0]
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Créditos de los datos de entrenamiento\n\n")
        f.write("Generado por `paso6_datos.py`. El modelo se entrena con los avisos de autoría tal cual están\n")
        f.write("en el código (decisión del proyecto); esta lista lleva la cuenta aparte.\n\n")
        f.write(f"## Biblioteca estándar de Python {v}\n\n")
        f.write("- Licencia: PSF License Agreement (Python Software Foundation). Texto completo en el `LICENSE.txt`\n")
        f.write("  de la instalación de Python y en https://docs.python.org/3/license.html\n")
        f.write(f"- Archivos usados: {len(files)} (sin `site-packages` ni carpetas de pruebas).\n\n")
        f.write("### Avisos de copyright que aparecen en los encabezados\n\n")
        f.write("| Aviso | Archivos |\n|---|---|\n")
        for aviso, ps in sorted(avisos.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())):
            lista = ", ".join(f"`{x}`" for x in ps[:4]) + (f" y {len(ps) - 4} más" if len(ps) > 4 else "")
            f.write(f"| {aviso.replace('|', '/')} | {lista} |\n")
    return avisos

if __name__ == "__main__":
    lib, entreno, prueba = particion()
    print(f"particion: {len(entreno)} para entrenar, {len(prueba)} de prueba")
    DATA.mkdir(exist_ok=True)
    build_bin(entreno, DATA / "train.bin")
    build_bin(prueba, DATA / "val.bin")
    avisos = creditos(lib, entreno + prueba, AQUI / "CREDITOS.md")
    print(f"CREDITOS.md: {len(avisos)} avisos de copyright distintos")

    data = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    print(f"1) tokens de entrenamiento: {len(data):,}  (prueba: {len(val):,})")
    print(f"   <|endoftext|> en entrenamiento: {int((data == EOT).sum())} (uno por archivo)")

    torch.manual_seed(0)
    x, y = get_batch(data, 8, 256)
    print("2) forma:", tuple(x.shape), tuple(y.shape), "| y es x corrido un lugar:", torch.equal(x[:, 1:], y[:, :-1]))

    print("3) una fila de x decodificada:\n" + "-" * 60)
    print(tok.decode(x[0].tolist()))
    print("-" * 60)
