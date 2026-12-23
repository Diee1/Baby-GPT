# Paso 6: los datos. Convierte los archivos a tokens una sola vez (data/train.bin, data/val.bin)
# y saca lotes al azar. Tambien arma la lista de creditos (decision del usuario: el modelo aprende
# que hay autores, sin nombres ni mails, y la cuenta de autoria se lleva aparte, sin direcciones de mail).
import sys, re, sysconfig, pathlib, collections, numpy as np, torch
from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")
AQUI = pathlib.Path(__file__).parent
DATA = AQUI / "data"                         # en .gitignore: se regenera con este script

tok = Tokenizer.from_file(str(AQUI / "tok_py_8k.json"))
EOT = tok.token_to_id("<|endoftext|>")

from corpus import particion, armar_corpus   # la particion y la limpieza viven en corpus.py

def build_bin(files, out_path):
    assert tok.get_vocab_size() <= 65536     # uint16 alcanza
    chunks = []
    for p in files:
        text = p.read_text(encoding="utf-8")  # estricto: todos son UTF-8 (paso 1); p es la copia LIMPIA
        chunks.append(np.array(tok.encode(text).ids + [EOT], dtype=np.uint16))
    np.concatenate(chunks).tofile(out_path)

def get_batch(data, B, T):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([torch.from_numpy(data[i:i+T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1:i+T+1].astype(np.int64)) for i in ix])
    return x, y

# "Copyright (C) 2001 X", "Copyright 2001 X" y el formato SPDX "SPDX-FileCopyrightText: Copyright (c) 2001 X"
COPY = re.compile(r"copyright(?:text)?:?\s*(\(c\)|©)?\s*(?:copyright\s*(?:\(c\)|©)?\s*)?(.+)", re.I)

def sin_mail(aviso):
    """Saca las direcciones de mail (con sus <> o () ) y deja el nombre."""
    return re.sub(r"\s*[<(]?[\w.+-]+@[\w-]+(?:\.[\w-]+)+[>)]?", "", aviso)

def creditos(lib, files, out_path):
    """Lista de creditos: la fuente con su licencia y cada aviso de copyright que aparece en los archivos."""
    avisos = collections.defaultdict(list)
    for p in files:
        for linea in p.read_text(encoding="utf-8").splitlines()[:60]:   # los encabezados estan arriba
            m = COPY.search(linea)
            if m and re.search(r"\d{4}", linea):                        # con anio: es un aviso, no codigo
                avisos[sin_mail(m.group(2)).strip(" .#*\"'")].append(p.relative_to(lib).as_posix())
    v = sys.version.split()[0]
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Créditos de los datos de entrenamiento\n\n")
        f.write("Generado por `paso6_datos.py`. El modelo se entrena con una copia en la que las firmas pasan a\n")
        f.write("`<AUTOR>` y los mails a `<MAIL>`; la autoría se lleva acá, con los nombres tal como figuran en los\n")
        f.write("originales y sin las direcciones de mail.\n\n")
        f.write(f"## Biblioteca estándar de Python {v}\n\n")
        f.write("- Licencia: PSF License Agreement (Python Software Foundation). Texto completo en el `LICENSE.txt`\n")
        f.write("  de la instalación de Python y en https://docs.python.org/3/license.html\n")
        f.write(f"- Archivos usados: {len(files)} (sin `site-packages`, carpetas de pruebas ni archivos autogenerados).\n\n")
        f.write("### Avisos de copyright que aparecen en los encabezados\n\n")
        f.write("| Aviso | Archivos |\n|---|---|\n")
        for aviso, ps in sorted(avisos.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())):
            lista = ", ".join(f"`{x}`" for x in ps[:4]) + (f" y {len(ps) - 4} más" if len(ps) > 4 else "")
            f.write(f"| {aviso.replace('|', '/')} | {lista} |\n")
    return avisos

if __name__ == "__main__":
    # orden: limpiar -> tokenizador (entrenar_tok.py) -> .bin. Los creditos salen de los ORIGINALES.
    lib, orig_e, orig_p = particion()
    _, entreno, prueba, tot = armar_corpus()
    print(f"particion: {len(entreno)} para entrenar, {len(prueba)} de prueba; "
          f"limpieza: {tot['autor']} firmas -> <AUTOR>, {tot['mail']} mails -> <MAIL>")
    DATA.mkdir(exist_ok=True)
    build_bin(entreno, DATA / "train.bin")
    build_bin(prueba, DATA / "val.bin")
    avisos = creditos(lib, orig_e + orig_p, AQUI / "CREDITOS.md")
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

    # chequeos de la limpieza sobre lo que de verdad ve el modelo (los .bin decodificados)
    from corpus import RE_MAIL, AUTOR, MAIL
    todo = tok.decode(data.tolist()) + tok.decode(val.tolist())
    print(f"4) mails en los .bin: {len(RE_MAIL.findall(todo))} | "
          f"tokens <AUTOR>: {int((data == tok.token_to_id(AUTOR)).sum()) + int((val == tok.token_to_id(AUTOR)).sum())} | "
          f"tokens <MAIL>: {int((data == tok.token_to_id(MAIL)).sum()) + int((val == tok.token_to_id(MAIL)).sum())}")
