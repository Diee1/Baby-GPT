# Revisa la licencia de cada paquete de site-packages y cuanto codigo .py aporta.
# Lee lo que el paquete DECLARA (License-Expression, License, clasificadores) y si trae
# el archivo de licencia. Lo declarado no reemplaza leer el archivo: es una primera pasada.
import sys, re, pathlib, collections, importlib.metadata as md

sys.stdout.reconfigure(encoding="utf-8")

def licencia(d):
    m = d.metadata
    expr = (m.get("License-Expression") or "").strip()
    if expr:
        return expr, "License-Expression"
    cls = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
    cls = [c for c in cls if c not in ("OSI Approved",)]
    if cls:
        return " / ".join(cls), "clasificador"
    lic = (m.get("License") or "").strip()
    if lic and len(lic) < 80 and "\n" not in lic:
        return lic, "campo License"
    if lic:
        return lic.splitlines()[0][:60] + "...", "campo License (texto largo)"
    return "?", "nada declarado"

def familia(texto):
    t = texto.lower()
    if t == "?": return "SIN DECLARAR"
    if re.search(r"\bl?gpl|affero|copyleft", t) and "lgpl" in t: return "LGPL (copyleft débil)"
    if re.search(r"\bagpl|affero", t): return "AGPL (copyleft fuerte)"
    if re.search(r"\bgpl", t): return "GPL (copyleft)"
    if re.search(r"\bmpl|mozilla", t): return "MPL (copyleft por archivo)"
    if "apache" in t: return "Apache"
    if "bsd" in t: return "BSD"
    if "mit" in t: return "MIT"
    if "psf" in t or "python software" in t: return "PSF"
    if "isc" in t: return "ISC"
    if "hpnd" in t or "historical" in t: return "HPND"
    if "unlicense" in t or "public domain" in t or "cc0" in t: return "Dominio público"
    return "OTRA (leer)"

# codigo de terceros metido dentro de un paquete (puede tener otra licencia) y pruebas
VENDOR = {"_vendor", "vendor", "vendored", "_vendored", "externals", "_lib", "third_party", "_thirdparty"}
PRUEBAS = {"tests", "test", "testing"}
# licencias permisivas (piden conservar el aviso de autoria, pero no contagian)
PERMISIVAS = {"BSD", "Apache", "MIT", "PSF", "ISC"}

filas = []
for d in md.distributions():
    nombre = d.metadata["Name"]
    lic, fuente = licencia(d)
    archivos = d.files or []
    py = [f for f in archivos if str(f).endswith(".py")]
    tam = limpio = 0
    for f in py:
        try: s = pathlib.Path(d.locate_file(f)).stat().st_size
        except OSError: continue
        tam += s
        partes = {x.lower() for x in pathlib.PurePath(str(f)).parts}
        if not partes & (VENDOR | PRUEBAS):
            limpio += s
    tiene_archivo = any(re.search(r"(licen[cs]e|copying|notice)", str(f), re.I) for f in archivos)
    filas.append((nombre, d.version, lic, fuente, familia(lic), tam, tiene_archivo, limpio))

filas.sort(key=lambda r: -r[5])
print(f"{'paquete':28} {'versión':14} {'.py MB':>7}  {'archivo':7}  licencia declarada")
for n, v, lic, fu, fam, tam, arch, _ in filas:
    print(f"{n[:28]:28} {v[:14]:14} {tam/1e6:7.2f}  {'sí' if arch else 'NO':7}  [{fam}] {lic}  ({fu})")

print("\nResumen por familia (MB de .py):")
tot = collections.Counter(); cnt = collections.Counter()
for r in filas:
    tot[r[4]] += r[5]; cnt[r[4]] += 1
for fam, b in tot.most_common():
    print(f"  {fam:28} {cnt[fam]:3} paquetes  {b/1e6:7.1f} MB")
print(f"  {'TOTAL':28} {len(filas):3} paquetes  {sum(tot.values())/1e6:7.1f} MB")

cand = [r for r in filas if r[4] in PERMISIVAS and r[6]]
afuera = [r for r in filas if not (r[4] in PERMISIVAS and r[6])]
print(f"\nCandidatos (licencia permisiva declarada y archivo de licencia incluido): {len(cand)} paquetes")
print(f"  .py sin pruebas ni código de terceros metido adentro: {sum(r[7] for r in cand)/1e6:.1f} MB")
print("Quedan afuera:")
for r in afuera:
    motivo = "sin archivo de licencia" if r[4] in PERMISIVAS else r[4]
    print(f"  {r[0]:20} {motivo}  ({r[2]})")
