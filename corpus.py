# El corpus: que archivos se usan, como se parten y como se limpian.
# Los archivos originales NO se tocan: limpiar() devuelve una copia procesada que va a data/corpus/.
#
# Decision del proyecto (21/12/2026): el modelo aprende que el codigo tiene autor, pero no nombres ni mails
# de personas reales. Los nombres de las firmas pasan a <AUTOR> y los mails, en todo el texto, a <MAIL>.
# La autoria real se lleva en CREDITOS.md (que se arma desde los originales).
# Limite: atrapa los patrones comunes; un nombre suelto en un comentario ("gracias a Fulano") se puede escapar.
import re, sysconfig, pathlib

AQUI = pathlib.Path(__file__).parent
CORPUS = AQUI / "data" / "corpus"
AUTOR, MAIL = "<AUTOR>", "<MAIL>"

def particion():
    """Mismos archivos, mismo orden, uno de cada 20 para prueba (la particion de siempre)."""
    lib = pathlib.Path(sysconfig.get_paths()["stdlib"])
    skip = {"site-packages", "test", "tests", "idle_test"}
    files = sorted(p for p in lib.rglob("*.py") if not skip & set(p.parts))
    prueba = files[::20]
    entreno = [p for p in files if p not in set(prueba)]
    return lib, entreno, prueba

# --- mails: en todo el texto ---
RE_MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_MAIL_AT = re.compile(r"<[\w.+-]+ at [\w-]+(?:\.[\w-]+)+>")      # "<nick at gmail.com>" (mail disfrazado)

# --- firmas ---
# __author__ = "..."  (puede seguir en varias lineas si abre un parentesis)
RE_AUTHOR_VAR = re.compile(r"^(\s*__author__\s*=\s*)(.*)$")
RE_TEXTO = re.compile(r"""(['"])(?:(?!\1).)+\1""")                 # un texto entre comillas simples o dobles
# lineas que empiezan con "Author:", "Authors:", "Written by", "Contributed by"... (con o sin #)
RE_FIRMA = re.compile(r"^(\s*#*\s*(?:Authors?\s*:|[Ww]ritten by|(?:Originally )?[Cc]ontributed by)\s*)(\S.*)$")
# "... written by Nombre Apellido" o "... contributed by Nombre" en medio de una linea (nombre con mayuscula)
RE_POR = re.compile(r"(\b(?:[Ww]ritten|[Cc]ontributed) by )"
                    r"((?:[A-Z][\w'\u00C0-\u017F-]*\.?|v\.|van|von|de)(?:[ ](?:[A-Z][\w'\u00C0-\u017F-]*\.?|v\.|van|von|de))*)"
                    r"(\s*[<(]" + re.escape(MAIL) + r"[>)])?")
# copyright con anio: se conservan los anios y "All rights reserved", el titular pasa a <AUTOR>
RE_COPY = re.compile(r"(copyright(?:text)?:?\s*(?:\(c\)|©)?\s*(?:copyright\s*(?:\(c\)|©)?\s*)?(?:by\s+)?"
                     r"(?:\d{4}(?:\s*[-–,]\s*\d{4})*,?\s*)+(?:by\s+)?)"
                     r"(.+?)"
                     r"(\.?\s*(?:all rights reserved\.?)?\s*)$", re.I)

# copyright sin anio pero con "All Rights Reserved": "(c) Copyright CNRI, All Rights Reserved."
RE_COPY_SIN_ANIO = re.compile(r"((?i:copyright)\s*(?:\(c\)|©)?\s*)([A-Z][^;]*?)(\s*[,.]?\s*(?i:all rights reserved))")

def limpiar(texto):
    """Devuelve (texto_limpio, cuantos reemplazos de cada tipo)."""
    n = {"mail": 0, "autor": 0}
    def sub(rx, rep, s, clave):
        s2, k = rx.subn(rep, s)
        n[clave] += k
        return s2
    texto = sub(RE_MAIL, MAIL, texto, "mail")
    texto = sub(RE_MAIL_AT, f"<{MAIL}>", texto, "mail")

    salida, lineas, i = [], texto.split("\n"), 0
    while i < len(lineas):
        l = lineas[i]
        m = RE_AUTHOR_VAR.match(l)
        if m:
            # solo cambia lo que esta ENTRE comillas (respeta comillas, parentesis y lineas). Si abre un parentesis
            # que no cierra en esta linea, la asignacion sigue en las lineas siguientes y se procesan igual.
            prof = m.group(2).count("(") - m.group(2).count(")")
            while True:
                l, k = RE_TEXTO.subn(lambda mm: mm.group(1) + AUTOR + mm.group(1), l)
                n["autor"] += k
                salida.append(l); i += 1
                if prof <= 0 or i >= len(lineas):
                    break
                l = lineas[i]
                prof += l.count("(") - l.count(")")
            continue
        m = RE_FIRMA.match(l)
        if m and AUTOR not in m.group(2):
            l = m.group(1) + AUTOR; n["autor"] += 1
        else:
            l2, k = RE_POR.subn(lambda mm: mm.group(1) + AUTOR, l); n["autor"] += k; l = l2
            if re.search(r"copyright", l, re.I) and re.search(r"\d{4}", l):
                l2, k = RE_COPY.subn(lambda mm: mm.group(1) + AUTOR + mm.group(3), l); n["autor"] += k; l = l2
            elif re.search(r"copyright", l, re.I) and AUTOR not in l:
                l2, k = RE_COPY_SIN_ANIO.subn(lambda mm: mm.group(1) + AUTOR + mm.group(3), l); n["autor"] += k; l = l2
        salida.append(l); i += 1
    return "\n".join(salida), n

def armar_corpus():
    """Escribe la copia limpia en data/corpus/ y devuelve (lib, entreno, prueba, totales) con las rutas limpias."""
    lib, entreno, prueba = particion()
    tot = {"mail": 0, "autor": 0}
    def copia(p):
        original = p.read_text(encoding="utf-8")
        limpio, n = limpiar(original)
        # control: la limpieza cambia texto DENTRO de las lineas, nunca agrega ni saca lineas
        assert original.count("\n") == limpio.count("\n"), f"la limpieza cambio el largo de {p}"
        for k in tot: tot[k] += n[k]
        dst = CORPUS / p.relative_to(lib)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(limpio, encoding="utf-8", newline="")
        return dst
    return lib, [copia(p) for p in entreno], [copia(p) for p in prueba], tot
