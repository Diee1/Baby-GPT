# Arma baby_gpt_colab.zip, lo que se sube a Google Drive para entrenar en Colab (colab.ipynb).
import pathlib, zipfile

AQUI = pathlib.Path(__file__).parent
ARCHIVOS = ["baby_gpt.py", "tok_py_8k.json", "CREDITOS.md", "data/train.bin", "data/val.bin"]

with zipfile.ZipFile(AQUI / "baby_gpt_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for a in ARCHIVOS:
        z.write(AQUI / a, a)
print("listo:", AQUI / "baby_gpt_colab.zip")
