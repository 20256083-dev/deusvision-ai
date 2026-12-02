# ============================================================
# PASO 1 (se ejecuta UNA sola vez, en Google Colab)
# Extrae las 2048 características de Inception v3 de las 99 imágenes
# del estudio y las guarda en datos_deusvision.npz
#
# Ese archivo (solo números, sin imágenes) es lo que usa la app web.
#
# USO EN COLAB: pegar en una celda, ejecutar, subir el ZIP de imágenes
# y descargar el archivo datos_deusvision.npz al terminar.
# ============================================================

import zipfile, hashlib, warnings
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

warnings.filterwarnings("ignore")

FAKE, REAL = 1, 0
EXTENSIONES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

from google.colab import files
CARPETA = Path("/content/medicamentos")
CARPETA.mkdir(exist_ok=True)
if not any(CARPETA.rglob("*.*")):
    print("SUBE EL ZIP CON LAS IMÁGENES DEL ESTUDIO")
    for nombre, contenido in files.upload().items():
        if nombre.lower().endswith(".zip"):
            with zipfile.ZipFile(BytesIO(contenido)) as z:
                z.extractall(CARPETA)

archivos = sorted(
    p for p in CARPETA.rglob("*")
    if p.is_file() and p.name.lower().endswith(EXTENSIONES)
    and "__MACOSX" not in p.parts and not p.name.startswith("._")
    and "_convertida" not in p.name.lower()
)

grupos = {"Ibuprofeno": {"y": [], "rutas": []}, "Paracetamol": {"y": [], "rutas": []}}
huellas, duplicadas = set(), 0

for p in archivos:
    ruta = str(p.relative_to(CARPETA)).lower()
    if "ibuprofeno" in ruta:
        med = "Ibuprofeno"
    elif "paracetamol" in ruta:
        med = "Paracetamol"
    else:
        continue
    etiqueta = FAKE if "fals" in ruta else REAL
    with Image.open(p) as im:
        huella = hashlib.md5(im.convert("RGB").resize((32, 32)).tobytes()).hexdigest()
    if huella in huellas:
        duplicadas += 1
        continue
    huellas.add(huella)
    grupos[med]["rutas"].append(p)
    grupos[med]["y"].append(etiqueta)

for med, g in grupos.items():
    y = np.array(g["y"])
    print(f"{med}: {len(y)} (reales {np.sum(y == REAL)}, falsas {np.sum(y == FAKE)})")
print("Duplicadas descartadas:", duplicadas)

from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
extractor = InceptionV3(weights="imagenet", include_top=False, pooling="avg")

def vector_inception(imagen):
    x = np.array(imagen.convert("RGB").resize((299, 299)), dtype="float32")
    x = preprocess_input(np.expand_dims(x, axis=0))
    return extractor.predict(x, verbose=0)[0]

salida = {}
for med, g in grupos.items():
    X = np.array([vector_inception(Image.open(p)) for p in g["rutas"]])
    salida[f"X_{med.lower()}"] = X
    salida[f"y_{med.lower()}"] = np.array(g["y"])
    print(f"{med}: {X.shape}")

np.savez("datos_deusvision.npz", **salida)
files.download("datos_deusvision.npz")
print("Listo: datos_deusvision.npz descargado.")
