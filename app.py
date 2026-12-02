# ============================================================
# DeusVision AI - APP WEB (Gradio) para Hugging Face Spaces
#
# Detección de POSIBLES ALTERACIONES VISUALES en empaques de
# Ibuprofeno y Paracetamol. ODS 3: Salud y Bienestar (Meta 3.8)
#
#   foto -> RGB 299x299 -> Inception v3 (ImageNet, sin capa final)
#        -> 2048 características -> Random Forest -> P(FAKE), umbral 0.50
#
# Lee datos_deusvision.npz (características de las 99 imágenes del
# estudio, generado con extraer_caracteristicas.py) y entrena los
# modelos al iniciar (tarda pocos segundos).
#
# Código desarrollado con asistencia de IA (Claude, Anthropic).
# ============================================================

import warnings
from pathlib import Path
from datetime import datetime
import inspect

import numpy as np
import pandas as pd
import gradio as gr
from PIL import Image
from scipy import ndimage

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

SEMILLA = 42
UMBRAL = 0.50
FAKE, REAL = 1, 0
EXTENSIONES = (".jpg", ".jpeg", ".png", ".webp")


# ============================================================
# 1. DATOS Y MODELOS
# ============================================================

datos = np.load(Path(__file__).parent / "datos_deusvision.npz")
grupos = {}
for med in ("Ibuprofeno", "Paracetamol"):
    X = datos[f"X_{med.lower()}"]
    y = datos[f"y_{med.lower()}"]
    grupos[med] = {"X": X, "y": list(y),
                   "Xn": X / np.linalg.norm(X, axis=1, keepdims=True)}

from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
print("Cargando Inception v3 (pesos ImageNet)...")
extractor = InceptionV3(weights="imagenet", include_top=False, pooling="avg")

def a_299_rgb(imagen):
    return imagen.convert("RGB").resize((299, 299))

def vector_inception(imagen):
    x = np.array(a_299_rgb(imagen), dtype="float32")
    x = preprocess_input(np.expand_dims(x, axis=0))
    return extractor.predict(x, verbose=0)[0]

def crear_modelos():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_split=5,
                                                class_weight="balanced", random_state=SEMILLA),
        "Logistic Regression": Pipeline([("escalador", StandardScaler()),
                                         ("modelo", LogisticRegression(C=1.0, max_iter=3000,
                                                                       class_weight="balanced"))]),
        "Neural Network (MLP)": Pipeline([("escalador", StandardScaler()),
                                          ("modelo", MLPClassifier(hidden_layer_sizes=(100,), alpha=0.01,
                                                                   max_iter=2000, random_state=SEMILLA))]),
        "SVM": Pipeline([("escalador", StandardScaler()),
                         ("modelo", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                                        class_weight="balanced", random_state=SEMILLA))]),
    }

MODELOS = {}
for med, g in grupos.items():
    MODELOS[med] = {}
    for nombre, modelo in crear_modelos().items():
        modelo.fit(g["X"], np.array(g["y"]))
        MODELOS[med][nombre] = modelo
    print(f"{med}: 4 modelos entrenados")


# ============================================================
# 2. FUNCIONES DE ANÁLISIS
# ============================================================

def control_calidad(imagen):
    gris = np.array(imagen.convert("L").resize((299, 299)), dtype="float32")
    nitidez = float(ndimage.laplace(gris).var())
    brillo = float(gris.mean())
    avisos = []
    if nitidez < 100:
        avisos.append(f"Imagen poco nítida (nitidez {nitidez:.0f}; se recomienda > 100). Tome la foto de nuevo, enfocando el empaque.")
    if brillo < 60:
        avisos.append(f"Imagen oscura (brillo {brillo:.0f}/255). Mejore la iluminación.")
    elif brillo > 210:
        avisos.append(f"Imagen sobreexpuesta (brillo {brillo:.0f}/255). Evite reflejos o luz directa.")
    return nitidez, brillo, avisos

def probabilidad_fake(modelo, x):
    clases = list(modelo.classes_)
    return float(modelo.predict_proba(x.reshape(1, -1))[0][clases.index(FAKE)])

AVISO_ETICO = ("<b>Aviso importante:</b> DeusVision AI es una herramienta de alerta temprana basada únicamente "
               "en inspección visual externa (válida bajo las condiciones del dataset evaluado). No certifica la "
               "autenticidad del medicamento ni sustituye un análisis fisicoquímico de laboratorio ni el criterio "
               "de un profesional farmacéutico.")

RECORDATORIO = ("<b>Verificación complementaria (siempre):</b> revise manualmente la ortografía del nombre del "
                "medicamento (por ejemplo, \"Paracetomol\" en lugar de \"Paracetamol\"; el modelo no lee texto porque "
                "no usa OCR), el número de lote, la fecha de vencimiento y el código QR o registro sanitario.")

def tabla_historial(historial, filtro):
    columnas = ["Fecha", "Medicamento", "Archivo", "P(FAKE)", "Resultado", "Calidad"]
    df = pd.DataFrame(historial, columns=columnas)
    if filtro in ("REAL", "FAKE"):
        df = df[df["Resultado"] == filtro]
    return df.iloc[::-1].reset_index(drop=True)

def analizar(ruta_imagen, medicamento, historial):
    if ruta_imagen is None:
        return (None, "<div class='msg'>Suba o capture una foto del empaque.</div>", "", historial,
                tabla_historial(historial, "Todos"))
    if not str(ruta_imagen).lower().endswith(EXTENSIONES):
        return (None, "<div class='msg alerta'>Formato no permitido. Use JPG, PNG o WEBP.</div>", "",
                historial, tabla_historial(historial, "Todos"))

    imagen = Image.open(ruta_imagen)
    vista = a_299_rgb(imagen)
    nitidez, brillo, avisos = control_calidad(imagen)

    x = vector_inception(imagen)
    modelos = MODELOS[medicamento]
    p_rf = probabilidad_fake(modelos["Random Forest"], x)
    es_fake = p_rf >= UMBRAL

    g = grupos[medicamento]
    sim = g["Xn"] @ (x / np.linalg.norm(x))
    i = int(np.argmax(sim))
    clase_vecina = "FAKE (alterada con IA)" if g["y"][i] == FAKE else "REAL"

    if es_fake:
        cab = (f"<div class='res fake'><div class='etq'>ALERTA DE POSIBLE ALTERACIÓN VISUAL (FAKE)</div>"
               f"<div class='p'>P(FAKE) = {p_rf:.2f}</div><div class='sub'>Mayor o igual al umbral de 0.50 · "
               f"Random Forest ({medicamento})</div></div>")
    else:
        cab = (f"<div class='res real'><div class='etq'>EMPAQUE SIN ANOMALÍAS VISUALES (REAL)</div>"
               f"<div class='p'>P(FAKE) = {p_rf:.2f}</div><div class='sub'>Menor al umbral de 0.50 · "
               f"Random Forest ({medicamento})</div></div>")

    filas = ""
    recall_estudio = {"Random Forest": "88.2 %", "Logistic Regression": "74.5 %",
                      "Neural Network (MLP)": "70.6 %", "SVM": "56.9 %"}
    for nombre, modelo in modelos.items():
        p = probabilidad_fake(modelo, x)
        r = "FAKE" if p >= UMBRAL else "REAL"
        filas += (f"<tr><td>{nombre}</td><td>{p:.2f}</td><td class='{r.lower()}t'>{r}</td>"
                  f"<td>{recall_estudio[nombre]}</td></tr>")

    detalle = (
        f"{cab}"
        f"<div class='card'><b>Similitud visual con el dataset:</b> {sim[i]:.3f} "
        f"(imagen más parecida: {clase_vecina}). Valores cercanos a 1 indican una imagen casi idéntica a una ya vista.</div>"
        f"<div class='card'><b>Comparativa de modelos</b> (P(FAKE) de esta foto y recall FAKE del estudio, n = 99)"
        f"<table class='tb'><tr><th>Modelo</th><th>P(FAKE)</th><th>Resultado</th><th>Recall estudio</th></tr>{filas}</table>"
        f"<div class='nota'>El resultado oficial es el de Random Forest, modelo seleccionado en el estudio.</div></div>"
        f"<div class='card'><b>Calidad de la imagen:</b> nitidez {nitidez:.0f} · brillo {brillo:.0f}/255"
        + "".join(f"<div class='aviso'>⚠ {a}</div>" for a in avisos) + "</div>"
        f"<div class='card recordatorio'>{RECORDATORIO}</div>"
    )

    historial = historial + [{
        "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Medicamento": medicamento,
        "Archivo": Path(ruta_imagen).name,
        "P(FAKE)": round(p_rf, 3),
        "Resultado": "FAKE" if es_fake else "REAL",
        "Calidad": "Revisar" if avisos else "OK",
    }]
    return vista, detalle, "", historial, tabla_historial(historial, "Todos")


# ============================================================
# 3. PANEL DE RESULTADOS DEL ESTUDIO
# ============================================================

def tarjeta(valor, titulo, detalle=""):
    return (f"<div class='kpi'><div class='v'>{valor}</div><div class='t'>{titulo}</div>"
            f"<div class='d'>{detalle}</div></div>")

PANEL = (
    "<div class='grid'>"
    + tarjeta("88.2 %", "Recall FAKE global", "45 de 51 alteradas detectadas")
    + tarjeta("96.0 %", "Recall FAKE Ibuprofeno", "AUC 0.79 · n = 50")
    + tarjeta("80.8 %", "Recall FAKE Paracetamol", "AUC 0.60 · n = 49")
    + tarjeta("68.7 %", "Accuracy global", "Random Forest")
    + "</div>"
    "<div class='card'><b>Matriz de confusión · Random Forest (n = 99)</b>"
    "<table class='mc'><tr><th></th><th>Predicción FAKE</th><th>Predicción REAL</th></tr>"
    "<tr><th>Real FAKE</th><td class='ok'>45 VP</td><td class='bad'>6 FN</td></tr>"
    "<tr><th>Real REAL</th><td class='bad'>25 FP</td><td class='ok'>23 VN</td></tr></table></div>"
    "<div class='card'><b>Comparativa de modelos (resultados generales)</b>"
    "<table class='tb'><tr><th>Modelo</th><th>Accuracy</th><th>Recall FAKE</th><th>Recall REAL</th></tr>"
    "<tr><td><b>Random Forest</b></td><td>68.7 %</td><td><b>88.2 %</b></td><td>47.9 %</td></tr>"
    "<tr><td>Logistic Regression</td><td>68.7 %</td><td>74.5 %</td><td>62.5 %</td></tr>"
    "<tr><td>Neural Network (MLP)</td><td>67.7 %</td><td>70.6 %</td><td>64.6 %</td></tr>"
    "<tr><td>SVM</td><td>42.4 %</td><td>56.9 %</td><td>27.1 %</td></tr></table></div>"
    "<div class='card'><b>Metodología:</b> 99 imágenes únicas (48 reales y 51 alteradas con IA) · RGB 299 × 299 · "
    "Inception v3 (2048 características) · un modelo por medicamento · validación cruzada StratifiedGroupKFold "
    "(k = 5) con cada imagen alterada agrupada junto a su imagen real de origen. Las imágenes alteradas con IA no "
    "son falsificaciones reales del mercado.</div>"
)


# ============================================================
# 4. INTERFAZ (Gradio)
# ============================================================

CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
#cabecera {background: #1E40AF; color: #FFFFFF; padding: 18px 22px; border-radius: 12px;}
#cabecera h1 {color: #FFFFFF; margin: 0; font-size: 1.8em;}
#cabecera p {color: #DBEAFE; margin: 4px 0 0 0;}
.aviso-etico {background: #FEF3C7; border: 2px solid #F59E0B; color: #78350F; padding: 12px 14px;
              border-radius: 10px; font-size: 0.92em;}
.res {border-radius: 12px; padding: 16px; color: #FFFFFF; margin-bottom: 10px;}
.res.real {background: #059669;} .res.fake {background: #DC2626;}
.res .etq {font-weight: 700; font-size: 1.1em;} .res .p {font-size: 2em; font-weight: 800;}
.res .sub {opacity: .9; font-size: .9em;}
.card {background: #FFFFFF; border: 1px solid #DBEAFE; border-radius: 10px; padding: 12px 14px;
       margin-bottom: 10px; color: #1F2937;}
.recordatorio {border-left: none; background: #EFF6FF;}
.aviso {color: #B45309; margin-top: 4px;}
.nota {font-size: .85em; color: #6B7280; margin-top: 6px;}
.tb, .mc {width: 100%; border-collapse: collapse; margin-top: 8px; font-size: .92em;}
.tb th, .mc th {background: #1E40AF; color: #FFFFFF; padding: 6px;}
.tb td, .mc td {border-bottom: 1px solid #E5E7EB; padding: 6px; text-align: center;}
.realt {color: #059669; font-weight: 700;} .faket {color: #DC2626; font-weight: 700;}
.mc td.ok {background: #D1FAE5; font-weight: 700;} .mc td.bad {background: #FEE2E2; font-weight: 700;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin-bottom: 10px;}
.kpi {background: #FFFFFF; border: 1px solid #DBEAFE; border-radius: 10px; padding: 14px;}
.kpi .v {color: #1E40AF; font-size: 2em; font-weight: 800;} .kpi .t {font-weight: 700; color: #1F2937;}
.kpi .d {color: #6B7280; font-size: .85em;}
.msg {padding: 10px;} .msg.alerta {color: #DC2626; font-weight: 700;}
"""

tema = gr.themes.Soft(primary_hue="blue")
_estilo = dict(css=CSS, theme=tema)
_en_blocks = "css" in inspect.signature(gr.Blocks.__init__).parameters   # Gradio 4-5

with gr.Blocks(title="DeusVision AI", **(_estilo if _en_blocks else {})) as app:
    gr.HTML("<div id='cabecera'><h1>DeusVision AI</h1>"
            "<p>Detección de posibles alteraciones visuales en empaques de Ibuprofeno y Paracetamol · "
            "Inception v3 + Random Forest · ODS 3, Meta 3.8</p></div>")
    historial = gr.State([])

    with gr.Tabs():
        with gr.Tab("1 · Escáner"):
            gr.HTML(f"<div class='aviso-etico'>{AVISO_ETICO}</div>")
            with gr.Row():
                with gr.Column(scale=1):
                    medicamento = gr.Radio(["Ibuprofeno", "Paracetamol"], value="Paracetamol",
                                           label="Medicamento")
                    entrada = gr.Image(type="filepath", sources=["upload", "webcam"],
                                       label="Foto de la caja o blíster (JPG, PNG o WEBP)")
                    boton = gr.Button("Analizar empaque", variant="primary")
                    vista = gr.Image(label="Imagen procesada (RGB 299 × 299)", interactive=False, height=299)
                with gr.Column(scale=1):
                    resultado = gr.HTML("<div class='card'>El resultado aparecerá aquí.</div>")
                    oculto = gr.Textbox(visible=False)

        with gr.Tab("2 · Historial"):
            filtro = gr.Dropdown(["Todos", "REAL", "FAKE"], value="Todos", label="Filtrar por resultado")
            tabla = gr.Dataframe(value=tabla_historial([], "Todos"), interactive=False, wrap=True)
            gr.HTML("<div class='nota'>El historial se guarda solo durante la sesión actual.</div>")

        with gr.Tab("3 · Resultados del estudio"):
            gr.HTML(PANEL)

    gr.HTML(f"<div class='aviso-etico' style='margin-top:12px'>{AVISO_ETICO}</div>")

    boton.click(analizar, inputs=[entrada, medicamento, historial],
                outputs=[vista, resultado, oculto, historial, tabla])
    filtro.change(tabla_historial, inputs=[historial, filtro], outputs=tabla)

if __name__ == "__main__":
    app.launch(**({} if _en_blocks else _estilo))   # Gradio 6: estilo en launch
