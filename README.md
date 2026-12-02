# DeusVision AI

Prototipo funcional para la detección de **posibles alteraciones visuales** en empaques de Ibuprofeno y Paracetamol.
**ODS 3: Salud y Bienestar (Meta 3.8).**

## Cómo funciona

foto → RGB 299×299 → Inception v3 (ImageNet, sin capa final) → 2048 características → Random Forest del medicamento elegido → P(FAKE) con umbral 0.50

- Un modelo por medicamento, entrenado con las imágenes únicas del estudio (reales y alteradas con IA).
- También se comparan Logistic Regression, Neural Network (MLP) y SVM.
- Las métricas del panel son las del estudio (validación cruzada StratifiedGroupKFold, k = 5).

## Aplicación en funcionamiento

Enlace de la app (Hugging Face): **https://huggingface.co/spaces/Proxy097/DeusVision-AI**

> La app corre los modelos directamente en el navegador (ONNX), sin servidor. Como respaldo, el prototipo original en Google Colab está en `deusvision_colab.py`

## Archivos

| Archivo | Descripción |
|---|---|
| `deusvision_colab.py` | Prototipo original completo (Google Colab + Gradio). Sirve como versión de respaldo. |
| `extraer_caracteristicas.py` | Extrae las características de Inception v3 de las imágenes del estudio. |
| `datos_deusvision.npz` | Características y etiquetas ya extraídas (sin imágenes). |
| `app.py`, `requirements.txt` | Versión alternativa para publicar la app en un servidor (no usada en la entrega). |

## Cómo ejecutarlo en Google Colab

1. Abrir un cuaderno nuevo en Google Colab.
2. Pegar el contenido de `deusvision_colab.py` en una celda y ejecutar.
3. Subir el ZIP con las imágenes del estudio (carpetas Ibuprofeno/Paracetamol, con subcarpetas de reales y falsas).
4. Abrir el enlace público `*.gradio.live` que aparece al final.

## Aviso importante

DeusVision AI es una herramienta de alerta temprana basada únicamente en inspección visual externa. No certifica la autenticidad del medicamento ni sustituye un análisis fisicoquímico de laboratorio ni el criterio de un profesional farmacéutico. Las imágenes alteradas con IA no son falsificaciones reales del mercado.

## Créditos

Código desarrollado con asistencia de IA (Claude, Anthropic).
