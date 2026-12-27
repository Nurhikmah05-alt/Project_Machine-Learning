import os
import json
import numpy as np
import gradio as gr
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

model = tf.keras.models.load_model("onion_resnet50.keras")
with open("class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)

IMG_SIZE = (224, 224)

def predict_pil(model, pil_img: Image.Image, img_size=(224, 224)) -> np.ndarray:
    arr = np.asarray(pil_img.convert("RGB").resize(img_size), dtype=np.float32)
    return model.predict(preprocess_input(arr[None].copy()), verbose=0)[0]

def _predict(img):
    if img is None:
        return {}
    probs = predict_pil(model, img, IMG_SIZE)
    return {c: float(p) for c, p in zip(class_names, probs)}

demo = gr.Interface(
    fn=_predict,
    inputs=gr.Image(type="pil", label="Unggah foto tanaman bawang"),
    outputs=gr.Label(num_top_classes=3, label="Hasil diagnosis"),
    title="🧅 Deteksi Penyakit Bawang — ResNet50",
    description="Model CNN ResNet50 (transfer learning) untuk mengklasifikasikan penyakit tanaman bawang.",
    flagging_mode="never" if hasattr(gr.Interface, "flagging_mode") else None,
)

port = int(os.environ.get("PORT", 7860))
demo.launch(server_name="0.0.0.0", server_port=port)
