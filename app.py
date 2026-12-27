import os
import json
import gdown
import numpy as np
import gradio as gr
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# 1. Unduh model otomatis dari Google Drive jika belum ada di server
MODEL_PATH = "onion_resnet50.keras"
GDRIVE_FILE_ID = "https://drive.google.com/file/d/1_BYn-7o9FpsrkB4IziymL4IRNjDNsDBm/view?usp=sharing"  # <-- Masukkan File ID Google Drive Anda di sini

if not os.path.exists(MODEL_PATH):
    print("Mengunduh model dari Google Drive...")
    gdown.download(id=GDRIVE_FILE_ID, output=MODEL_PATH, quiet=False)

# 2. Muat model dan daftar nama kelas
model = tf.keras.models.load_model(MODEL_PATH)
with open("class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)

IMG_SIZE = (224, 224)

# 3. Fungsi prediksi
def predict_pil(model, pil_img: Image.Image, img_size=(224, 224)) -> np.ndarray:
    arr = np.asarray(pil_img.convert("RGB").resize(img_size), dtype=np.float32)
    return model.predict(preprocess_input(arr[None].copy()), verbose=0)[0]

def _predict(img):
    if img is None:
        return {}
    probs = predict_pil(model, img, IMG_SIZE)
    return {c: float(p) for c, p in zip(class_names, probs)}

# 4. Antarmuka Web Gradio
demo = gr.Interface(
    fn=_predict,
    inputs=gr.Image(type="pil", label="Unggah foto tanaman bawang"),
    outputs=gr.Label(num_top_classes=3, label="Hasil diagnosis"),
    title="🧅 Deteksi Penyakit Bawang — ResNet50",
    description="Model CNN ResNet50 (transfer learning) untuk mengklasifikasikan penyakit tanaman bawang.",
    flagging_mode="never" if hasattr(gr.Interface, "flagging_mode") else None,
)

# 5. Konfigurasi server untuk Render
port = int(os.environ.get("PORT", 7860))
demo.launch(server_name="0.0.0.0", server_port=port)
