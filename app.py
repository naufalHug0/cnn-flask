import os
import io
import json
import base64
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, jsonify
from tensorflow import keras

import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2, efficientnet

DEFAULT_MODEL_PATH = "models/effnetb0_tuned.best.keras"
DEFAULT_CLASS_PATH = "models/class_names.json"

MODEL_PATH = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
print(MODEL_PATH.resolve())
CLASS_PATH = Path(os.getenv("CLASS_PATH", DEFAULT_CLASS_PATH))

APP = Flask(__name__)

def _load_classes(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"class_names.json tidak ditemukan: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return [data[str(i)] for i in sorted(map(int, data.keys()))]
    return list(data)

def _detect_effnet(model_obj) -> bool:
    nm = "efficientnet" # (getattr(model_obj, "name", "") or "").lower()
    if "efficientnet" in nm or "effnet" in nm:
        return True
    for lyr in getattr(model_obj, "layers", []):
        # if "efficientnet" in lyr.name.lower():
        return True
    return False

classes = _load_classes(CLASS_PATH)
NUM_CLASSES = len(classes)

model = None
USE_EFFNET_PREP = False
input_h = input_w = None

primary_error_msg = ""
fallback_error_msg = ""

def load_savedmodel_as_keras(export_dir: str):
    """
    Muat TensorFlow SavedModel (folder) sebagai model inference-only Keras 3.
    - Coba endpoint 'serve' lalu 'serving_default'
    - Panggil TFSMLayer dengan LIST input jika signature mengharuskan List[Tensor]
    - Normalisasi output ke single Tensor (ambil elemen pertama bila list/tuple, atau value pertama bila dict)
    Return:
      model: keras.Model
      input_size: (W, H)
    """
    # 1) Coba endpoint yang umum
    tfsml = None
    last_exc = None
    for endpoint in ("serve", "serving_default"):
        try:
            tfsml = TFSMLayer(export_dir, call_endpoint=endpoint)
            break
        except Exception as e:
            last_exc = e
            tfsml = None
    if tfsml is None:
        raise RuntimeError(
            f"Gagal memuat SavedModel dari: {export_dir}\n"
            f"Mencoba endpoint 'serve' & 'serving_default' namun gagal.\n"
            f"Detail: {type(last_exc).__name__}: {last_exc}"
        )

    try:
        spec = tfsml._func.input_signature[0]   
        try:
            spec0 = spec[0]                      
        except Exception:
            spec0 = spec
        ishape = tuple(spec0.shape.as_list())    
        H = ishape[1] or 224
        W = ishape[2] or 224
        C = ishape[3] or 3
    except Exception:
        H, W, C = 224, 224, 3

    inp = Input(shape=(H, W, C))

    out_raw = None
    try:
        out_raw = tfsml([inp])   
    except TypeError:
        out_raw = tfsml(inp)

    if isinstance(out_raw, (list, tuple)):
        out = out_raw[0]
    elif isinstance(out_raw, dict):
        first_key = sorted(out_raw.keys())[0]
        out = out_raw[first_key]
    else:
        out = out_raw

    model = keras.Model(inp, out, name="inference_savedmodel")
    return model, (W, H) 

from tensorflow.keras.layers import TFSMLayer, Input
export_dir = str(MODEL_PATH.parent / "export_savedmodel") 
model, INPUT_SIZE = load_savedmodel_as_keras(export_dir)

USE_EFFNET_PREP = True
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

INPUT_SIZE = (input_w or 224, input_h or 224)

def prepare_image(file_storage):
    """
    Returns:
      x_infer: (1, H, W, 3)
      image_b64: base64 PNG for preview
    """
    img = Image.open(file_storage.stream).convert("RGB").resize(INPUT_SIZE, Image.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    x = keras.utils.img_to_array(img)          
    x = np.expand_dims(x, 0)                   

    if USE_EFFNET_PREP:
        x_infer = effnet_preprocess(x.copy())
    else:
        x_infer = x / 255.0
    return x_infer, image_b64

def topk_predictions(probs: np.ndarray, k: int = 3):
    idxs = np.argsort(-probs)[:k]
    return [{"label": classes[int(i)], "prob": float(probs[int(i)])} for i in idxs]

@APP.route("/", methods=["GET", "POST"])
def index():
    ctx = {
        "predictions": None,
        "image_data": None,
        "error": None,
        "model_info": {
            "name": model.name,
            "input_w": INPUT_SIZE[0],
            "input_h": INPUT_SIZE[1],
        }
    }
        
    if request.method == "POST":
        files = request.files.getlist("image")  
        file = next((f for f in files if f and f.filename), None)
        if not file:
            ctx["error"] = "Tidak ada file yang diunggah."
            return render_template("index.html", **ctx)

        try:
            x_infer, image_b64 = prepare_image(file)
            probs = model.predict(x_infer, verbose=0)[0]  
            ctx["predictions"] = topk_predictions(probs, k=min(3, NUM_CLASSES))
            ctx["image_data"] = image_b64
            print("[POST] prediction ok:", ctx["predictions"])
        except Exception as e:
            ctx["error"] = f"Gagal memproses gambar: {e}"
            print("[POST] ERROR:", ctx["error"])

        return render_template("index.html", **ctx)

    return render_template("index.html", predictions=None, image_data=None)

if __name__ == "__main__":
    APP.run(host="0.0.0.0", port=5500, debug=True)