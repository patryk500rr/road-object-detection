"""API do wykrywania obiektów: wgrywasz obraz w przeglądarce, wybierasz parametry
i dostajesz obraz z naniesionymi predykcjami.

Uruchom z katalogu głównego projektu:
    uvicorn src.api.app:app --reload
i otwórz http://127.0.0.1:8000

Endpointy:
    GET  /            strona z formularzem
    GET  /models      lista dostępnych modeli i ich klasy
    POST /predict     obraz + parametry -> JSON z obrazem (base64) i listą detekcji
    GET  /docs        automatyczna dokumentacja (Swagger)
"""
import base64
import io
import threading
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).parent / "static"

# Dostępne modele: id -> (opis, ścieżka do wag). Brakujące pliki są pomijane.
MODEL_FILES = {
    "bdd_baseline_n_e30": ("Nasz model (BDD100K, yolo26n, 30 epok)",
                           ROOT / "runs/pc/baseline_n_e30/weights/best.pt"),
    "coco_yolo26n": ("Pretrenowany COCO (yolo26n)", ROOT / "weights/yolo26n.pt"),
}

ALLOWED_IMGSZ = (320, 480, 640, 960, 1280)
MAX_UPLOAD_MB = 20

DEVICE = "mps" if torch.backends.mps.is_available() else (
    0 if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Road object detection")

_models = {}                    # cache: model_id -> YOLO
_load_lock = threading.Lock()   # ładowanie modelu tylko raz
_infer_lock = threading.Lock()  # jeden predict naraz (model nie jest thread-safe)


def available_models():
    return {mid: (label, path) for mid, (label, path) in MODEL_FILES.items() if path.exists()}


def get_model(model_id):
    models = available_models()
    if model_id not in models:
        raise HTTPException(404, f"Nieznany model: {model_id!r}. Dostępne: {list(models)}")
    with _load_lock:
        if model_id not in _models:
            _models[model_id] = YOLO(str(models[model_id][1]))
    return _models[model_id]


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/models")
def list_models():
    """Modele z klasami (potrzebne do checkboxów w przeglądarce)."""
    out = []
    for mid, (label, _) in available_models().items():
        names = get_model(mid).names
        out.append({"id": mid, "label": label,
                    "classes": [{"id": int(i), "name": n} for i, n in names.items()]})
    return {"models": out, "imgsz": list(ALLOWED_IMGSZ), "device": str(DEVICE)}


@app.post("/predict")
def predict(
    file: UploadFile = File(..., description="Obraz (JPG/PNG)"),
    model: str = Form("bdd_baseline_n_e30"),
    conf: float = Form(0.25, ge=0.0, le=1.0, description="Próg pewności"),
    iou: float = Form(0.7, ge=0.0, le=1.0, description="Próg IoU dla NMS"),
    imgsz: int = Form(640, description="Rozdzielczość wejściowa"),
    classes: str = Form("", description="Id klas po przecinku; puste = wszystkie"),
):
    if imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(422, f"imgsz musi być jednym z {ALLOWED_IMGSZ}")

    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Plik większy niż {MAX_UPLOAD_MB} MB")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "To nie jest poprawny obraz")

    yolo = get_model(model)
    try:
        class_ids = [int(c) for c in classes.split(",") if c.strip() != ""] or None
    except ValueError:
        raise HTTPException(422, "classes: oczekiwane liczby oddzielone przecinkami")
    if class_ids is not None and not set(class_ids) <= set(yolo.names):
        raise HTTPException(422, f"classes: nieznane id; model ma {sorted(yolo.names)}")

    t0 = time.perf_counter()
    with _infer_lock:
        result = yolo.predict(image, conf=conf, iou=iou, imgsz=imgsz,
                              classes=class_ids, device=DEVICE, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # result.plot() zwraca tablicę BGR (OpenCV); odwracamy kanały do RGB
    annotated = Image.fromarray(result.plot()[..., ::-1])
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=90)

    boxes = result.boxes
    detections = [
        {"class_id": int(c), "class_name": yolo.names[int(c)],
         "confidence": round(float(s), 4),
         "box_xyxy": [round(float(v), 1) for v in b]}
        for c, s, b in zip(boxes.cls, boxes.conf, boxes.xyxy)
    ]
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "detections": detections,
        "count": len(detections),
        "width": image.width,
        "height": image.height,
        "time_ms": round(elapsed_ms, 1),
        "device": str(DEVICE),
    }
