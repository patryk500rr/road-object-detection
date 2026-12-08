"""API do wykrywania obiektów: wgrywasz obraz w przeglądarce, wybierasz parametry
i dostajesz obraz z naniesionymi predykcjami.

Uruchom z katalogu głównego projektu:
    uvicorn src.api.app:app --reload
i otwórz http://127.0.0.1:8000

Endpointy:
    GET  /            strona z formularzem
    GET  /models      lista dostępnych modeli i ich klasy
    POST /predict     obraz + parametry -> JSON z obrazem (base64) i listą detekcji
    GET  /datasets    zbiory dostępne do walidacji
    POST /validate    model.val() na wybranym zbiorze -> JSON ze wszystkimi metrykami
    GET  /runs/{name}/archive   plik zip z wykresami i plikami zapisanymi przez val()
    GET  /docs        automatyczna dokumentacja (Swagger)
"""
import asyncio
import base64
import io
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import cv2
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).parent / "static"

def run_weights(name):
    """Wagi biegu treningowego: kopia na Macu (runs/pc) lub oryginał na PC (runs/detect)."""
    for base in ("runs/pc", "runs/detect"):
        path = ROOT / base / name / "weights/best.pt"
        if path.exists():
            return path
    return ROOT / "runs/pc" / name / "weights/best.pt"


# Dostępne modele: id -> (opis, ścieżka do wag, domyślny imgsz). Pierwszy jest domyślny.
# Brakujące pliki są pomijane. mAP50-95 z walidacji (10 klas, 2 001 obrazów).
MODEL_FILES = {
    "s_960_30k_e30": ("yolo26s, 960, 30k obrazów (mAP 0,318, najlepszy)",
                      run_weights("s_960_30k_e30"), 960),
    "s_960_e30": ("yolo26s, 960 (mAP 0,305)", run_weights("s_960_e30"), 960),
    "m_e30": ("yolo26m, 640 (mAP 0,291)", run_weights("m_e30"), 640),
    "s_merge_e30": ("yolo26s, 640, 8 klas scalonych: rider→person, motor+bike (mAP 0,287)",
                    run_weights("s_merge_e30"), 640),
    "s_30k_e30": ("yolo26s, 640, 30k obrazów (mAP 0,279)", run_weights("s_30k_e30"), 640),
    "s_e45": ("yolo26s, 640, 45 epok (mAP 0,264)", run_weights("s_e45"), 640),
    "s_e30": ("yolo26s, 640 (mAP 0,260)", run_weights("s_e30"), 640),
    # zachowane dawne id (baseline fine-tuningu)
    "bdd_baseline_n_e30": ("yolo26n, 640, baseline fine-tuningu (mAP 0,207)",
                           run_weights("baseline_n_e30"), 640),
    "coco_yolo26n": ("Pretrenowany COCO (yolo26n), bez treningu na BDD",
                     ROOT / "weights/yolo26n.pt", 640),
}

ALLOWED_IMGSZ = (320, 480, 640, 960, 1280)
MAX_UPLOAD_MB = 20
MAX_VIDEO_MB = 1000

DEVICE = "mps" if torch.backends.mps.is_available() else (
    0 if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Road object detection")

_models = {}                    # cache: model_id -> YOLO
_load_lock = threading.Lock()   # ładowanie modelu tylko raz
_infer_lock = threading.Lock()  # jeden predict naraz (model nie jest thread-safe)


def available_models():
    return {mid: (label, path, imgsz)
            for mid, (label, path, imgsz) in MODEL_FILES.items() if path.exists()}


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
    for mid, (label, _, imgsz) in available_models().items():
        names = get_model(mid).names
        out.append({"id": mid, "label": label, "imgsz": imgsz,
                    "classes": [{"id": int(i), "name": n} for i, n in names.items()]})
    return {"models": out, "imgsz": list(ALLOWED_IMGSZ), "device": str(DEVICE)}


@app.post("/predict")
def predict(
    file: UploadFile = File(..., description="Obraz (JPG/PNG)"),
    model: str = Form("", description="Id modelu z /models; puste = pierwszy (najlepszy)"),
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

    model = model or next(iter(available_models()), "")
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


# ---------------------------------------------------------------- walidacja (model.val)

# Zbiory dozwolone do walidacji: id -> plik data.yaml względem katalogu głównego.
DATASETS = {
    "val500_bdd8": ("500 obrazów, 8 klas wspólnych z COCO, etykiety BDD",
                    "data/val500_bdd8/data.yaml"),
    "val500_coco8": ("te same 500 obrazów, 8 klas, etykiety COCO (dla modelu COCO)",
                     "data/val500_coco8/data.yaml"),
    "val_full": ("cały zbiór walidacyjny BDD (2 001 obrazów, 10 klas)", "data/yolo/data.yaml"),
}
VAL_PROJECT = ROOT / "runs/api_val"   # tu val() zapisuje wykresy: runs/api_val/<name>/


def _arr(x):
    """tablica numpy / lista -> zwykła lista Pythona (do JSON)."""
    return None if x is None else [float(v) for v in x]


def _metrics_to_dict(m, names):
    """Wszystko, co zwraca model.val() (DetMetrics), w postaci słownika dla JSON."""
    box = m.box
    cls_idx = [int(i) for i in box.ap_class_index]
    per_class = {}
    for k, ci in enumerate(cls_idx):
        per_class[names[ci]] = {
            "class_id": ci,
            "precision": float(box.p[k]), "recall": float(box.r[k]), "f1": float(box.f1[k]),
            "ap50": float(box.ap50[k]), "ap50_95": float(box.ap[k]),
        }
    return {
        "map50_95": float(box.map), "map50": float(box.map50), "map75": float(box.map75),
        "mean_precision": float(box.mp), "mean_recall": float(box.mr),
        "maps_by_class_id": _arr(box.maps),      # mAP50-95 dla każdego id klasy (zera dla klas bez etykiet)
        "per_class": per_class,                   # tylko klasy, które mają etykiety w zbiorze
        "fitness": float(m.fitness),
        "results_dict": {k: float(v) for k, v in m.results_dict.items()},
        "speed_ms_per_image": {k: float(v) for k, v in m.speed.items()},
        "confusion_matrix": {
            "classes": list(names.values()) + ["background"],
            "matrix": m.confusion_matrix.matrix.tolist(),   # kolumny = prawda, wiersze = predykcja
        },
        "class_names": {int(k): v for k, v in names.items()},
    }


@app.get("/datasets")
def list_datasets():
    return {did: {"description": d, "available": (ROOT / y).exists()}
            for did, (d, y) in DATASETS.items()}


@app.post("/validate")
def validate(
    model: str = Form(..., description="Id modelu z /models"),
    dataset: str = Form("val500_bdd8", description="Id zbioru z /datasets"),
    imgsz: int = Form(640, description="Rozdzielczość"),
    conf: float = Form(0.001, ge=0.0, le=1.0, description="Próg pewności (domyślnie jak val)"),
    iou: float = Form(0.7, ge=0.0, le=1.0, description="Próg IoU dla NMS"),
    batch: int = Form(16, ge=1, le=64),
    name: str = Form("", description="Nazwa katalogu wyników; puste = val_<model>_<dataset>_<imgsz>"),
):
    if imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(422, f"imgsz musi być jednym z {ALLOWED_IMGSZ}")
    if dataset not in DATASETS or not (ROOT / DATASETS[dataset][1]).exists():
        raise HTTPException(404, f"Nieznany lub brakujący zbiór: {dataset!r}. Dostępne: "
                                 f"{[d for d, (_, y) in DATASETS.items() if (ROOT / y).exists()]}")
    name = name or f"val_{model}_{dataset}_{imgsz}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name):
        raise HTTPException(422, "name: dozwolone tylko litery, cyfry, _ . -")

    yolo = get_model(model)
    t0 = time.perf_counter()
    with _infer_lock:
        m = yolo.val(data=str(ROOT / DATASETS[dataset][1]), imgsz=imgsz, conf=conf, iou=iou,
                     batch=batch, device=DEVICE, project=str(VAL_PROJECT), name=name,
                     exist_ok=True, plots=True, verbose=False)
    out = _metrics_to_dict(m, yolo.names)
    out.update({"model": model, "dataset": dataset, "imgsz": imgsz, "conf": conf, "iou": iou,
                "name": name, "save_dir": str(m.save_dir), "device": str(DEVICE),
                "elapsed_s": round(time.perf_counter() - t0, 2)})
    return out


@app.get("/runs/{name}/archive")
def run_archive(name: str):
    """Plik zip z wykresami i innymi plikami zapisanymi przez val() (macierze pomyłek, krzywe PR)."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name) or not (VAL_PROJECT / name).is_dir():
        raise HTTPException(404, f"Brak wyników {name!r}")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = shutil.make_archive(str(Path(tmp) / name), "zip", VAL_PROJECT / name)
        data = Path(zpath).read_bytes()
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})


@app.post("/predict_video")
def predict_video(
    file: UploadFile = File(..., description="Wideo (mp4/mkv/webm...)"),
    model: str = Form("", description="Id modelu z /models; puste = pierwszy (najlepszy)"),
    conf: float = Form(0.25, ge=0.0, le=1.0),
    iou: float = Form(0.7, ge=0.0, le=1.0),
    imgsz: int = Form(960),
    classes: str = Form("", description="Id klas po przecinku; puste = wszystkie"),
    vid_stride: int = Form(1, ge=1, le=30, description="Co którą klatkę liczyć"),
    width: int = Form(960, ge=160, le=3840, description="Szerokość zwracanych klatek"),
    quality: int = Form(80, ge=10, le=100, description="Jakość JPEG"),
):
    """Strumień multipart/x-mixed-replace: kolejne klatki JPEG z narysowanymi detekcjami.

    Każda część ma nagłówki Content-Type i Content-Length oraz X-Objects (liczba obiektów).
    """
    if imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(422, f"imgsz musi być jednym z {ALLOWED_IMGSZ}")
    model = model or next(iter(available_models()), "")
    yolo = get_model(model)
    try:
        class_ids = [int(c) for c in classes.split(",") if c.strip() != ""] or None
    except ValueError:
        raise HTTPException(422, "classes: oczekiwane liczby oddzielone przecinkami")
    if class_ids is not None and not set(class_ids) <= set(yolo.names):
        raise HTTPException(422, f"classes: nieznane id; model ma {sorted(yolo.names)}")

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        copied = 0
        while chunk := file.file.read(1024 * 1024):
            copied += len(chunk)
            if copied > MAX_VIDEO_MB * 1024 * 1024:
                raise HTTPException(413, f"Plik większy niż {MAX_VIDEO_MB} MB")
            tmp.write(chunk)
        tmp.close()
    except BaseException:
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)
        raise

    boundary = "frame"
    sentinel = object()

    def encode(r):
        img = r.plot()
        h, w = img.shape[:2]
        if w != width:
            img = cv2.resize(img, (width, int(h * width / w)))
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        data = jpg.tobytes()
        return (f"--{boundary}\r\nContent-Type: image/jpeg\r\n"
                f"Content-Length: {len(data)}\r\n"
                f"X-Objects: {len(r.boxes)}\r\n\r\n").encode() + data + b"\r\n"

    async def frames():
        # async generator: gdy klient się rozłączy, Starlette anuluje go i blok finally
        # zwalnia lock oraz plik (zwykły generator sync zostawał zawieszony z lockiem).
        step_lock = threading.Lock()  # next() i close() nie mogą iść równocześnie
        await run_in_threadpool(_infer_lock.acquire)
        it = None
        try:
            it = iter(yolo.predict(source=tmp.name, stream=True, conf=conf, iou=iou,
                                   imgsz=imgsz, classes=class_ids, device=DEVICE,
                                   vid_stride=vid_stride, verbose=False))

            def step():
                with step_lock:
                    r = next(it, sentinel)
                    return sentinel if r is sentinel else encode(r)

            while (chunk := await run_in_threadpool(step)) is not sentinel:
                yield chunk
        finally:
            def cleanup():
                with step_lock:
                    if it is not None:
                        it.close()
                _infer_lock.release()
                Path(tmp.name).unlink(missing_ok=True)
            await asyncio.shield(run_in_threadpool(cleanup))

    return StreamingResponse(frames(),
                             media_type=f"multipart/x-mixed-replace; boundary={boundary}")
