"""Narzędzia do ewaluacji detekcji: baseline COCO -> BDD100K.

Układ klas BDD100K (id YOLO): 0 person, 1 rider, 2 car, 3 truck, 4 bus,
5 train, 6 motor, 7 bike, 8 traffic light, 9 traffic sign.

Wszystkie boxy są w formacie xyxy, znormalizowane do 0-1.
"""
from pathlib import Path

import torch
from torchmetrics.detection import MeanAveragePrecision

# Indeks klasy COCO -> indeks klasy BDD100K.
# COCO nie ma odpowiedników dla `rider` (1) i `traffic sign` (9).
COCO_TO_BDD = {
    0: 0,  # person -> person
    1: 7,  # bicycle -> bike
    2: 2,  # car -> car
    3: 6,  # motorcycle -> motor
    5: 4,  # bus -> bus
    6: 5,  # train -> train
    7: 3,  # truck -> truck
    9: 8,  # traffic light -> traffic light
}

# Klasy BDD, które model COCO w ogóle może przewidzieć.
COMMON_CLASSES = {0, 2, 3, 4, 5, 6, 7, 8}

RIDER_ID, PERSON_ID = 1, 0


def convert_predictions(result):
    """Wynik `model.predict` dla jednego obrazu -> słownik dla torchmetrics.

    Zostawia tylko klasy z COCO_TO_BDD i zamienia ich numery na numery BDD.
    """
    b = result.boxes
    keep = [i for i, c in enumerate(b.cls) if int(c) in COCO_TO_BDD]
    return {
        "boxes": b.xyxyn[keep],
        "scores": b.conf[keep],
        "labels": torch.tensor(
            [COCO_TO_BDD[int(c)] for c in b.cls[keep]], dtype=torch.int64
        ),
    }


def load_gt(label_path, rider_as_person=False):
    """Wczytuje etykiety YOLO (`class cx cy w h`) jednego obrazu.

    Zwraca {"boxes": (N, 4) float32 xyxy, "labels": (N,) int64}.
    Zostają tylko klasy z COMMON_CLASSES. Gdy `rider_as_person=True`,
    klasa `rider` jest przed filtrowaniem zamieniana na `person`;
    w przeciwnym razie `rider` jest odrzucany.
    """
    boxes, labels = [], []
    for line in Path(label_path).read_text().strip().splitlines():
        cls, cx, cy, w, h = line.split()
        cls, cx, cy, w, h = int(cls), float(cx), float(cy), float(w), float(h)

        if rider_as_person and cls == RIDER_ID:
            cls = PERSON_ID
        if cls not in COMMON_CLASSES:
            continue

        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        labels.append(cls)

    if not boxes:  # pusty plik albo wszystkie klasy odfiltrowane
        return {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


def compute_map(preds, targets):
    """mAP z torchmetrics; `preds` i `targets` to słowniki {nazwa_obrazu: dict}.

    Obrazy są dopasowywane po nazwie, więc kolejność w słownikach nie ma znaczenia.
    Za każdym razem tworzona jest nowa metryka (brak kumulacji między wywołaniami).
    """
    names = list(preds)
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    metric.update([preds[n] for n in names], [targets[n] for n in names])
    return metric.compute()
