"""Metryki mini-YOLO: mAP i mAR liczone przez torchmetrics.

Boxy z modelu i etykiety GT są w pikselach obrazu `imgsz x imgsz`, więc wynik
dotyczy przeskalowanych obrazów i nie jest wprost porównywalny z mAP liczonym
na oryginalnych obrazach (np. przez `eval_utils`).
"""
import torch
from torchmetrics.detection import MeanAveragePrecision

from src.mini_yolo.boxes import xywhn_to_xyxy
from src.mini_yolo.predict import grid_to_detections


def new_map_metric():
    """Tworzy pustą metrykę mAP/mAR (progi IoU 0.50:0.95 jak w COCO)."""
    return MeanAveragePrecision(box_format="xyxy")


def update_map(metric, pred, labels, S, imgsz, conf=0.01):
    """Dodaje jeden batch do metryki.

    Do mAP nie stosujemy NMS i dajemy niski `conf`, żeby krzywa precision-recall
    nie była ucięta.

    Args:
        metric: obiekt z `new_map_metric`.
        pred: tensor `(B, S, S, 6)` z modelu.
        labels: lista `B` tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn).
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        conf: próg objectness dla detekcji.
    """
    preds = [grid_to_detections(p, S, imgsz, conf) for p in pred.detach().cpu()]
    targets = [
        {
            "boxes": xywhn_to_xyxy(y[:, 1:5]) * imgsz,
            "labels": torch.zeros(len(y), dtype=torch.long),
        }
        for y in labels
    ]
    metric.update(preds, targets)


def map_scores(metric):
    """Wyniki z metryki jako zwykłe liczby: `map50`, `map` (0.50:0.95) i `mar100`."""
    res = metric.compute()
    return {
        "map50": res["map_50"].item(),
        "map": res["map"].item(),
        "mar100": res["mar_100"].item(),
    }


@torch.no_grad()
def evaluate_map(model, dataloader, S, imgsz, device, conf=0.01):
    """Liczy mAP i mAR modelu na zbiorze z `dataloader`.

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        dataloader: DataLoader z `collate_fn`, zwraca `(images, lista labels (N, 5))`.
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        device: urządzenie modelu.
        conf: próg objectness dla detekcji (niski, żeby nie ucinać krzywej PR).

    Returns:
        Słownik `{"map50", "map", "mar100"}` ze zwykłymi liczbami.
    """
    model.eval()
    metric = new_map_metric()
    for X, Y in dataloader:
        update_map(metric, model(X.to(device)), Y, S, imgsz, conf)
    return map_scores(metric)
