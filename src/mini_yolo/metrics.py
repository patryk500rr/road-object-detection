"""Metryki mini-YOLO: mAP i mAR (torchmetrics) oraz krzywe P/R/F1 i macierz pomyłek.

Boxy z modelu i etykiety GT są w pikselach obrazu `imgsz x imgsz`, więc wynik
dotyczy przeskalowanych obrazów i nie jest wprost porównywalny z mAP liczonym
na oryginalnych obrazach (np. przez `eval_utils`).
"""
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision

from src.mini_yolo.boxes import box_iou, xywhn_to_xyxy
from src.mini_yolo.predict import grid_to_detections, predict_batch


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


@torch.no_grad()
def match_detections(model, dataloader, S, imgsz, device, conf=0.001, nms_iou=0.5, match_iou=0.5):
    """Dopasowuje detekcje modelu do etykiet na całym zbiorze (jak w Ultralytics).

    Dla każdego obrazu detekcje (po progu `conf` i NMS) są przeglądane od
    najpewniejszej. Detekcja jest trafieniem (TP), gdy ma IoU >= `match_iou` z
    jeszcze niedopasowanym boxem GT; wtedy ten GT jest "zużyty". Pozostałe są
    fałszywymi alarmami (FP). Boxy GT bez dopasowania to przeoczenia (FN).

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        dataloader: DataLoader z `collate_fn`.
        S, imgsz, device: jak w `evaluate_map`.
        conf: najniższy score branych pod uwagę detekcji (niski, żeby krzywe
            obejmowały cały zakres pewności).
        nms_iou: próg IoU dla NMS.
        match_iou: próg IoU uznania detekcji za trafienie.

    Returns:
        Słownik `{"scores": (n,), "tp": (n,) bool, "n_gt": int}` dla wszystkich
        detekcji ze zbioru.
    """
    scores, tps, n_gt = [], [], 0
    for X, Y in dataloader:
        for det, y in zip(predict_batch(model, X, S, imgsz, device, conf, nms_iou), Y):
            gt = xywhn_to_xyxy(y[:, 1:5]) * imgsz
            n_gt += len(gt)
            order = det["scores"].argsort(descending=True)
            boxes, sc = det["boxes"][order], det["scores"][order]
            iou = box_iou(boxes, gt) if len(boxes) and len(gt) else torch.zeros(len(boxes), len(gt))
            used = torch.zeros(len(gt), dtype=torch.bool)
            tp = torch.zeros(len(boxes), dtype=torch.bool)
            for k in range(len(boxes)):
                if len(gt) == 0:
                    break
                cand = iou[k].masked_fill(used, -1)
                best = cand.argmax()
                if cand[best] >= match_iou:
                    tp[k] = True
                    used[best] = True
            scores.append(sc)
            tps.append(tp)

    return {
        "scores": torch.cat(scores).numpy() if scores else np.zeros(0),
        "tp": torch.cat(tps).numpy() if tps else np.zeros(0, dtype=bool),
        "n_gt": n_gt,
    }


def pr_curves(matches, n_points=1001):
    """Krzywe precision/recall/F1 w funkcji progu pewności oraz krzywa PR i AP@0.5.

    Args:
        matches: wynik `match_detections`.
        n_points: liczba progów pewności od 0 do 1.

    Returns:
        Słownik: `conf` (progi), `precision`, `recall`, `f1` (po `n_points` wartości,
        dla detekcji z `score >= conf`), `pr_recall`, `pr_precision` (krzywa PR
        z obwiednią), `ap50` (dokładne pole pod nią), `best_conf`
        (próg z najwyższym F1) i `best_f1`.
    """
    scores, tp, n_gt = matches["scores"], matches["tp"], max(matches["n_gt"], 1)
    conf = np.linspace(0, 1, n_points)

    precision, recall = np.zeros(n_points), np.zeros(n_points)
    for k, c in enumerate(conf):
        keep = scores >= c
        n_det, n_tp = keep.sum(), tp[keep].sum()
        precision[k] = n_tp / n_det if n_det else 1.0   # brak detekcji: nie ma fałszywych alarmów
        recall[k] = n_tp / n_gt
    f1 = 2 * precision * recall / (precision + recall + 1e-16)

    order = np.argsort(-scores)
    tpc = np.cumsum(tp[order])
    fpc = np.cumsum(~tp[order])
    rec = tpc / n_gt
    prec = tpc / np.maximum(tpc + fpc, 1)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]       # obwiednia: precision nie rośnie z recall
    ap50 = float(np.sum(np.diff(mrec) * mpre[1:]))       # dokładne pole pod krzywą PR (all-points)

    best = int(f1.argmax())
    return {"conf": conf, "precision": precision, "recall": recall, "f1": f1,
            "pr_recall": mrec, "pr_precision": mpre, "ap50": ap50,
            "best_conf": float(conf[best]), "best_f1": float(f1[best])}


def confusion_counts(matches, conf=0.25):
    """Liczy TP, FP i FN dla detekcji z `score >= conf`.

    Returns:
        Macierz `[[TP, FP], [FN, 0]]`: wiersze to predykcja (samochód, tło),
        kolumny to prawda (samochód, tło), jak w `confusion_matrix.png` z
        Ultralytics. Pole tło/tło jest zawsze 0.
    """
    keep = matches["scores"] >= conf
    tp = int(matches["tp"][keep].sum())
    fp = int(keep.sum()) - tp
    fn = int(matches["n_gt"]) - tp
    return np.array([[tp, fp], [fn, 0]])
