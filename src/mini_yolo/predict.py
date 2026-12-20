"""Predykcja mini-YOLO: siatka z modelu -> boxy w pikselach ze score i klasą."""
import torch

from src.mini_yolo.boxes import nms, xywhn_to_xyxy


def grid_to_detections(pred, S, imgsz, conf=0.01):
    """Zamienia siatkę z modelu (jeden obraz) na boxy ze score i klasą.

    Podobne do `decode`, ale zwraca boxy w pikselach (`xyxy`) i zachowuje score,
    którego mAP i NMS potrzebują do sortowania. Każda komórka daje jeden box:

    * jedna klasa (`C = 1`): `score = obj`, klasa `0`;
    * wiele klas (`C > 1`): `score = obj * p_klasy` dla klasy o najwyższym
      prawdopodobieństwie (jak `conf = obj * cls` w YOLOv5), a klasa to ten
      `argmax`.

    Args:
        pred: tensor `(S, S, 5 + C)` z wierszami `[obj, x, y, w, h, klasa (C)]`
            (jeden obraz).
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        conf: próg score. Do mAP daj niski (np. 0.01), żeby nie ucinać
            krzywej precision-recall; do rysowania wyższy (np. 0.25-0.5).

    Returns:
        Słownik `{"boxes": (M, 4), "scores": (M,), "labels": (M,)}`, boxy w
        formacie `xyxy` w pikselach, `labels` to numery klas (`int64`).
    """
    if pred.shape[-1] > 6:
        cls_prob, labels = pred[..., 5:].max(dim=-1)        # (S, S)
        score = pred[..., 0] * cls_prob
    else:
        score = pred[..., 0]
        labels = torch.zeros(score.shape, dtype=torch.long)

    mask = score >= conf                      # (S, S)
    cells = pred[mask]                        # (M, 5 + C)
    i, j = mask.nonzero(as_tuple=True)        # wiersz i kolumna każdej komórki

    cx = (cells[:, 1] + j) / S
    cy = (cells[:, 2] + i) / S
    xywhn = torch.stack([cx, cy, cells[:, 3], cells[:, 4]], dim=1)

    return {
        "boxes": xywhn_to_xyxy(xywhn) * imgsz,
        "scores": score[mask],
        "labels": labels[mask],
    }


def nms_per_class(det, iou_thr):
    """NMS osobno dla każdej klasy (box jednej klasy nie wyklucza boxu innej).

    Args:
        det: słownik `{"boxes", "scores", "labels"}` z `grid_to_detections`.
        iou_thr: próg IoU dla NMS.

    Returns:
        Tensor `int64` z indeksami zachowanych detekcji (w `det`), posortowany
        po malejącym `score`.
    """
    keep = []
    for c in det["labels"].unique():
        idx = (det["labels"] == c).nonzero(as_tuple=True)[0]
        k = nms(det["boxes"][idx], det["scores"][idx], iou_thr)
        keep.append(idx[k])
    if not keep:
        return torch.zeros(0, dtype=torch.int64)
    keep = torch.cat(keep)
    return keep[det["scores"][keep].argsort(descending=True)]


@torch.no_grad()
def predict_batch(model, images, S, imgsz, device, conf=0.25, iou_thr=0.5):
    """Predykcja dla batcha obrazów: model, próg pewności i NMS per klasa.

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        images: tensor `(B, 3, imgsz, imgsz)`, RGB, 0-1 (jak z `YoloDataset`).
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        device: urządzenie modelu.
        conf: próg score (`obj * p_klasy`, a dla jednej klasy `obj`).
        iou_thr: próg IoU dla NMS (usuwa duplikaty z sąsiednich komórek tej
            samej klasy).

    Returns:
        Lista `B` słowników `{"boxes", "scores", "labels"}` (jak w
        `grid_to_detections`), po NMS, posortowanych po malejącym `score`.
    """
    model.eval()
    pred = model(images.to(device)).cpu()

    results = []
    for p in pred:
        det = grid_to_detections(p, S, imgsz, conf)
        keep = nms_per_class(det, iou_thr)
        results.append({k: v[keep] for k, v in det.items()})
    return results
