"""Predykcja mini-YOLO: siatka z modelu -> boxy w pikselach ze score."""
import torch

from src.mini_yolo.boxes import nms, xywhn_to_xyxy


def grid_to_detections(pred, S, imgsz, conf=0.01):
    """Zamienia siatkę z modelu (jeden obraz) na boxy ze score.

    Podobne do `decode`, ale zwraca boxy w pikselach (`xyxy`) i zachowuje
    objectness jako `scores`, którego mAP i NMS potrzebują do sortowania.

    Args:
        pred: tensor `(S, S, 6)` z wierszami `[obj, x, y, w, h, klasa]` (jeden obraz).
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        conf: próg objectness. Do mAP daj niski (np. 0.01), żeby nie ucinać
            krzywej precision-recall; do rysowania wyższy (np. 0.25-0.5).

    Returns:
        Słownik `{"boxes": (M, 4), "scores": (M,), "labels": (M,)}`, boxy w
        formacie `xyxy` w pikselach. Etykieta jest zawsze 0 (jedna klasa).
    """
    mask = pred[..., 0] >= conf               # (S, S)
    cells = pred[mask]                        # (M, 6)
    i, j = mask.nonzero(as_tuple=True)        # wiersz i kolumna każdej komórki

    cx = (cells[:, 1] + j) / S
    cy = (cells[:, 2] + i) / S
    xywhn = torch.stack([cx, cy, cells[:, 3], cells[:, 4]], dim=1)

    return {
        "boxes": xywhn_to_xyxy(xywhn) * imgsz,
        "scores": cells[:, 0],
        "labels": torch.zeros(len(cells), dtype=torch.long),
    }


@torch.no_grad()
def predict_batch(model, images, S, imgsz, device, conf=0.25, iou_thr=0.5):
    """Predykcja dla batcha obrazów: model, próg pewności i NMS.

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        images: tensor `(B, 3, imgsz, imgsz)`, RGB, 0-1 (jak z `CarDataset`).
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        device: urządzenie modelu.
        conf: próg objectness.
        iou_thr: próg IoU dla NMS (usuwa duplikaty z sąsiednich komórek).

    Returns:
        Lista `B` słowników `{"boxes", "scores", "labels"}` (jak w
        `grid_to_detections`), po NMS.
    """
    model.eval()
    pred = model(images.to(device)).cpu()

    results = []
    for p in pred:
        det = grid_to_detections(p, S, imgsz, conf)
        keep = nms(det["boxes"], det["scores"], iou_thr)
        results.append({k: v[keep] for k, v in det.items()})
    return results
