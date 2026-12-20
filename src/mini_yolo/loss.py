"""Funkcje straty mini-YOLO: `v1_loss` (MSE jak w YOLO v1) i `iou_loss` (CIoU / GIoU).

Obie działają dla jednej klasy i dla wielu. Liczba klas `C` wynika z kształtu
tensorów: `pred` i `gt` mają `5 + C` kanałów `[obj, x, y, w, h, klasa (C)]`.
Dla `C = 1` człon klasy jest pomijany (jest tylko jedna klasa, więc nie ma czego
się uczyć), dla `C > 1` dochodzi człon `cls`.
"""
import torch
from torch.nn.functional import binary_cross_entropy, mse_loss
from torchvision.ops import complete_box_iou_loss, generalized_box_iou_loss

from src.mini_yolo.boxes import xywhn_to_xyxy


def v1_loss(pred, gt, lambda_coord=5, lambda_noobj=0.5, lambda_cls=1.0, return_parts=False):
    """Funkcja straty mini-YOLO v1 (suma kwadratów błędów, jak w YOLO v1).

    Porównuje predykcję sieci z targetem z `encode`. Komórki z obiektem
    (`gt[..., 0] == 1`) i bez obiektu liczone są osobno. Wszystkie człony to
    sumy (nie średnie) po komórkach, a na końcu wynik jest dzielony przez
    liczbę obrazów w batchu `B`.

    Składniki (suma daje całą stratę):
        xy: tylko komórki z obiektem. Suma kwadratów błędów dla `x` i `y`,
            pomnożona przez `lambda_coord`.
        wh: tylko komórki z obiektem. Suma kwadratów błędów dla `sqrt(w)` i
            `sqrt(h)`, pomnożona przez `lambda_coord`. Pierwiastek zwiększa
            karę za błąd w małych boxach. Predykcja jest obcinana od dołu
            (`clamp(min=1e-8)`), żeby uniknąć `sqrt(0)`.
        obj: tylko komórki z obiektem. `(1 - obj_pred)^2`, czyli sieć ma
            przewidywać objectness bliskie 1.
        noobj: komórki bez obiektu. `obj_pred^2` pomnożone przez
            `lambda_noobj`, czyli objectness ma być bliskie 0.
        cls: tylko komórki z obiektem i tylko gdy klas jest więcej niż jedna.
            Suma kwadratów błędów między prawdopodobieństwami klas a one-hot
            (jak w oryginalnym YOLO v1), pomnożona przez `lambda_cls`.

    Args:
        pred: tensor `(B, S, S, 5 + C)` z modelu, kolejność
            `[obj, x, y, w, h, klasa (C)]`, wartości po sigmoidzie (0-1).
        gt: tensor `(B, S, S, 5 + C)` z `encode_batch`, ta sama kolejność kanałów.
        lambda_coord: waga członów współrzędnych (domyślnie 5).
        lambda_noobj: waga członu pustych komórek (domyślnie 0.5).
        lambda_cls: waga członu klas (domyślnie 1); tylko dla `C > 1`.
        return_parts: gdy `True`, zwraca też słownik składników (do logowania).

    Returns:
        Przy `return_parts=False`: skalar (tensor 0-wymiarowy) z gradientem
        względem `pred`. Dla `pred == gt` wynosi `0`.
        Przy `return_parts=True`: para `(loss, parts)`, gdzie `parts` to słownik
        zwykłych liczb `{"xy", "wh", "obj", "noobj", "cls"}`, już podzielonych
        przez `B` (bez gradientu). `cls` wynosi `0` dla jednej klasy.
    """
    B = pred.shape[0]
    obj = gt[..., 0] == 1
    noobj = ~obj

    l_x = mse_loss(pred[obj, 1], gt[obj, 1], reduction="sum")
    l_y = mse_loss(pred[obj, 2], gt[obj, 2], reduction="sum")
    l_w = mse_loss(torch.sqrt(torch.clamp(pred[obj, 3], min=1e-8)), torch.sqrt(gt[obj, 3]), reduction="sum")
    l_h = mse_loss(torch.sqrt(torch.clamp(pred[obj, 4], min=1e-8)), torch.sqrt(gt[obj, 4]), reduction="sum")

    loss_xy = lambda_coord * (l_x + l_y)
    loss_wh = lambda_coord * (l_w + l_h)
    loss_obj = torch.sum((1 - pred[obj, 0]) ** 2)
    loss_noobj = lambda_noobj * torch.sum(pred[noobj, 0] ** 2)
    if pred.shape[-1] > 6:
        loss_cls = lambda_cls * mse_loss(pred[obj, 5:], gt[obj, 5:], reduction="sum")
    else:
        loss_cls = pred.new_zeros(())

    loss = (loss_xy + loss_wh + loss_obj + loss_noobj + loss_cls) / B
    if not return_parts:
        return loss

    parts = {
        "xy": loss_xy.item() / B,
        "wh": loss_wh.item() / B,
        "obj": loss_obj.item() / B,
        "noobj": loss_noobj.item() / B,
        "cls": loss_cls.item() / B,
    }
    return loss, parts


def iou_loss(pred, gt, lambda_coord=5, lambda_noobj=0.5, lambda_cls=1.0, type="complete", return_parts=False):
    """Strata z członem IoU zamiast MSE dla boxów (CIoU albo GIoU).

    Człony `obj` i `noobj` jak w `v1_loss`. Zamiast `xy` i `wh` jest jeden
    człon boxu: `lambda_coord` razy suma `complete_box_iou_loss` (CIoU) albo
    `generalized_box_iou_loss` (GIoU) po komórkach z obiektem. Boxy pred i gt są
    liczone w układzie całego obrazu (`(x + j) / S`, `(y + i) / S`), żeby IoU
    porównywał te same współrzędne.

    Dla wielu klas (`C > 1`) dochodzi człon `cls`: binary cross-entropy między
    prawdopodobieństwami klas a one-hot, sumowana po komórkach z obiektem i po
    klasach, razy `lambda_cls` (jak w YOLOv5/v8, osobny sigmoid na klasę).

    Args:
        pred: tensor `(B, S, S, 5 + C)` z modelu.
        gt: tensor `(B, S, S, 5 + C)` z `encode_batch`.
        lambda_coord: waga członu boxu (domyślnie 5).
        lambda_noobj: waga członu pustych komórek (domyślnie 0.5).
        lambda_cls: waga członu klas (domyślnie 1); tylko dla `C > 1`.
        type: `"complete"` (CIoU) albo `"generalized"` (GIoU).
        return_parts: gdy `True`, zwraca też słownik składników (do logowania).

    Returns:
        Skalar albo para `(loss, parts)`; `parts` to
        `{"xy", "wh", "obj", "noobj", "cls"}` podzielone przez `B`. Cały człon
        boxu jest pod kluczem `xy`, a `wh` wynosi `0`.

    Raises:
        ValueError: gdy `type` nie jest `"complete"` ani `"generalized"`.
    """
    if type not in ["complete", "generalized"]:
        raise ValueError(f"Nieznany typ straty IoU: {type}. Dozwolone: 'complete', 'generalized'.")
    B = pred.shape[0]
    S = gt.shape[1]
    ch = pred.shape[-1]
    pred, gt = torch.reshape(pred, (-1, S * S, ch)), torch.reshape(gt, (-1, S * S, ch))
    obj = gt[..., 0] == 1
    noobj = ~obj

    _, ci = obj.nonzero(as_tuple=True)
    i, j = ci // S, ci % S

    def to_xyxy(t):
        cx = (t[..., 0] + j) / S
        cy = (t[..., 1] + i) / S
        w = t[..., 2]
        h = t[..., 3]

        return xywhn_to_xyxy(torch.stack([cx, cy, w, h], dim=-1))

    pred_boxes = to_xyxy(pred[obj, 1:5])
    gt_boxes = to_xyxy(gt[obj, 1:5])

    if type == "complete":
        loss_box = lambda_coord * complete_box_iou_loss(pred_boxes, gt_boxes, reduction="sum")
    else:
        loss_box = lambda_coord * generalized_box_iou_loss(pred_boxes, gt_boxes, reduction="sum")

    loss_obj = torch.sum((1 - pred[obj, 0]) ** 2)
    loss_noobj = lambda_noobj * torch.sum(pred[noobj, 0] ** 2)
    if ch > 6:
        loss_cls = lambda_cls * binary_cross_entropy(pred[obj, 5:], gt[obj, 5:], reduction="sum")
    else:
        loss_cls = pred.new_zeros(())

    loss = (loss_box + loss_obj + loss_noobj + loss_cls) / B
    if not return_parts:
        return loss

    parts = {
        "xy": loss_box.item() / B,
        "wh": 0,
        "obj": loss_obj.item() / B,
        "noobj": loss_noobj.item() / B,
        "cls": loss_cls.item() / B,
    }
    return loss, parts
