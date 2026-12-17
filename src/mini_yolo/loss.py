"""Funkcja straty mini-YOLO v1."""
import torch
from torch.nn.functional import mse_loss


def yolo_loss(pred, gt, lambda_coord=5, lambda_noobj=0.5, return_parts=False):
    """Funkcja straty mini-YOLO v1 (suma kwadratów błędów, jak w YOLO v1).

    Porównuje predykcję sieci z targetem z `encode`. Komórki z obiektem
    (`gt[..., 0] == 1`) i bez obiektu liczone są osobno. Wszystkie człony to
    sumy (nie średnie) po komórkach, a na końcu wynik jest dzielony przez
    liczbę obrazów w batchu `B`.

    Składniki (suma czterech daje całą stratę):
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
    Klasa nie jest liczona (w v1 jest tylko jedna klasa).

    Args:
        pred: tensor `(B, S, S, 6)` z modelu, kolejność `[obj, x, y, w, h, klasa]`,
            wartości po sigmoidzie (0-1).
        gt: tensor `(B, S, S, 6)` z `encode_batch`, ta sama kolejność kanałów.
        lambda_coord: waga członów współrzędnych (domyślnie 5).
        lambda_noobj: waga członu pustych komórek (domyślnie 0.5).
        return_parts: gdy `True`, zwraca też słownik składników (do logowania).

    Returns:
        Przy `return_parts=False`: skalar (tensor 0-wymiarowy) z gradientem
        względem `pred`. Dla `pred == gt` wynosi `0`.
        Przy `return_parts=True`: para `(loss, parts)`, gdzie `parts` to słownik
        zwykłych liczb `{"xy", "wh", "obj", "noobj"}`, już podzielonych przez `B`
        (bez gradientu).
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

    loss = (loss_xy + loss_wh + loss_obj + loss_noobj) / B
    if not return_parts:
        return loss

    parts = {
        "xy": loss_xy.item() / B,
        "wh": loss_wh.item() / B,
        "obj": loss_obj.item() / B,
        "noobj": loss_noobj.item() / B,
    }
    return loss, parts
