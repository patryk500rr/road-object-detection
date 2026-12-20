"""Operacje na boxach: konwersje formatów i IoU.

Formaty (wszystkie współrzędne zwykle znormalizowane do 0-1):
    xywhn: [cx, cy, w, h]    środek boxa, szerokość, wysokość
    xyxy:  [x1, y1, x2, y2]  lewy górny i prawy dolny róg

Oś y rośnie w dół (jak w obrazie), więc y1 < y2.
"""
import torch


def xywhn_to_xyxy(box):
    """Zamienia boxy z formatu `xywhn` na `xyxy`.

    Nie skaluje do pikseli: wynik jest w tej samej skali co wejście
    (dla danych znormalizowanych nadal 0-1).

    Args:
        box: tensor `(..., 4)` w formacie `[cx, cy, w, h]`, np. `(4,)` lub `(N, 4)`.

    Returns:
        Tensor `(..., 4)` w formacie `[x1, y1, x2, y2]`, o tym samym kształcie co `box`.
    """
    cx, cy, w, h = box[..., 0], box[..., 1], box[..., 2], box[..., 3]

    x1 = cx - w/2.
    y1 = cy - h/2.

    x2 = cx + w/2.
    y2 = cy + h/2.
    return torch.stack([x1, y1, x2, y2], dim=-1)


def xyxy_to_xywhn(box):
    """Zamienia boxy z formatu `xyxy` na `xywhn` (odwrotność `xywhn_to_xyxy`).

    Nie zmienia skali: jeśli wejście jest znormalizowane, wynik też.

    Args:
        box: tensor `(..., 4)` w formacie `[x1, y1, x2, y2]`, np. `(4,)` lub `(N, 4)`.

    Returns:
        Tensor `(..., 4)` w formacie `[cx, cy, w, h]`, o tym samym kształcie co `box`.
    """
    x1, y1, x2, y2 = box[..., 0], box[..., 1], box[..., 2], box[..., 3]

    w = x2 - x1
    h = y2 - y1

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    return torch.stack([cx, cy, w, h], dim=-1)


def box_iou(a, b, type='xyxy'):
    """Macierz IoU (intersection over union) między każdą parą boxów z `a` i `b`.

    IoU = pole przecięcia / pole sumy. Wynosi 0 dla boxów rozłącznych (także
    stykających się tylko brzegiem lub rogiem) i 1 dla identycznych. Do
    mianownika dodane jest `1e-8`, więc boxy o zerowym polu dają 0, a nie NaN.

    Args:
        a: tensor `(N, 4)`.
        b: tensor `(M, 4)`.
        type: format obu wejść, `'xyxy'` (domyślnie) albo `'xywhn'`
            (wtedy są najpierw konwertowane przez `xywhn_to_xyxy`).

    Returns:
        Tensor `(N, M)`, gdzie element `[i, j]` to IoU boxu `a[i]` z boxem `b[j]`.
    """

    if type == "xywhn":
        a, b = xywhn_to_xyxy(a), xywhn_to_xyxy(b)


    a = a[:, None, :]
    b = b[None, :, :]
    total = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])

    left = torch.maximum(a[..., 0], b[..., 0])
    right = torch.minimum(a[..., 2], b[..., 2])
    top = torch.maximum(a[..., 1], b[..., 1])
    bottom = torch.minimum(a[..., 3], b[..., 3])

    intersection = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)

    IoU = intersection / (total - intersection + 1e-8)


    return IoU


def nms(boxes, scores, iou_thr):
    """Non-Maximum Suppression: usuwa duplikaty wykryć tego samego obiektu.

    Algorytm zachłanny: bierze box o najwyższym `scores`, zachowuje go,
    odrzuca wszystkie pozostałe boxy, których IoU z nim przekracza `iou_thr`,
    po czym powtarza to dla następnego najlepszego spośród nieodrzuconych,
    aż żaden nie zostanie. Działa na wszystkich boxach naraz, bez rozróżniania
    klas (dla wielu klas użyj `predict.nms_per_class`, które woła ją osobno dla
    każdej klasy).

    Args:
        boxes: tensor `(N, 4)` w formacie `xyxy`.
        scores: tensor `(N,)` z pewnością każdego boxu (w tej samej kolejności co `boxes`).
        iou_thr: próg IoU. Box jest odrzucany, gdy jego IoU z lepszym, już
            zachowanym boxem jest większe od progu (równe progowi zostaje).

    Returns:
        Tensor `int64` z indeksami zachowanych boxów (indeksy w oryginalnym
        `boxes`), w kolejności malejących `scores`. Pusty tensor `(0,)`, gdy
        `N = 0`. Do wybrania boxów: `boxes[keep]`, `scores[keep]`.
    """
    scores_sorted = scores.argsort(descending=True)
    keep = []
    alive = torch.ones(len(boxes), dtype=torch.bool)
    while alive.any():
        best_idx = [s for s in scores_sorted if alive[s]][0]
        keep.append(best_idx)
        alive[best_idx] = 0
        IoU = box_iou(boxes[best_idx][None], boxes)
        alive[IoU[0] > iou_thr] = 0

    if len(keep) == 0:
        return torch.zeros(0, dtype=torch.int64)
    else:
        return torch.tensor(keep, dtype=torch.int64)
