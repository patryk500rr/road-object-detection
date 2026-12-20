"""Augmentacje treningowe dla mini-YOLO (obraz razem z boxami)."""
import random

import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

_color_jitter = v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02)


def augment(img, label, flip_p=0.5, scale=(0.7, 1.3), translate=0.1, min_visible=0.3):
    """Losowo zmienia obraz i przelicza etykiety tak, żeby boxy dalej pasowały.

    Kolejno: odbicie poziome, zmiana kolorów (jasność, kontrast, nasycenie,
    odcień) oraz losowe przeskalowanie i przesunięcie obrazu. Skala > 1
    przybliża scenę (boxy rosną i mogą wyjść poza obraz), skala < 1 oddala ją
    (puste brzegi są wypełnione szarością). Box przycięty do obrazu zostaje
    tylko wtedy, gdy widać co najmniej `min_visible` jego pola (po
    przeskalowaniu); inaczej jest usuwany. Może więc zostać zero boxów.

    Args:
        img: tensor `float32` `(3, H, W)`, wartości 0-1.
        label: tensor `(N, n_c + 4)` `[klasa (n_c wartości), cx, cy, w, h]`
            w formacie `xywhn`. `n_c = 1` (jedna klasa, klasa jako liczba)
            albo `n_c = num_classes` (one-hot); `n_c` jest wyznaczane z liczby
            kolumn: `n_c = label.shape[1] - 4`. Kolumny klasy są przepisywane
            bez zmian.
        flip_p: prawdopodobieństwo odbicia poziomego.
        scale: zakres losowej skali `(min, max)`.
        translate: maksymalne przesunięcie jako ułamek rozmiaru obrazu
            (losowane osobno w poziomie i w pionie z `[-translate, translate]`).
        min_visible: minimalny ułamek pola boxa, który musi zostać w obrazie.

    Returns:
        Para `(img, label)`: obraz `(3, H, W)` i etykiety `(M, n_c + 4)`,
        `M <= N` (`(0, n_c + 4)` gdy nic nie zostało).
    """
    label = label.clone()
    n_c = label.shape[1] - 4

    if random.random() < flip_p:
        img = F.horizontal_flip(img)
        label[:, n_c] = 1 - label[:, n_c]

    img = _color_jitter(img).clamp(0, 1)

    s = random.uniform(*scale)
    tx = random.uniform(-translate, translate)
    ty = random.uniform(-translate, translate)
    H, W = img.shape[-2:]
    img = F.affine(img, angle=0.0, translate=[tx * W, ty * H], scale=s, shear=[0.0, 0.0], fill=[0.5])

    if len(label) == 0:
        return img, label

    # środek obrazu (0.5, 0.5) jest punktem stałym skalowania, potem przesunięcie
    cx = (label[:, n_c] - 0.5) * s + 0.5 + tx
    cy = (label[:, n_c + 1] - 0.5) * s + 0.5 + ty
    w, h = label[:, n_c + 2] * s, label[:, n_c + 3] * s
    x1, x2 = (cx - w / 2).clamp(0, 1), (cx + w / 2).clamp(0, 1)
    y1, y2 = (cy - h / 2).clamp(0, 1), (cy + h / 2).clamp(0, 1)

    visible = (x2 - x1) * (y2 - y1) / (w * h)
    keep = (visible >= min_visible) & (x2 - x1 > 0.01) & (y2 - y1 > 0.01)

    new = torch.cat([label[:, :n_c], torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=1)], dim=1)
    return img, new[keep]
