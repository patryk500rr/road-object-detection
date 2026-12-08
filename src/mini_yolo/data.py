"""Dane dla mini-YOLO: wczytywanie etykiet (i dalej Dataset, enkoder siatki)."""
from pathlib import Path

import torch


def load_label(path):
    """Wczytuje etykiety samochodów z pliku YOLO (`class cx cy w h` w każdej linii).

    Zostawia tylko wiersze z klasą `2` (samochód w BDD100K), a ich klasę
    zamienia na `0`, bo w mini-YOLO v1 jest jedna klasa. Pozostałe klasy
    (piesi, ciężarówki, światła itd.) są pomijane. Klasa jest zwykłą liczbą
    (bez one-hot), a boxy są w formacie `xywhn`, czyli znormalizowane do 0-1
    względem rozmiaru obrazu.

    Args:
        path: ścieżka do pliku `.txt` z etykietami.

    Returns:
        Tensor `float32` `(N, 5)`, gdzie wiersz to `[0, cx, cy, w, h]`, a `N`
        to liczba samochodów na obrazie. Gdy plik jest pusty albo nie ma w nim
        żadnego samochodu, zwraca `torch.zeros((0, 5))`.

    Raises:
        FileNotFoundError: gdy pliku nie ma.
    """
    lines = Path(path).read_text().splitlines()
    rows = [[float(x) for x in line.split()] for line in lines if line.strip()]
    rows = [[0, cx, cy, w, h] for cls, cx, cy, w, h in rows if cls == 2]
    if not rows:
        return torch.zeros((0, 5))
    return torch.tensor(rows, dtype=torch.float32)
