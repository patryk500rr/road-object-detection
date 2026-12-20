"""Dane dla mini-YOLO: wczytywanie etykiet, `YoloDataset`, `collate_fn` oraz
kodowanie etykiet do siatki (`encode`) i z powrotem do boxów (`decode`).

Etykiety obrazu są zawsze tensorem `(N, 5)` `[klasa, cx, cy, w, h]` (jak w
Ultralytics): klasa to numer (indeks), a nie one-hot. Do one-hot zamienia je
dopiero `encode`, bo siatka ma osobny kanał na każdą klasę.
"""
from pathlib import Path

import torch
import torchvision
import yaml
from torch.nn.functional import one_hot
from torchvision.transforms.v2 import functional as F

from src.mini_yolo.augment import augment

CAR_CLASS = 2          # numer klasy `car` w BDD100K (w trybie `car_only` staje się klasą 0)


def load_names(data, car_only=True):
    """Nazwy klas z pliku `data.yaml` (klucz `names`).

    Args:
        data: ścieżka do `data.yaml`.
        car_only: `True` - tylko `["car"]` (jedna klasa); `False` - wszystkie
            klasy z yaml w kolejności numerów.

    Returns:
        Lista nazw; jej długość to liczba klas modelu.
    """
    if car_only:
        return ["car"]
    with open(data) as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names)]
    return list(names)


def load_label(path, car_only=True):
    """Wczytuje etykiety z pliku YOLO (`class cx cy w h` w każdej linii).

    Boxy są w formacie `xywhn`, czyli znormalizowane do 0-1 względem rozmiaru
    obrazu.

    * `car_only=True` (jedna klasa): zostawia tylko wiersze z klasą `2`
      (samochód w BDD100K), a ich klasę zamienia na `0`. Pozostałe klasy są
      pomijane.
    * `car_only=False` (wiele klas): zostają wszystkie wiersze, a klasa
      zachowuje numer z pliku (`0..C-1`).

    Args:
        path: ścieżka do pliku `.txt` z etykietami.
        car_only: `True` - tylko samochody jako klasa `0`; `False` - wszystkie klasy.

    Returns:
        Tensor `float32` `(N, 5)` z wierszami `[klasa, cx, cy, w, h]`. Gdy plik
        jest pusty albo nie ma w nim żadnego pasującego obiektu, zwraca
        `torch.zeros((0, 5))`.

    Raises:
        FileNotFoundError: gdy pliku nie ma.
    """
    lines = Path(path).read_text().splitlines()
    rows = [[float(x) for x in line.split()] for line in lines if line.strip()]
    if car_only:
        rows = [[0, cx, cy, w, h] for cls, cx, cy, w, h in rows if cls == CAR_CLASS]
    if not rows:
        return torch.zeros((0, 5))
    return torch.tensor(rows, dtype=torch.float32)


class YoloDataset(torch.utils.data.Dataset):
    """Zbiór obrazów BDD100K dla mini-YOLO (jedna klasa albo wiele klas).

    W `__init__` zbiera ścieżki do obrazów i etykiet. Obrazów nie wczytuje, ale
    otwiera każdy plik etykiet (przez `load_label`), żeby sprawdzić, czy jest w
    nim co najmniej jeden pasujący obiekt; same etykiety nie są trzymane w
    pamięci. Obraz i etykiety wczytuje dopiero `__getitem__`. Do zbioru trafiają
    wyłącznie obrazy z co najmniej jednym obiektem: przy `car_only=True` jednym
    samochodem, przy `car_only=False` jakimkolwiek obiektem (dlatego zbiór jest
    wtedy większy). Obrazy bez pliku etykiet są pomijane z komunikatem.

    Zakłada układ katalogów jak w Ultralytics: obrazy w `<katalog yaml>/images/<nazwa>/`,
    etykiety w `<katalog yaml>/labels/<nazwa>/` z plikami `.txt` o tych samych
    nazwach co obrazy. Ścieżki obrazów zbioru `subset` bierze z klucza `subset`
    w pliku yaml; może to być jeden katalog albo lista katalogów (obrazy ze
    wszystkich są łączone).

    Args:
        data: ścieżka do pliku `data.yaml` (z kluczami `train`, `val`, ...).
        subset: nazwa podzbioru, np. `"train"` albo `"val"`.
        imgsz: bok obrazu po zmianie rozmiaru; obraz jest skalowany do
            kwadratu `imgsz x imgsz` (bez zachowania proporcji). Dla
            backbone'u z krokiem 32 powinien dzielić się przez 32.
        img_exts: dozwolone rozszerzenia plików obrazów (małymi literami).
        augment: gdy `True`, `__getitem__` losowo augmentuje obraz i etykiety
            (`augment.augment`); używaj tylko dla zbioru train. Po augmentacji
            `label` może mieć `N = 0` wierszy.
        car_only: `True` (domyślnie) - tylko samochody jako klasa `0`;
            `False` - wszystkie klasy z numerami z plików etykiet.

    Zwraca z `__getitem__(idx)` jedną parę `(img, label)` (jeden obraz, nie batch):
        img: tensor `float32` `(3, imgsz, imgsz)`, RGB, wartości 0-1.
        label: tensor `float32` `(N, 5)` `[klasa, cx, cy, w, h]` w formacie
            `xywhn` (znormalizowany, więc zmiana rozmiaru go nie zmienia).
            `N >= 1` (bez augmentacji) to liczba obiektów na obrazie.

    Raises:
        AssertionError: gdy `data` nie jest plikiem `.yaml`.
        KeyError: gdy w yaml nie ma klucza `subset`.
    """

    def __init__(self, data, subset, imgsz=256, img_exts=('.jpg', ), augment=False, car_only=True):
        super().__init__()
        self.imgsz = imgsz
        self.augment = augment
        self.car_only = car_only

        data = Path(data)
        assert data.suffix == ".yaml"
        self.imgs = []
        self.labels = []
        with open(data) as f:
            cfg = yaml.safe_load(f)
        dirs = cfg[subset] if isinstance(cfg[subset], list) else [cfg[subset]]

        for d in dirs:
            dir_imgs = data.parent / d
            dir_labels = data.parent / "labels" / dir_imgs.name

            for img_path in sorted(dir_imgs.iterdir()):
                if img_path.suffix.lower() in img_exts:
                    name = img_path.stem
                    try:
                        label_path = dir_labels / (name + ".txt")
                        label = load_label(label_path, car_only=self.car_only)
                        if len(label) == 0:
                            continue
                        else:
                            self.imgs.append(img_path)
                            self.labels.append(label_path)
                    except FileNotFoundError:
                        print(f"Label for image {name} not found")
                        continue

    def __len__(self):
        assert len(self.imgs) == len(self.labels)
        return len(self.labels)

    def __getitem__(self, idx):
        img = torchvision.io.decode_image(str(self.imgs[idx]), mode=torchvision.io.ImageReadMode.RGB)
        img = F.resize(img, [self.imgsz, self.imgsz], antialias=True)
        img = F.to_dtype(img, torch.float32, scale=True)
        label = load_label(self.labels[idx], car_only=self.car_only)
        if self.augment:
            img, label = augment(img, label)

        return (img, label)


def collate_fn(pairs):
    """Składa listę próbek z `YoloDataset` w jeden batch dla `DataLoader`.

    Obrazy mają ten sam rozmiar, więc są sklejane w jeden tensor. Etykiety mają
    różną liczbę wierszy `N_i` (różna liczba obiektów na obrazie), więc nie
    da się ich ułożyć w jeden tensor i zostają listą. Używaj jako
    `DataLoader(ds, batch_size=8, collate_fn=collate_fn)` (bez nawiasów po nazwie).
    Ręcznie wywołuj ją na **liście** par, np. `collate_fn([ds[0], ds[1]])`;
    pojedyncza para `ds[0]` (bez listy) powoduje błąd rozpakowania.

    Args:
        pairs: lista długości `B` par `(img, label)`, tak jak zwraca
            `YoloDataset.__getitem__`: `img` `(3, H, W)`, `label` `(N_i, 5)`.
            Nie jest to pojedyncza para.

    Returns:
        Para `(images, labels)`: `images` to tensor `(B, 3, H, W)`, a `labels`
        to lista `B` tensorów `(N_i, 5)` w kolejności obrazów w batchu.
    """
    images = []
    labels = []

    for image, label in pairs:
        images.append(image)
        labels.append(label)

    return torch.stack(images), labels


def encode(label, S, num_classes=1):
    """Koduje etykiety jednego obrazu do targetu siatki (styl YOLO v1).

    Przyjmuje etykiety **jednego** obrazu, czyli tensor `(N, 5)`, a nie całą
    listę etykiet z batcha. Dla batcha użyj `encode_batch`.

    Obraz jest dzielony na siatkę `S x S`. Każdy obiekt trafia do komórki, w
    której leży jego środek: kolumna `j = int(cx * S)`, wiersz `i = int(cy * S)`
    (oba ograniczone do `S - 1`, więc `cx = 1.0` nie wychodzi poza tensor).
    Pierwszy indeks tensora to wiersz (oś y), a drugi kolumna (oś x).

    Komórka może zawierać najwyżej jeden obiekt. Gdy środki dwóch obiektów
    wpadają do tej samej komórki (także różnych klas), zostaje box o większym
    polu `w * h`, a drugi jest pomijany (przy dokładnie równych polach zostaje
    wcześniejszy, więc wynik może zależeć od kolejności boxów).

    Wektor komórki to `[obj, x, y, w, h, klasa (num_classes wartości)]`:
        obj: `1` gdy w komórce jest obiekt, `0` gdy jej nie ma.
        x, y: położenie środka względem komórki (0-1):
            `x = cx * S - j`, `y = cy * S - i`.
        w, h: rozmiar względem całego obrazu (0-1), bez zmian.
        klasa: one-hot klasy obiektu (jedna jedynka na `num_classes` kanałów).
    W pustych komórkach wszystkie wartości wynoszą `0`.

    Args:
        label: tensor `(N, 5)` z wierszami `[klasa, cx, cy, w, h]` w formacie
            `xywhn` (tak jak zwraca `load_label`); `N` może wynosić `0`.
        S: rozmiar siatki (liczba komórek w poziomie i w pionie).
        num_classes: liczba klas modelu; numery klas w `label` muszą być
            mniejsze. Przy `1` klasa jest zawsze `0`.

    Returns:
        Tensor `float32` `(S, S, 5 + num_classes)`.
    """
    grid_cell = torch.zeros((S, S, 5 + num_classes), dtype=torch.float32)

    for box in label:
        cls = int(box[0])
        cx, cy, w, h = box[1:]
        j = min(int(cx * S), S - 1)
        i = min(int(cy * S), S - 1)

        if grid_cell[i, j, 0] == 0 or grid_cell[i, j, 3] * grid_cell[i, j, 4] < w * h:
            grid_cell[i, j, 0] = 1.
            grid_cell[i, j, 1] = cx * S - j
            grid_cell[i, j, 2] = cy * S - i
            grid_cell[i, j, 3] = w
            grid_cell[i, j, 4] = h
            grid_cell[i, j, 5:] = one_hot(torch.tensor(cls), num_classes).float()

    return grid_cell


def encode_batch(labels, S, num_classes=1):
    """Koduje etykiety całego batcha (`encode` w pętli po obrazach).

    Args:
        labels: lista `B` tensorów `(N_i, 5)`, tak jak zwraca `collate_fn`.
        S: rozmiar siatki.
        num_classes: liczba klas modelu (jak w `encode`).

    Returns:
        Tensor `(B, S, S, 5 + num_classes)`.
    """
    return torch.stack([encode(lab, S, num_classes) for lab in labels])


def decode(target, conf):
    """Zamienia siatkę (target z `encode` albo predykcję modelu) na listę boxów.

    Działa odwrotnie do `encode`: dla każdej komórki z `obj >= conf` odtwarza
    środek w całym obrazie, `cx = (x + j) / S` i `cy = (y + i) / S`, gdzie `i`
    to wiersz, a `j` kolumna. `w` i `h` są przepisywane bez zmian, a klasa to
    `argmax` z kanałów klas (dla jednej klasy zawsze `0`).
    Boxy pominięte przy kolizji w `encode` nie wracają.

    Próg `conf` pozwala użyć tej samej funkcji dla targetu i dla predykcji.
    Target ma `obj` równe dokładnie `0` albo `1`, więc działa z dowolnym
    `conf` z przedziału `(0, 1]`. Predykcja ma `obj` ciągłe (po sigmoidzie),
    więc box jest brany tylko wtedy, gdy model jest wystarczająco pewny.

    Args:
        target: tensor `(S, S, 5 + C)` z wierszami `[obj, x, y, w, h, klasa (C)]`
            (jeden obraz, nie batch).
        conf: próg objectness; komórka jest brana, gdy `obj >= conf`
            (np. `0.5` dla predykcji, `1.0` albo `0.5` dla targetu).

    Returns:
        Tensor `(M, 5)` z wierszami `[klasa, cx, cy, w, h]` w formacie
        `xywhn`, gdzie `M` to liczba komórek z `obj >= conf`. Gdy nie ma
        żadnej, zwraca `torch.zeros((0, 5))`.
    """
    S = target.shape[0]
    boxes = []

    for j in range(S):          # kolumna (zewnętrzna pętla, jak w oryginale: kolejność boxów bez zmian)
        for i in range(S):      # wiersz
            if target[i, j, 0] >= conf:
                cx = (target[i, j, 1] + j) / S
                cy = (target[i, j, 2] + i) / S
                w = target[i, j, 3]
                h = target[i, j, 4]
                cls = target[i, j, 5:].argmax()
                boxes.append(torch.tensor([float(cls), cx, cy, w, h]))

    if not boxes:
        return torch.zeros((0, 5))
    return torch.stack(boxes, dim=0)


def decode_batch(targets, conf):
    """Dekoduje siatki całego batcha (`decode` w pętli po obrazach).

    Args:
        targets: tensor `(B, S, S, 5 + C)` (target albo predykcja modelu).
        conf: próg objectness, jak w `decode`.

    Returns:
        Lista `B` tensorów `(M_i, 5)` `[klasa, cx, cy, w, h]`. To lista, a nie
        jeden tensor, bo liczba boxów `M_i` różni się między obrazami.
    """
    return [decode(t, conf) for t in targets]
