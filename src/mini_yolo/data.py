"""Dane dla mini-YOLO: wczytywanie etykiet, `CarDataset`, `collate_fn` oraz
kodowanie etykiet do siatki (`encode`) i z powrotem do boxów (`decode`)."""
from pathlib import Path
import yaml
import torch
import torchvision
from torchvision.transforms.v2 import functional as F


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


class CarDataset(torch.utils.data.Dataset):
    """Zbiór obrazów BDD100K z samochodami (mini-YOLO v1, jedna klasa).

    W `__init__` zbiera ścieżki do obrazów i etykiet. Obrazów nie wczytuje, ale
    otwiera każdy plik etykiet (przez `load_label`), żeby sprawdzić, czy jest w
    nim samochód; same etykiety nie są trzymane w pamięci. Obraz i etykiety
    wczytuje dopiero `__getitem__`. Do zbioru trafiają wyłącznie obrazy, które
    mają co najmniej jeden samochód. Obrazy bez pliku etykiet są pomijane z
    komunikatem.

    Zakłada układ katalogów jak w Ultralytics: `<katalog yaml>/labels/<subset>/`
    z plikami `.txt` o tych samych nazwach co obrazy, a ścieżkę do obrazów
    zbioru `subset` bierze z klucza `subset` w pliku yaml.

    Args:
        data: ścieżka do pliku `data.yaml` (z kluczami `train`, `val`, ...).
        subset: nazwa podzbioru, np. `"train"` albo `"val"`.
        imgsz: bok obrazu po zmianie rozmiaru; obraz jest skalowany do
            kwadratu `imgsz x imgsz` (bez zachowania proporcji). Dla
            backbone'u z krokiem 32 powinien dzielić się przez 32.
        img_exts: dozwolone rozszerzenia plików obrazów (małymi literami).

    Zwraca z `__getitem__(idx)` jedną parę `(img, label)` (jeden obraz, nie batch):
        img: tensor `float32` `(3, imgsz, imgsz)`, RGB, wartości 0-1.
        label: tensor `float32` `(N, 5)`, wiersz `[0, cx, cy, w, h]` w formacie
            `xywhn` (znormalizowany, więc zmiana rozmiaru go nie zmienia).
            `N >= 1` to liczba samochodów na obrazie.

    Raises:
        AssertionError: gdy `data` nie jest plikiem `.yaml`.
        KeyError: gdy w yaml nie ma klucza `subset`.
    """

    def __init__(self, data, subset, imgsz=256, img_exts=('.jpg', )):
        super().__init__()
        self.imgsz = imgsz

        data = Path(data)
        assert data.suffix == ".yaml"
        self.imgs = []
        self.labels = []
        with open(data) as f:
            cfg = yaml.safe_load(f)
            dir_imgs = data.parent / cfg[subset]
            dir_labels = data.parent / "labels" / subset

            for img_path in sorted(dir_imgs.iterdir()):
                if img_path.suffix.lower() in img_exts:
                    name = img_path.stem
                    try:
                        label_path = dir_labels / (name + ".txt")
                        label = load_label(label_path)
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
        label = load_label(self.labels[idx])

        return (img, label)


def collate_fn(pairs):
    """Składa listę próbek z `CarDataset` w jeden batch dla `DataLoader`.

    Obrazy mają ten sam rozmiar, więc są sklejane w jeden tensor. Etykiety mają
    różną liczbę wierszy `N_i` (różna liczba samochodów na obrazie), więc nie
    da się ich ułożyć w jeden tensor i zostają listą. Używaj jako
    `DataLoader(ds, batch_size=8, collate_fn=collate_fn)` (bez nawiasów po nazwie).
    Ręcznie wywołuj ją na **liście** par, np. `collate_fn([ds[0], ds[1]])`;
    pojedyncza para `ds[0]` (bez listy) powoduje błąd rozpakowania.

    Args:
        pairs: lista długości `B` par `(img, label)`, tak jak zwraca
            `CarDataset.__getitem__`: `img` `(3, H, W)`, `label` `(N_i, 5)`.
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


def encode(label, S):
    """Koduje etykiety jednego obrazu do targetu siatki (styl YOLO v1).

    Przyjmuje etykiety **jednego** obrazu, czyli tensor `(N, 5)`, a nie całą
    listę etykiet z batcha. Dla batcha wywołuj ją w pętli po obrazach.

    Obraz jest dzielony na siatkę `S x S`. Każdy samochód trafia do komórki, w
    której leży jego środek: kolumna `j = int(cx * S)`, wiersz `i = int(cy * S)`
    (oba ograniczone do `S - 1`, więc `cx = 1.0` nie wychodzi poza tensor).
    Pierwszy indeks tensora to wiersz (oś y), a drugi kolumna (oś x).

    Komórka może zawierać najwyżej jeden obiekt. Gdy środki dwóch samochodów
    wpadają do tej samej komórki, zostaje box o większym polu `w * h`, a drugi
    jest pomijany (przy dokładnie równych polach zostaje wcześniejszy, więc
    wynik może zależeć od kolejności boxów).

    Wektor komórki to `[obj, x, y, w, h, klasa]`:
        obj: `1` gdy w komórce jest obiekt, `0` gdy jej nie ma.
        x, y: położenie środka względem komórki (0-1):
            `x = cx * S - j`, `y = cy * S - i`.
        w, h: rozmiar względem całego obrazu (0-1), bez zmian.
        klasa: numer klasy (w v1 zawsze `0`).
    W pustych komórkach wszystkie wartości wynoszą `0`.

    Args:
        label: tensor `(N, 5)` z wierszami `[klasa, cx, cy, w, h]` w formacie
            `xywhn` (tak jak zwraca `load_label`); `N` może wynosić `0`.
        S: rozmiar siatki (liczba komórek w poziomie i w pionie).

    Returns:
        Tensor `float32` `(S, S, 6)`.
    """
    grid_cell = torch.zeros((S, S, 6), dtype=torch.float32)

    for box in label:
        cls, cx, cy, w, h = box
        j = min(int(cx * S), S-1)
        i = min(int(cy * S), S-1)

        if (grid_cell[i, j] == 0.).all() or (grid_cell[i, j][3] * grid_cell[i, j][4] < w*h):
            grid_cell[i, j, 0] = 1.
            grid_cell[i, j, 1] = cx * S - j
            grid_cell[i, j, 2] = cy * S - i
            grid_cell[i, j, 3] = w
            grid_cell[i, j, 4] = h
            grid_cell[i, j, 5] = cls

    return grid_cell


def encode_batch(labels, S):
    """Koduje etykiety całego batcha (`encode` w pętli po obrazach).

    Args:
        labels: lista `B` tensorów `(N_i, 5)`, tak jak zwraca `collate_fn`.
        S: rozmiar siatki.

    Returns:
        Tensor `(B, S, S, 6)`.
    """
    return torch.stack([encode(lab, S) for lab in labels])


def decode(target, conf):
    """Zamienia siatkę (target z `encode` albo predykcję modelu) na listę boxów.

    Działa odwrotnie do `encode`: dla każdej komórki z `obj >= conf` odtwarza
    środek w całym obrazie, `cx = (x + j) / S` i `cy = (y + i) / S`, gdzie `i`
    to wiersz, a `j` kolumna. `w`, `h` i klasa są przepisywane bez zmian.
    Boxy pominięte przy kolizji w `encode` nie wracają.

    Próg `conf` pozwala użyć tej samej funkcji dla targetu i dla predykcji.
    Target ma `obj` równe dokładnie `0` albo `1`, więc działa z dowolnym
    `conf` z przedziału `(0, 1]`. Predykcja ma `obj` ciągłe (po sigmoidzie),
    więc box jest brany tylko wtedy, gdy model jest wystarczająco pewny.

    Args:
        target: tensor `(S, S, 6)` z wierszami `[obj, x, y, w, h, klasa]`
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
                cls = target[i, j, 5]
                boxes.append(torch.tensor([cls, cx, cy, w, h]))

    if not boxes:
        return torch.zeros((0, 5))
    return torch.stack(boxes, dim=0)


def decode_batch(targets, conf):
    """Dekoduje siatki całego batcha (`decode` w pętli po obrazach).

    Args:
        targets: tensor `(B, S, S, 6)` (target albo predykcja modelu).
        conf: próg objectness, jak w `decode`.

    Returns:
        Lista `B` tensorów `(M_i, 5)` `[klasa, cx, cy, w, h]`. To lista, a nie
        jeden tensor, bo liczba boxów `M_i` różni się między obrazami.
    """
    return [decode(t, conf) for t in targets]
