"""Wykresy mini-YOLO: krzywe z treningu (jak w Ultralytics) i podgląd detekcji.

Wykresy dotyczące klas (`labels.png`, krzywe PR/F1/P/R, macierz pomyłek,
podgląd detekcji, `per_class.png`) rysują każdą klasę osobnym kolorem i podpisują
ją nazwą z listy `names`. Dla jednej klasy wyglądają jak dotychczas.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from src.mini_yolo.boxes import xywhn_to_xyxy


def class_color(c):
    """Kolor klasy `c` (`tab10` dla pierwszych 10 klas, potem `tab20`)."""
    return plt.get_cmap("tab10")(c % 10) if c < 10 else plt.get_cmap("tab20")(c % 20)


def _name(names, c):
    """Nazwa klasy `c` z listy `names` (albo sam numer, gdy listy brak)."""
    return names[c] if names is not None and 0 <= c < len(names) else str(c)


def smooth(y, f=0.1):
    """Wygładza krzywą średnią kroczącą (długość wyniku = długość `y`).

    Okno ma nieparzystą długość ok. `f * len(y)`, a brzegi są dopełnione
    pierwszą i ostatnią wartością. Dla bardzo krótkich serii okno wynosi 1, czyli
    krzywa się nie zmienia.
    """
    y = np.asarray(y, dtype=float)
    nf = round(len(y) * f * 2) // 2 * 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]))
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def _set_epoch_ticks(ax, X):
    if len(X) <= 10:
        ax.set_xticks(X)
    elif len(X) <= 30:
        ax.set_xticks(np.concatenate([[1], np.arange(5, max(X) + 1, 5)]))
    else:
        ax.set_xticks(np.concatenate([[1], np.arange(10, max(X) + 1, 10)]))
    ax.grid(alpha=0.3)
    if len(X) > 1:
        ax.set_xlim(min(X), max(X))


def plot_loss_epoch(df_path):
    """Rysuje `loss_per_epoch.png`: strata train vs val (całkowita i każdy składnik).

    Panele: całkowita, xy (dla strat IoU cały człon boxu), wh, obj, noobj oraz
    cls (tylko gdy w `results.csv` są te kolumny).

    Args:
        df_path: ścieżka do `results.csv`; wykres trafia do tego samego katalogu.
    """
    df_path = Path(df_path)
    df = pd.read_csv(df_path)
    X = df["epoch"]

    all_panels = [("Total Loss", "loss"), ("XY / Box Loss", "loss_xy"), ("WH Loss", "loss_wh"),
                  ("Obj Loss", "loss_obj"), ("NoObj Loss", "loss_noobj"), ("Cls Loss", "loss_cls")]
    panels = [(t, c) for t, c in all_panels if f"{c}_train" in df.columns]
    ncols = 3
    nrows = math.ceil(len(panels) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows), layout="constrained", squeeze=False)

    for ax, (title, col) in zip(axs.ravel(), panels):
        ax.set_title(title)
        ax.plot(X, df[f"{col}_train"], label="train")
        ax.plot(X, df[f"{col}_val"], label="val")
        _set_epoch_ticks(ax, X)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.suptitle("Loss per epoch", fontsize=15)
    fig.legend(handles, labels, loc="outside right upper")
    fig.supxlabel("Epoch")
    fig.supylabel("Loss")
    fig.savefig(df_path.parent / "loss_per_epoch.png", dpi=150)
    plt.close(fig)


# (kolumna w results.csv, tytuł); rysowane są tylko kolumny obecne w pliku
RESULTS_PANELS = [
    ("loss_train", "train/loss"), ("loss_xy_train", "train/xy_loss"), ("loss_wh_train", "train/wh_loss"),
    ("loss_obj_train", "train/obj_loss"), ("loss_noobj_train", "train/noobj_loss"), ("loss_cls_train", "train/cls_loss"),
    ("loss_val", "val/loss"), ("loss_xy_val", "val/xy_loss"), ("loss_wh_val", "val/wh_loss"),
    ("loss_obj_val", "val/obj_loss"), ("loss_noobj_val", "val/noobj_loss"), ("loss_cls_val", "val/cls_loss"),
    ("map50", "metrics/mAP50"), ("map", "metrics/mAP50-95"), ("mar100", "metrics/mAR100"),
    ("lr", "lr"), ("time", "time [s]"),
]


def plot_results(csv_path):
    """Rysuje `results.png` jak w Ultralytics: wszystkie kolumny z `results.csv`.

    Każdy panel pokazuje surową krzywą (punkty) i wygładzoną (kropkowana).
    Kolumn, których nie ma w pliku (np. `loss_cls_*` w starszych runach), nie rysuje.

    Args:
        csv_path: ścieżka do `results.csv`; wykres trafia do tego samego katalogu.
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    x = df["epoch"]
    panels = [(c, t) for c, t in RESULTS_PANELS if c in df.columns]
    ncols = 5
    nrows = math.ceil(len(panels) / ncols)

    fig, axs = plt.subplots(nrows, ncols, figsize=(20, 3.4 * nrows), layout="constrained", squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (col, title) in zip(axs.ravel(), panels):
        ax.axis("on")
        y = df[col].to_numpy()
        ax.plot(x, y, marker=".", color="C0", label="results")
        if len(y) > 1:
            ax.plot(x, smooth(y), color="C1", linestyle=":", linewidth=2, label="smooth")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper")
    fig.suptitle(f"Results: {csv_path.parent.name}", fontsize=15)
    fig.supxlabel("Epoch")
    fig.savefig(csv_path.parent / "results.png", dpi=120)
    plt.close(fig)


def _draw_boxes(ax, boxes, classes, names, scores=None, linestyle="-"):
    """Rysuje boxy `xyxy` (piksele) na osi, kolor według klasy, z podpisem klasy (i score)."""
    for k, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
        c = int(classes[k])
        color = class_color(c)
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                                       linewidth=1.5, linestyle=linestyle))
        text = _name(names, c) if scores is None else f"{_name(names, c)} {scores[k]:.2f}"
        ax.text(x1, y1, text, color="white", fontsize=6,
                bbox=dict(facecolor=color, alpha=0.8, pad=1, edgecolor="none"))


def plot_detections(images, gts, preds=None, path="detections.png", ncols=4, names=None):
    """Rysuje siatkę obrazów z etykietami i opcjonalnie predykcjami, kolor = klasa.

    Boxy są kolorowane według klasy i podpisane jej nazwą (predykcje dodatkowo
    score). Gdy rysowane są jedne i drugie, etykiety mają linię przerywaną, a
    predykcje ciągłą.

    Args:
        images: tensor `(B, 3, H, W)`, RGB, 0-1 (kwadratowe obrazy).
        gts: lista `B` tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn).
        preds: lista `B` słowników z `predict_batch` (boxy `xyxy` w pikselach,
            `scores`, `labels`) albo `None`, wtedy rysowane są tylko etykiety.
        path: plik wyjściowy.
        ncols: liczba kolumn w siatce.
        names: lista nazw klas (do podpisów i legendy).
    """
    n = len(images)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    size = images.shape[-1]
    both = preds is not None and any(len(g) for g in gts)

    fig, axs = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows),
                            squeeze=False, layout="constrained")
    for ax in axs.ravel():
        ax.axis("off")

    seen = set()
    for k, ax in enumerate(axs.ravel()[:n]):
        ax.imshow(images[k].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        if len(gts[k]):
            _draw_boxes(ax, xywhn_to_xyxy(gts[k][:, 1:5]) * size, gts[k][:, 0], names,
                        linestyle="--" if both else "-")
            seen.update(gts[k][:, 0].long().tolist())
        if preds is not None and len(preds[k]["boxes"]):
            _draw_boxes(ax, preds[k]["boxes"], preds[k]["labels"], names, preds[k]["scores"])
            seen.update(preds[k]["labels"].long().tolist())

    handles = [patches.Patch(facecolor=class_color(c), label=_name(names, c)) for c in sorted(seen)]
    if handles:
        fig.legend(handles=handles, loc="outside right upper", fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def grid_loss_fraction(labels, S):
    """Odsetek boxów, które tracimy przez kolizje w siatce `S x S` (jeden obiekt na komórkę).

    Dla każdego obrazu liczy, ile boxów ma środek w już zajętej komórce (taki
    box nie trafi do targetu z `encode`).

    Args:
        labels: lista tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn).
        S: rozmiar siatki.

    Returns:
        Liczba z przedziału `[0, 1]`; `0` dla pustej listy.
    """
    total = lost = 0
    for lab in labels:
        if len(lab) == 0:
            continue
        j = (lab[:, 1] * S).long().clamp(max=S - 1)
        i = (lab[:, 2] * S).long().clamp(max=S - 1)
        total += len(lab)
        lost += len(lab) - len(set((i * S + j).tolist()))
    return lost / total if total else 0.0


def plot_labels(labels, path, S=8, names=None):
    """Rysuje `labels.png`: statystyki etykiet zbioru (jak `labels.jpg` w Ultralytics).

    Panele: liczba instancji każdej klasy, liczba obiektów na obraz, zajętość
    komórek siatki `S x S` (pokazuje, gdzie leżą środki boxów), kształty boxów
    (wyśrodkowane, kolor = klasa), położenie środków `x, y` i rozmiary `w, h`.
    W tytule jest też odsetek boxów traconych przez kolizje w siatce.

    Args:
        labels: lista tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn), po jednym na obraz.
        path: plik wyjściowy.
        S: rozmiar siatki do panelu zajętości komórek.
        names: lista nazw klas; `None` = jedna klasa `car`.
    """
    names = names or ["car"]
    boxes = np.concatenate([lab.numpy() for lab in labels]) if labels else np.zeros((0, 5))
    per_image = [len(lab) for lab in labels]
    cls, cx, cy, w, h = boxes[:, 0].astype(int), boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]

    fig, axs = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")

    counts = np.bincount(cls, minlength=len(names))[:len(names)]
    bars = axs[0, 0].bar(range(len(names)), counts, color=[class_color(c) for c in range(len(names))])
    axs[0, 0].set_xticks(range(len(names)), names, rotation=45, ha="right")
    axs[0, 0].bar_label(bars, fontsize=8)
    axs[0, 0].set_title("instances")

    axs[0, 1].hist(per_image, bins=range(0, max(per_image, default=1) + 2), color="C0", rwidth=0.9)
    axs[0, 1].set_title("objects per image")
    axs[0, 1].set_xlabel("objects")

    occ = axs[0, 2].hist2d(cx, cy, bins=S, range=[[0, 1], [0, 1]], cmap="viridis")
    axs[0, 2].invert_yaxis()
    axs[0, 2].set_title(f"box centers per {S}x{S} grid cell")
    fig.colorbar(occ[3], ax=axs[0, 2])

    order = np.random.default_rng(0).permutation(len(boxes))[:1000]
    for c, bw, bh in zip(cls[order], w[order], h[order]):
        axs[1, 0].add_patch(patches.Rectangle((0.5 - bw / 2, 0.5 - bh / 2), bw, bh,
                                              fill=False, edgecolor=class_color(int(c)), alpha=0.15))
    axs[1, 0].set_xlim(0, 1)
    axs[1, 0].set_ylim(1, 0)
    axs[1, 0].set_title("box shapes (centered, up to 1000)")

    xy = axs[1, 1].hist2d(cx, cy, bins=50, range=[[0, 1], [0, 1]], cmap="viridis")
    axs[1, 1].invert_yaxis()
    axs[1, 1].set_title("x, y (centers)")
    axs[1, 1].set_xlabel("x")
    axs[1, 1].set_ylabel("y")

    wh = axs[1, 2].hist2d(w, h, bins=50, range=[[0, 1], [0, 1]], cmap="viridis")
    axs[1, 2].set_title("width, height")
    axs[1, 2].set_xlabel("w")
    axs[1, 2].set_ylabel("h")

    lost = grid_loss_fraction(labels, S)
    fig.suptitle(f"Labels: {len(labels)} images, {len(boxes)} objects, "
                 f"{lost:.0%} of boxes lost to {S}x{S} grid collisions", fontsize=15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_curves(path, xlabel, ylabel, per_class, mean, best=None):
    """Rysuje krzywe per klasa i uśrednioną (np. `PR_curve.png`) w stylu Ultralytics.

    Klasy są cienkimi liniami z nazwą w legendzie, a średnia po klasach grubą
    niebieską linią.

    Args:
        path: plik wyjściowy.
        xlabel, ylabel: podpisy osi.
        per_class: lista krotek `(x, y, podpis, numer_klasy)`, po jednej na klasę.
        mean: krotka `(x, y, podpis)` krzywej uśrednionej.
        best: opcjonalnie `(x, y)` punktu do zaznaczenia na krzywej uśrednionej
            (np. najlepszy F1).
    """
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for x, y, label, c in per_class:
        ax.plot(x, y, linewidth=1, color=class_color(c), label=label)
    ax.plot(mean[0], mean[1], linewidth=3, color="blue", label=mean[2])
    if best is not None:
        ax.plot(*best, marker="o", color="red", markersize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.set_title(f"{ylabel}-{xlabel} Curve")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(cm, path, names, normalize=False):
    """Rysuje macierz pomyłek (jak `confusion_matrix.png` w Ultralytics).

    Args:
        cm: macierz `(C + 1) x (C + 1)` z `confusion_matrix`: wiersze to
            predykcja, kolumny to prawda, ostatni wiersz i kolumna to tło.
        path: plik wyjściowy.
        names: lista `C` nazw klas (do etykiet dodawane jest `background`).
        normalize: gdy `True`, każda kolumna (prawda) jest dzielona przez swoją
            sumę, więc wartości to ułamki.
    """
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(0, keepdims=True), 1e-9)
    labels = list(names) + ["background"]
    n = len(labels)

    size = max(6, 0.7 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.85), layout="constrained")
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    for i in range(n):
        for j in range(n):
            if cm[i, j] < (0.005 if normalize else 0.5):
                continue
            txt = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8 if n > 4 else 10,
                    color="white" if cm[i, j] > np.nanmax(cm) / 2 else "black")
    ax.set_title("Confusion Matrix" + (" Normalized" if normalize else ""))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class(df, path):
    """Rysuje `per_class.png`: słupki AP50 i AP50-95 każdej klasy.

    Args:
        df: tabela z `per_class_report` (kolumny `class`, `instances`, `AP50`,
            `AP50-95`; ostatni wiersz `all` jest rysowany jako średnia).
        path: plik wyjściowy.
    """
    n = len(df)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * n + 2), 5), layout="constrained")
    ax.bar(x - 0.2, df["AP50"].fillna(0), width=0.4, label="AP50", color="C0")
    ax.bar(x + 0.2, df["AP50-95"].fillna(0), width=0.4, label="AP50-95", color="C1")
    ax.set_xticks(x, [f"{c}\n({n_})" for c, n_ in zip(df["class"], df["instances"])], fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.set_title("AP per class (in brackets: instances in val)")
    fig.savefig(path, dpi=150)
    plt.close(fig)
