"""Wykresy mini-YOLO: krzywe z treningu (jak w Ultralytics) i podgląd detekcji."""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from src.mini_yolo.boxes import xywhn_to_xyxy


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


def plot_loss_epoch(df_path):
    """Rysuje `loss_per_epoch.png`: strata train vs val (całkowita, xy, wh).

    Args:
        df_path: ścieżka do `results.csv`; wykres trafia do tego samego katalogu.
    """
    df_path = Path(df_path)
    df = pd.read_csv(df_path)
    X = df["epoch"]

    fig, axs = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")

    panels = [("Total Loss", "loss"), ("XY Loss", "loss_xy"), ("WH Loss", "loss_wh")]
    for ax, (title, col) in zip(axs, panels):
        ax.set_title(title)
        ax.plot(X, df[f"{col}_train"], label="train")
        ax.plot(X, df[f"{col}_val"], label="val")

    for ax in axs:
        if len(X) <= 10:
            ax.set_xticks(X)
        elif len(X) <= 30:
            ax.set_xticks(np.concatenate([[1], np.arange(5, max(X) + 1, 5)]))
        else:
            ax.set_xticks(np.concatenate([[1], np.arange(10, max(X) + 1, 10)]))
        ax.grid(alpha=0.3)
        if len(X) > 1:
            ax.set_xlim(min(X), max(X))

    handles, labels = axs[0].get_legend_handles_labels()
    fig.suptitle("Loss per epoch", fontsize=15)
    fig.legend(handles, labels, loc="outside right upper")
    fig.supxlabel("Epoch")
    fig.supylabel("Loss")
    fig.savefig(df_path.parent / "loss_per_epoch.png", dpi=150)
    plt.close(fig)


# (kolumna w results.csv, tytuł) w układzie 3 wierszy x 5 kolumn
RESULTS_PANELS = [
    ("loss_train", "train/loss"), ("loss_xy_train", "train/xy_loss"), ("loss_wh_train", "train/wh_loss"),
    ("loss_obj_train", "train/obj_loss"), ("loss_noobj_train", "train/noobj_loss"),
    ("loss_val", "val/loss"), ("loss_xy_val", "val/xy_loss"), ("loss_wh_val", "val/wh_loss"),
    ("loss_obj_val", "val/obj_loss"), ("loss_noobj_val", "val/noobj_loss"),
    ("map50", "metrics/mAP50"), ("map", "metrics/mAP50-95"), ("mar100", "metrics/mAR100"),
    ("lr", "lr"), ("time", "time [s]"),
]


def plot_results(csv_path):
    """Rysuje `results.png` jak w Ultralytics: wszystkie kolumny z `results.csv`.

    Każdy panel pokazuje surową krzywą (punkty) i wygładzoną (kropkowana).

    Args:
        csv_path: ścieżka do `results.csv`; wykres trafia do tego samego katalogu.
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    x = df["epoch"]

    fig, axs = plt.subplots(3, 5, figsize=(20, 10), layout="constrained")
    for ax, (col, title) in zip(axs.ravel(), RESULTS_PANELS):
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


def _draw_boxes(ax, boxes, color, scores=None):
    """Rysuje boxy `xyxy` (piksele) na osi; opcjonalnie podpisuje je score."""
    for k, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor=color, linewidth=1.5))
        if scores is not None:
            ax.text(x1, y1, f"{scores[k]:.2f}", color="white", fontsize=7,
                    bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor="none"))


def plot_detections(images, gts, preds=None, path="detections.png", ncols=4):
    """Rysuje siatkę obrazów z prawdą (zielone) i opcjonalnie predykcją (czerwone).

    Args:
        images: tensor `(B, 3, H, W)`, RGB, 0-1 (kwadratowe obrazy).
        gts: lista `B` tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn).
        preds: lista `B` słowników z `predict_batch` (boxy `xyxy` w pikselach
            i `scores`) albo `None`, wtedy rysowane są tylko etykiety.
        path: plik wyjściowy.
        ncols: liczba kolumn w siatce.
    """
    n = len(images)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    size = images.shape[-1]

    fig, axs = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows),
                            squeeze=False, layout="constrained")
    for ax in axs.ravel():
        ax.axis("off")

    for k, ax in enumerate(axs.ravel()[:n]):
        ax.imshow(images[k].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        _draw_boxes(ax, xywhn_to_xyxy(gts[k][:, 1:5]) * size, "lime")
        if preds is not None:
            _draw_boxes(ax, preds[k]["boxes"], "red", preds[k]["scores"])

    handles = []
    if any(len(g) for g in gts):
        handles.append(patches.Patch(edgecolor="lime", fill=False, label="label"))
    if preds is not None:
        handles.append(patches.Patch(edgecolor="red", fill=False, label="pred"))
    fig.legend(handles=handles, loc="outside right upper")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_labels(labels, path, S=8):
    """Rysuje `labels.png`: statystyki etykiet zbioru (jak `labels.jpg` w Ultralytics).

    Panele: liczba instancji klasy, liczba samochodów na obraz, zajętość komórek
    siatki `S x S` (pokazuje, gdzie leżą środki boxów), kształty boxów
    (wyśrodkowane), położenie środków `x, y` i rozmiary `w, h`.

    Args:
        labels: lista tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn), po jednym na obraz.
        path: plik wyjściowy.
        S: rozmiar siatki do panelu zajętości komórek.
    """
    boxes = np.concatenate([lab.numpy() for lab in labels]) if labels else np.zeros((0, 5))
    per_image = [len(lab) for lab in labels]
    cx, cy, w, h = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]

    fig, axs = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")

    axs[0, 0].bar(["car"], [len(boxes)], color="C0")
    axs[0, 0].set_title("instances")

    axs[0, 1].hist(per_image, bins=range(0, max(per_image, default=1) + 2), color="C0", rwidth=0.9)
    axs[0, 1].set_title("cars per image")
    axs[0, 1].set_xlabel("cars")

    occ = axs[0, 2].hist2d(cx, cy, bins=S, range=[[0, 1], [0, 1]], cmap="viridis")
    axs[0, 2].invert_yaxis()
    axs[0, 2].set_title(f"box centers per {S}x{S} grid cell")
    fig.colorbar(occ[3], ax=axs[0, 2])

    sample = boxes[np.random.default_rng(0).permutation(len(boxes))[:1000]]
    for _, _, _, bw, bh in sample:
        axs[1, 0].add_patch(patches.Rectangle((0.5 - bw / 2, 0.5 - bh / 2), bw, bh,
                                              fill=False, edgecolor="C0", alpha=0.05))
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

    fig.suptitle(f"Labels: {len(labels)} images, {len(boxes)} cars", fontsize=15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_curve(x, y, path, xlabel, ylabel, label, best=None):
    """Rysuje pojedynczą krzywą (np. `PR_curve.png`) w stylu Ultralytics.

    Args:
        x, y: dane krzywej.
        path: plik wyjściowy.
        xlabel, ylabel: podpisy osi.
        label: podpis w legendzie (np. `"car 0.512"`).
        best: opcjonalnie `(x, y)` punktu do zaznaczenia (np. najlepszy F1).
    """
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.plot(x, y, linewidth=3, color="blue", label=label)
    if best is not None:
        ax.plot(*best, marker="o", color="red", markersize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    ax.set_title(f"{ylabel}-{xlabel} Curve")
    fig.savefig(path, dpi=250)
    plt.close(fig)


def plot_confusion_matrix(cm, path, normalize=False, names=("car", "background")):
    """Rysuje macierz pomyłek (jak `confusion_matrix.png` w Ultralytics).

    Args:
        cm: macierz `2 x 2` z `confusion_counts`: wiersze to predykcja, kolumny to prawda.
        path: plik wyjściowy.
        normalize: gdy `True`, każda kolumna (prawda) jest dzielona przez swoją
            sumę, więc wartości to ułamki.
        names: nazwy klasy i tła.
    """
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(0, keepdims=True), 1e-9)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(2), names)
    ax.set_yticks(range(2), names)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    for i in range(2):
        for j in range(2):
            txt = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion Matrix" + (" Normalized" if normalize else ""))
    fig.savefig(path, dpi=250)
    plt.close(fig)
