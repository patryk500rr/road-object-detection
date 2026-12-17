"""Trening mini-YOLO: pętla train/val, mAP, wagi i wykresy jak w Ultralytics.

Uruchamiaj z katalogu głównego projektu:
    python -m src.mini_yolo.train --name exp --epochs 50

Wyniki trafiają do `<results_dir>/<name>/`:
    args.yaml            parametry runu
    results.csv          metryki z każdej epoki (zapisywane na bieżąco)
    results.png          wykresy wszystkich kolumn z results.csv (odświeżane co epokę)
    loss_per_epoch.png   strata train vs val
    labels.png           statystyki etykiet zbioru train
    train_batch{0,1,2}_labels.png   pierwsze obrazy treningowe z etykietami
    val_batch{0,1,2}_labels.png     te same obrazy val z etykietami (zielone)
    val_batch{0,1,2}_pred.png       te same obrazy val z predykcjami najlepszego modelu
    PR_curve.png, F1_curve.png, P_curve.png, R_curve.png   krzywe na zbiorze val (najlepszy model)
    confusion_matrix.png, confusion_matrix_normalized.png   macierz pomyłek (conf 0.25, IoU 0.5)
    weights/last.pt      wagi po ostatniej epoce
    weights/best.pt      wagi z najlepszą "fitness" (0.1 * mAP50 + 0.9 * mAP50-95)
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from src.mini_yolo.data import CarDataset, collate_fn, encode_batch, load_label
from src.mini_yolo.loss import yolo_loss
from src.mini_yolo.metrics import (confusion_counts, map_scores, match_detections, new_map_metric,
                                   pr_curves, update_map)
from src.mini_yolo.model import MiniYOLO
from src.mini_yolo.plots import (plot_confusion_matrix, plot_curve, plot_detections, plot_labels,
                                 plot_loss_epoch, plot_results)
from src.mini_yolo.predict import predict_batch

LOSS_KEYS = ("loss", "xy", "wh", "obj", "noobj")
BAR_WIDTH = 30


def parse_args():
    p = argparse.ArgumentParser(description="Trening mini-YOLO")
    p.add_argument("--name", default="exp", help="nazwa runu (przy istniejącej: name_2, name_3, ...)")
    p.add_argument("--data", default="data/yolo/data.yaml", help="ścieżka do data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--S", type=int, default=8, help="rozmiar siatki (= imgsz // 32)")
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--fraction", type=float, default=1.0, help="ułamek zbioru train i val (do szybkich testów)")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--results_dir", type=str, default="runs_mini_yolo")
    return p.parse_args()


def make_run_dir(base, name):
    """Tworzy base/name; jeśli istnieje, to base/name_2, base/name_3, ... (jak w Ultralytics)."""
    path = base / name
    n = 2
    while path.exists():
        path = base / f"{name}_{n}"
        n += 1
    path.mkdir(parents=True)
    return path


def make_dataset(args, subset):
    """`CarDataset` dla `subset`; przy `--fraction < 1` losowa (stała) podpróbka."""
    ds = CarDataset(args.data, subset, imgsz=args.imgsz)
    if args.fraction < 1.0:
        k = max(1, int(len(ds) * args.fraction))
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:k].tolist()
        ds = Subset(ds, idx)
    return ds


def save_checkpoint(path, model, epoch, args):
    torch.save({"model": model.state_dict(), "epoch": epoch, "S": args.S, "imgsz": args.imgsz}, path)


def dataset_labels(ds):
    """Etykiety wszystkich obrazów zbioru (lista tensorów `(N, 5)`), także dla `Subset`."""
    if isinstance(ds, Subset):
        return [load_label(ds.dataset.labels[i]) for i in ds.indices]
    return [load_label(p) for p in ds.labels]


def save_batches(model, dataset, path, name, args, n_batches=3, batch=16, with_preds=False, conf=0.25):
    """Zapisuje pierwsze `n_batches` batchy jako `<name>_batch{i}_labels.png` (i `_pred.png`).

    Te same obrazy (pierwsze w zbiorze) są rysowane za każdym razem, więc
    predykcje można porównywać między runami. Predykcje to detekcje z
    `score >= conf` po NMS.
    """
    for b in range(n_batches):
        idx = range(b * batch, min((b + 1) * batch, len(dataset)))
        if len(idx) == 0:
            break
        images, labels = collate_fn([dataset[i] for i in idx])
        plot_detections(images, labels, None, path / f"{name}_batch{b}_labels.png")
        if with_preds:
            preds = predict_batch(model, images, args.S, args.imgsz, args.device, conf=conf)
            plot_detections(images, [torch.zeros((0, 5))] * len(images), preds, path / f"{name}_batch{b}_pred.png")


def save_val_plots(model, loader, path, args):
    """Wykresy po treningu na najlepszym modelu: krzywe P/R/F1/PR i macierz pomyłek."""
    matches = match_detections(model, loader, args.S, args.imgsz, args.device)
    c = pr_curves(matches)
    best = c["best_conf"]
    i = int(round(best * (len(c["conf"]) - 1)))

    plot_curve(c["pr_recall"], c["pr_precision"], path / "PR_curve.png", "Recall", "Precision",
               f"car {c['ap50']:.3f} mAP@0.5")
    plot_curve(c["conf"], c["f1"], path / "F1_curve.png", "Confidence", "F1",
               f"car {c['best_f1']:.2f} at {best:.3f}", (best, c["f1"][i]))
    plot_curve(c["conf"], c["precision"], path / "P_curve.png", "Confidence", "Precision",
               f"car {c['precision'][i]:.2f} at {best:.3f}", (best, c["precision"][i]))
    plot_curve(c["conf"], c["recall"], path / "R_curve.png", "Confidence", "Recall",
               f"car {c['recall'][i]:.2f} at {best:.3f}", (best, c["recall"][i]))

    cm = confusion_counts(matches, conf=0.25)     # próg 0.25 jak w Ultralytics
    plot_confusion_matrix(cm, path / "confusion_matrix.png")
    plot_confusion_matrix(cm, path / "confusion_matrix_normalized.png", normalize=True)
    print(f"Najlepszy F1: {c['best_f1']:.3f} przy conf {best:.3f}, AP@0.5 (all-points): {c['ap50']:.4f}")


def train_one_epoch(model, loader, optimizer, args):
    """Jedna epoka treningu; zwraca średnie straty (słownik z kluczami `LOSS_KEYS`)."""
    model.train()
    sums = dict.fromkeys(LOSS_KEYS, 0.0)
    n = 0
    n_batches = len(loader)

    for i, (X, Y) in enumerate(loader):
        filled = (i + 1) * BAR_WIDTH // n_batches
        print(f"\r{'*' * filled + '-' * (BAR_WIDTH - filled)}   {i * args.batch}/{n_batches * args.batch}",
              end="", flush=True)

        optimizer.zero_grad()
        X = X.to(args.device)
        target = encode_batch(Y, S=args.S).to(args.device)

        loss, parts = yolo_loss(model(X), target, return_parts=True)
        loss.backward()
        optimizer.step()

        sums["loss"] += loss.item() * len(Y)
        for k, v in parts.items():
            sums[k] += v * len(Y)
        n += len(Y)

    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def validate(model, loader, args):
    """Walidacja: średnie straty i mAP/mAR (jeden przebieg po zbiorze val)."""
    model.eval()
    sums = dict.fromkeys(LOSS_KEYS, 0.0)
    n = 0
    metric = new_map_metric()

    for X, Y in loader:
        target = encode_batch(Y, S=args.S).to(args.device)
        pred = model(X.to(args.device))

        loss, parts = yolo_loss(pred, target, return_parts=True)
        sums["loss"] += loss.item() * len(Y)
        for k, v in parts.items():
            sums[k] += v * len(Y)
        n += len(Y)

        update_map(metric, pred, Y, args.S, args.imgsz)

    losses = {k: v / n for k, v in sums.items()}
    return losses, map_scores(metric)


def main():
    args = parse_args()
    # siatka wynika z architektury (5 warstw ze stride 2 => 32x mniejsza mapa)
    assert args.S == args.imgsz // 32, f"--S musi być równe imgsz // 32 = {args.imgsz // 32}"
    print(f"Using {args.device} device")

    ds_train, ds_val = make_dataset(args, "train"), make_dataset(args, "val")
    generator = torch.Generator().manual_seed(0)
    loader_train = DataLoader(ds_train, args.batch, shuffle=True, generator=generator,
                              collate_fn=collate_fn, drop_last=True)
    loader_val = DataLoader(ds_val, args.batch, collate_fn=collate_fn)
    print(f"train: {len(ds_train)} obrazów, val: {len(ds_val)} obrazów")

    model = MiniYOLO().to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    path = make_run_dir(Path(args.results_dir), args.name)
    (path / "weights").mkdir()
    results_path = path / "results.csv"
    print(f"Wyniki zapisywane w: {path}")
    with open(path / "args.yaml", "w") as f:
        yaml.safe_dump(vars(args), f, sort_keys=False)
    plot_labels(dataset_labels(ds_train), path / "labels.png", S=args.S)
    save_batches(model, ds_train, path, "train", args)

    cols = (["epoch", "time"]
            + [f"{'loss' if k == 'loss' else 'loss_' + k}_train" for k in LOSS_KEYS]
            + [f"{'loss' if k == 'loss' else 'loss_' + k}_val" for k in LOSS_KEYS]
            + ["map50", "map", "mar100", "lr"])
    pd.DataFrame(columns=cols).to_csv(results_path, index=False)

    best_fitness = -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train = train_one_epoch(model, loader_train, optimizer, args)
            val, scores = validate(model, loader_val, args)
            t = time.perf_counter() - t0

            row = {"epoch": epoch, "time": round(t, 3)}
            for k in LOSS_KEYS:
                name = "loss" if k == "loss" else f"loss_{k}"
                row[f"{name}_train"] = round(train[k], 5)
                row[f"{name}_val"] = round(val[k], 5)
            row.update({k: round(v, 5) for k, v in scores.items()})
            row["lr"] = optimizer.param_groups[0]["lr"]
            # columns=cols wymusza tę samą kolejność kolumn co w nagłówku
            pd.DataFrame([row], columns=cols).to_csv(results_path, mode="a", header=False, index=False)

            save_checkpoint(path / "weights" / "last.pt", model, epoch, args)
            fitness = 0.1 * scores["map50"] + 0.9 * scores["map"]
            if fitness > best_fitness:
                best_fitness = fitness
                save_checkpoint(path / "weights" / "best.pt", model, epoch, args)

            plot_results(results_path)      # results.png odświeżane co epokę, jak w Ultralytics
            print(f"\r\033[Kepoch {epoch}/{args.epochs}   loss train: {train['loss']:.4f}   "
                  f"loss val: {val['loss']:.4f}   mAP50: {scores['map50']:.4f}   "
                  f"mAP50-95: {scores['map']:.4f}   time: {t:.1f}s")
    except KeyboardInterrupt:
        print("\nPrzerwano ręcznie, zapisuję wyniki z dotychczasowych epok.")

    if (path / "weights" / "best.pt").exists():
        model.load_state_dict(torch.load(path / "weights" / "best.pt", map_location=args.device)["model"])
        save_batches(model, ds_val, path, "val", args, with_preds=True)
        save_val_plots(model, loader_val, path, args)
    if len(pd.read_csv(results_path)) > 0:
        plot_results(results_path)
        plot_loss_epoch(results_path)
    print(f"Gotowe. Wyniki: {path}")

    return pd.read_csv(results_path)


if __name__ == "__main__":
    main()
