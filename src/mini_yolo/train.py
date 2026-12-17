"""Trening mini-YOLO: pętla train/val, mAP, wagi i wykresy jak w Ultralytics.

Uruchamiaj z katalogu głównego projektu:
    python -m src.mini_yolo.train --name exp --epochs 50

Wyniki trafiają do `<results_dir>/<name>/`:
    args.yaml            parametry runu
    results.csv          metryki z każdej epoki (zapisywane na bieżąco)
    results.png          wykresy wszystkich kolumn z results.csv (surowe + wygładzone)
    loss_per_epoch.png   strata train vs val
    train_batch0.png     pierwsze obrazy treningowe z etykietami
    val_pred.png         obrazy walidacyjne: etykiety (zielone) i predykcje najlepszego modelu (czerwone)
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

from src.mini_yolo.data import CarDataset, collate_fn, encode_batch
from src.mini_yolo.loss import yolo_loss
from src.mini_yolo.metrics import map_scores, new_map_metric, update_map
from src.mini_yolo.model import MiniYOLO
from src.mini_yolo.plots import plot_detections, plot_loss_epoch, plot_results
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


def save_preview(model, dataset, path, args, n=8, with_preds=True):
    """Zapisuje obrazy z etykietami (i opcjonalnie predykcjami modelu) do `path`."""
    images, labels = collate_fn([dataset[i] for i in range(min(n, len(dataset)))])
    preds = predict_batch(model, images, args.S, args.imgsz, args.device) if with_preds else None
    plot_detections(images, labels, preds, path)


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
    save_preview(model, ds_train, path / "train_batch0.png", args, with_preds=False)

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

            print(f"\r\033[Kepoch {epoch}/{args.epochs}   loss train: {train['loss']:.4f}   "
                  f"loss val: {val['loss']:.4f}   mAP50: {scores['map50']:.4f}   "
                  f"mAP50-95: {scores['map']:.4f}   time: {t:.1f}s")
    except KeyboardInterrupt:
        print("\nPrzerwano ręcznie, zapisuję wyniki z dotychczasowych epok.")

    if (path / "weights" / "best.pt").exists():
        model.load_state_dict(torch.load(path / "weights" / "best.pt", map_location=args.device)["model"])
        save_preview(model, ds_val, path / "val_pred.png", args)
    if len(pd.read_csv(results_path)) > 0:
        plot_results(results_path)
        plot_loss_epoch(results_path)
    print(f"Gotowe. Wyniki: {path}")

    return pd.read_csv(results_path)


if __name__ == "__main__":
    main()
