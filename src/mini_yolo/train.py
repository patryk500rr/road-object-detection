"""Trening mini-YOLO (jedna klasa albo wiele): pętla train/val, mAP, wagi i wykresy jak w Ultralytics.

Uruchamiaj z katalogu głównego projektu:
    python -m src.mini_yolo.train --name exp --epochs 50                 # jedna klasa (car)
    python -m src.mini_yolo.train --name exp --epochs 50 --multiclass    # wszystkie klasy z data.yaml

Wyniki trafiają do `<results_dir>/<name>/`:
    args.yaml            parametry runu
    results.csv          straty (loss, xy, wh, obj, noobj, cls), mAP50, mAP50-95, mAR100 i lr z każdej epoki
                         (zapisywane na bieżąco; podgląd na żywo: notebooks/03_watchdog.ipynb)
    results.png          wykresy wszystkich kolumn z results.csv (odświeżane co epokę)
    loss_per_epoch.png   strata train vs val
    labels.png           statystyki etykiet zbioru train
    train_batch{0,1,2}_labels.png   pierwsze obrazy treningowe z etykietami
    val_batch{0,1,2}_labels.png     te same obrazy val z etykietami (zielone)
    val_batch{0,1,2}_pred.png       te same obrazy val z predykcjami najlepszego modelu
    PR_curve.png, F1_curve.png, P_curve.png, R_curve.png   krzywe per klasa i uśrednione (val, najlepszy model)
    confusion_matrix.png, confusion_matrix_normalized.png   macierz pomyłek klas + tło (conf 0.25, IoU 0.5)
    per_class.csv, per_class.png   instancje, P, R, AP50 i AP50-95 każdej klasy (val, najlepszy model)
    weights/last.pt      wagi po ostatniej epoce (z `S`, `imgsz`, `num_classes`, `names`)
    weights/best.pt      wagi z najlepszą "fitness" (0.1 * mAP50 + 0.9 * mAP50-95)
"""
import argparse
import functools
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from src.mini_yolo.data import YoloDataset, collate_fn, encode_batch, load_label, load_names
from src.mini_yolo.loss import iou_loss, v1_loss
from src.mini_yolo.metrics import (class_curves, confusion_matrix, evaluate_map_per_class, map_scores,
                                   match_detections, new_map_metric, per_class_report, update_map)
from src.mini_yolo.model import MiniYOLO, MiniYOLOResNet18_S16
from src.mini_yolo.plots import (plot_confusion_matrix, plot_curves, plot_detections, plot_labels,
                                 plot_loss_epoch, plot_per_class, plot_results)
from src.mini_yolo.predict import predict_batch

# model -> (klasa, stride backbone'u); siatka musi spełniać S = imgsz // stride
MODELS = {
    "mini": (MiniYOLO, 32),
    "resnet18_s16": (MiniYOLOResNet18_S16, 16),
}
LOSS_KEYS = ("loss", "xy", "wh", "obj", "noobj", "cls")
BAR_WIDTH = 30


def parse_args():
    """Parsuje argumenty linii poleceń treningu (`python -m src.mini_yolo.train --help`)."""
    p = argparse.ArgumentParser(description="Trening mini-YOLO")
    p.add_argument("--name", default="exp", help="nazwa runu (przy istniejącej: name_2, name_3, ...)")
    p.add_argument("--data", default="data/yolo/data.yaml", help="ścieżka do data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01, help="weight decay w AdamW")
    p.add_argument("--loss", choices=["v1", "complete", "generalized"], default="v1",
                   help="strata: v1 (MSE jak w YOLO v1) albo iou_loss typu complete / generalized (CIoU / GIoU)")
    p.add_argument("--model", choices=list(MODELS), default="mini",
                   help="architektura: mini (własny backbone, stride 32) albo "
                        "resnet18_s16 (ResNet18 + neck z layer3, stride 16)")
    p.add_argument("--head_decoupled", action="store_true",
                   help="osobne gałęzie obj / box / cls w głowie (tylko dla --model resnet18_s16)")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout2d przed głową (0 = wyłączony)")
    p.add_argument("--augment", action="store_true", help="augmentacje zbioru train (flip, kolory, skala/przesunięcie)")
    p.add_argument("--workers", type=int, default=4, help="procesy DataLoadera")
    p.add_argument("--S", type=int, default=8, help="rozmiar siatki (= imgsz // stride modelu: 32 dla mini, 16 dla resnet18_s16)")
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--fraction", type=float, default=1.0, help="ułamek zbioru train i val (do szybkich testów)")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--results_dir", type=str, default="runs_mini_yolo")
    p.add_argument("--multiclass", action="store_true",
                   help="trenuj na wszystkich klasach z `names` w data.yaml (domyślnie tylko car jako klasa 0)")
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
    """`YoloDataset` dla `subset`; przy `--fraction < 1` losowa (stała) podpróbka.

    Augmentacje (`--augment`) dotyczą tylko zbioru train. Bez `--multiclass`
    zbiór ma tylko samochody (klasa 0), z nim wszystkie klasy.
    """
    ds = YoloDataset(args.data, subset, imgsz=args.imgsz, augment=args.augment and subset == "train",
                     car_only=not args.multiclass)
    if args.fraction < 1.0:
        k = max(1, int(len(ds) * args.fraction))
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:k].tolist()
        ds = Subset(ds, idx)
    return ds


def save_checkpoint(path, model, epoch, args):
    """Zapisuje checkpoint: wagi modelu, numer epoki oraz `S`, `imgsz`, `num_classes`, `names`,
    `arch` (nazwa architektury) i `head_decoupled` (żeby model dało się odtworzyć bez znajomości
    argumentów treningu)."""
    torch.save({"model": model.state_dict(), "epoch": epoch, "S": args.S, "imgsz": args.imgsz,
                "num_classes": args.num_classes, "names": args.names, "arch": args.model,
                "head_decoupled": args.head_decoupled}, path)


def dataset_labels(ds, args):
    """Etykiety wszystkich obrazów zbioru (lista tensorów `(N, 5)`), także dla `Subset`.

    Args:
        ds: `YoloDataset` albo `Subset` z niego.
        args: argumenty treningu (`args.multiclass` wybiera tryb etykiet).
    """
    car_only = not args.multiclass
    if isinstance(ds, Subset):
        return [load_label(ds.dataset.labels[i], car_only=car_only) for i in ds.indices]
    return [load_label(p, car_only=car_only) for p in ds.labels]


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
        plot_detections(images, labels, None, path / f"{name}_batch{b}_labels.png", names=args.names)
        if with_preds:
            preds = predict_batch(model, images, args.S, args.imgsz, args.device, conf=conf)
            plot_detections(images, [torch.zeros((0, 5))] * len(images), preds,
                            path / f"{name}_batch{b}_pred.png", names=args.names)


def save_val_plots(model, loader, path, args):
    """Wykresy i tabela po treningu na najlepszym modelu (zbiór val), per klasa.

    Zapisuje krzywe PR/F1/P/R (każda klasa osobną linią plus średnia po klasach
    grubą niebieską), macierz pomyłek klas z tłem (zwykłą i znormalizowaną),
    `per_class.csv` (instancje, P, R, AP50, AP50-95 każdej klasy) i `per_class.png`.
    Tabelę wypisuje też na ekran.
    """
    names, C = args.names, args.num_classes
    matches = match_detections(model, loader, args.S, args.imgsz, args.device, num_classes=C)
    curves = class_curves(matches)
    mean = curves["all"]
    best = mean["best_conf"]
    i = int(round(best * (len(mean["conf"]) - 1)))
    per = curves["per_class"]

    def lines(xkey, ykey, label_fn):
        return [(c["conf"] if xkey == "conf" else c["pr_recall"], c[ykey], f"{names[k]} {label_fn(c)}", k)
                for k, c in per.items()]

    plot_curves(path / "PR_curve.png", "Recall", "Precision",
                lines("pr", "pr_precision", lambda c: f"{c['ap50']:.3f}"),
                (mean["pr_recall"], mean["pr_precision"], f"all classes {mean['ap50']:.3f} mAP@0.5"))
    plot_curves(path / "F1_curve.png", "Confidence", "F1",
                lines("conf", "f1", lambda c: f"{c['best_f1']:.2f}"),
                (mean["conf"], mean["f1"], f"all classes {mean['best_f1']:.2f} at {best:.3f}"),
                (best, mean["f1"][i]))
    plot_curves(path / "P_curve.png", "Confidence", "Precision",
                lines("conf", "precision", lambda c: f"{c['precision'][i]:.2f}"),
                (mean["conf"], mean["precision"], f"all classes {mean['precision'][i]:.2f} at {best:.3f}"),
                (best, mean["precision"][i]))
    plot_curves(path / "R_curve.png", "Confidence", "Recall",
                lines("conf", "recall", lambda c: f"{c['recall'][i]:.2f}"),
                (mean["conf"], mean["recall"], f"all classes {mean['recall'][i]:.2f} at {best:.3f}"),
                (best, mean["recall"][i]))

    cm = confusion_matrix(matches, C, conf=0.25)     # próg 0.25 jak w Ultralytics
    plot_confusion_matrix(cm, path / "confusion_matrix.png", names)
    plot_confusion_matrix(cm, path / "confusion_matrix_normalized.png", names, normalize=True)

    map_pc = evaluate_map_per_class(model, loader, args.S, args.imgsz, args.device, C)
    report = per_class_report(matches, curves, map_pc, names)
    report.round(4).to_csv(path / "per_class.csv", index=False)
    plot_per_class(report, path / "per_class.png")
    print(report.round(3).to_string(index=False))
    print(f"Najlepszy F1 (średnia po klasach): {mean['best_f1']:.3f} przy conf {best:.3f}, "
          f"AP@0.5 (all-points, średnia po klasach): {mean['ap50']:.4f}")


def train_one_epoch(model, loss_fn, loader, optimizer, args):
    """Jedna epoka treningu; zwraca średnie straty (słownik z kluczami `LOSS_KEYS`).

    Args:
        model: `MiniYOLO` (przełączany na `train()`).
        loss_fn: `loss_fn(pred, target, return_parts=True)` zwraca `(loss, parts)`,
            np. `v1_loss`.
        loader: DataLoader z `collate_fn` (obrazy i lista etykiet `(N_i, 5)`).
        optimizer: optymalizator modelu.
        args: argumenty treningu (używa `device`, `batch`, `S`, `num_classes`).

    Returns:
        Słownik `{klucz: średnia na obraz}` dla `loss`, `xy`, `wh`, `obj`, `noobj`, `cls`.
    """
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
        target = encode_batch(Y, S=args.S, num_classes=args.num_classes).to(args.device)

        loss, parts = loss_fn(model(X), target, return_parts=True)
        loss.backward()
        optimizer.step()

        sums["loss"] += loss.item() * len(Y)
        for k, v in parts.items():
            sums[k] += v * len(Y)
        n += len(Y)

    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def validate(model, loss_fn, loader, args):
    """Walidacja: średnie straty i mAP/mAR (jeden przebieg po zbiorze val).

    Args:
        model: `MiniYOLO` (przełączany na `eval()`).
        loss_fn: jak w `train_one_epoch`.
        loader: DataLoader zbioru val.
        args: argumenty treningu (używa `device`, `S`, `imgsz`, `num_classes`).

    Returns:
        Para `(losses, scores)`: słownik średnich strat (klucze `LOSS_KEYS`) i
        słownik `{"map50", "map", "mar100"}` (mAP uśredniony po klasach).
    """
    model.eval()
    sums = dict.fromkeys(LOSS_KEYS, 0.0)
    n = 0
    metric = new_map_metric()

    for X, Y in loader:
        target = encode_batch(Y, S=args.S, num_classes=args.num_classes).to(args.device)
        pred = model(X.to(args.device))

        loss, parts = loss_fn(pred, target, return_parts=True)
        sums["loss"] += loss.item() * len(Y)
        for k, v in parts.items():
            sums[k] += v * len(Y)
        n += len(Y)

        update_map(metric, pred, Y, args.S, args.imgsz)

    losses = {k: v / n for k, v in sums.items()}
    return losses, map_scores(metric)


def main(model, loss_fn, optimizer, args=None):
    """Trenuje `model` funkcją straty `loss_fn` i optymalizatorem `optimizer`.

    Args:
        model: `MiniYOLO` (zostanie przeniesiony na `args.device`); jego
            `num_classes` musi się zgadzać z liczbą klas z `data.yaml`
            (1 bez `--multiclass`, inaczej `len(names)`).
        loss_fn: funkcja `(pred, target, return_parts=True) -> (loss, parts)`,
            np. `v1_loss` albo `iou_loss` z `loss.py` (dla innego `type` użyj
            `functools.partial(iou_loss, type="generalized")`).
        optimizer: optymalizator zbudowany na `model.parameters()`.
        args: argumenty z `parse_args()`; gdy `None`, są parsowane z linii poleceń.
            Funkcja dopisuje do nich `names` i `num_classes` (z `data.yaml`).

    Returns:
        `pandas.DataFrame` z całym `results.csv` runu (jeden wiersz na epokę).
    """
    args = args or parse_args()
    args.names = load_names(args.data, car_only=not args.multiclass)
    args.num_classes = len(args.names)
    assert model.num_classes == args.num_classes, (
        f"model ma {model.num_classes} klas, a dane {args.num_classes}: {args.names}")
    # siatka wynika z architektury (stride backbone'u: 32 albo 16)
    stride = MODELS[args.model][1]
    assert args.S == args.imgsz // stride, (
        f"--S musi być równe imgsz // {stride} = {args.imgsz // stride} dla modelu {args.model}")
    print(f"Using {args.device} device")

    ds_train, ds_val = make_dataset(args, "train"), make_dataset(args, "val")
    generator = torch.Generator().manual_seed(0)
    loader_train = DataLoader(ds_train, args.batch, shuffle=True, generator=generator,
                              collate_fn=collate_fn, drop_last=True, num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    loader_val = DataLoader(ds_val, args.batch, collate_fn=collate_fn, num_workers=args.workers,
                            persistent_workers=args.workers > 0)
    print(f"train: {len(ds_train)} obrazów, val: {len(ds_val)} obrazów, klasy ({args.num_classes}): {args.names}")

    model = model.to(args.device)      # parametry zmieniane w miejscu, więc `optimizer` dalej je widzi

    path = make_run_dir(Path(args.results_dir), args.name)
    (path / "weights").mkdir()
    results_path = path / "results.csv"
    print(f"Wyniki zapisywane w: {path}")
    with open(path / "args.yaml", "w") as f:
        yaml.safe_dump({**vars(args), "loss_fn": getattr(loss_fn, "func", loss_fn).__name__}, f, sort_keys=False)
    plot_labels(dataset_labels(ds_train, args), path / "labels.png", S=args.S, names=args.names)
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
            train = train_one_epoch(model, loss_fn, loader_train, optimizer, args)
            val, scores = validate(model, loss_fn, loader_val, args)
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
    args = parse_args()
    names = load_names(args.data, car_only=not args.multiclass)
    assert args.model != "mini" or not args.head_decoupled, "--head_decoupled działa tylko z --model resnet18_s16"
    kwargs = {"head_decoupled": True} if args.head_decoupled else {}
    model = MODELS[args.model][0](num_classes=len(names), dropout=args.dropout, **kwargs)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = v1_loss if args.loss == "v1" else functools.partial(iou_loss, type=args.loss)
    main(model, loss_fn, optimizer, args)
