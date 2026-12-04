"""Trening YOLO (Ultralytics) z linii poleceń.

Uruchamiaj z katalogu głównego projektu.

Przykłady:
    # sanity check "overfit na małym zbiorze" (bez augmentacji, stały lr), Mac
    python -m src.detection.train --sanity --epochs 200 --fraction 0.002 --batch 8 --name sanity_noaug

    # zwykły trening na PC z GPU
    python -m src.detection.train --epochs 30 --batch 16 --device 0 --name baseline_n
"""
import argparse

from ultralytics import YOLO

# Augmentacje wyłączone: model widzi za każdym razem te same obrazy,
# więc może je zapamiętać (potrzebne w sanity checku).
NO_AUG = dict(
    mosaic=0.0, close_mosaic=0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    translate=0.0, scale=0.0, fliplr=0.0, erasing=0.0,
    auto_augment="",
)

# Ustawienia optymalizatora dla sanity checku: stały, niezbyt mały lr, bez rozgrzewki.
SANITY_OPT = dict(optimizer="AdamW", lr0=1e-3, lrf=1.0, warmup_epochs=0)


def parse_args():
    p = argparse.ArgumentParser(description="Trening YOLO na BDD100K")
    p.add_argument("--data", default="data/yolo/data.yaml")
    p.add_argument("--weights", default="weights/yolo26n.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="mps", help="mps | cpu | 0 (GPU CUDA)")
    p.add_argument("--fraction", type=float, default=1.0, help="ułamek zbioru treningowego")
    p.add_argument("--name", required=True, help="nazwa eksperymentu (katalog w runs/)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-val", action="store_true", help="wyłącz walidację w trakcie")

    # optymalizator (None = domyślna wartość Ultralytics)
    p.add_argument("--optimizer", default=None, help="auto | SGD | AdamW | Adam ...")
    p.add_argument("--lr0", type=float, default=None, help="początkowy learning rate")
    p.add_argument("--lrf", type=float, default=None,
                   help="końcowy lr jako ułamek lr0 (1.0 = stały lr)")
    p.add_argument("--warmup-epochs", type=float, default=None)

    # augmentacje i preset sanity checku
    p.add_argument("--no-aug", action="store_true", help="wyłącz augmentacje (mozaika, hsv, scale...)")
    p.add_argument("--sanity", action="store_true",
                   help="preset: --no-aug + AdamW, lr0=1e-3, stały lr, bez rozgrzewki "
                        "(wartości podane wprost nadpisują preset)")
    return p.parse_args()


def build_train_kwargs(args):
    """Składa argumenty dla `model.train` z tego, co podano w linii poleceń."""
    kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        name=args.name,
        seed=args.seed,
        val=not args.no_val,
    )

    if args.sanity:
        kwargs.update(SANITY_OPT)
    if args.sanity or args.no_aug:
        kwargs.update(NO_AUG)

    # wartości podane wprost mają pierwszeństwo przed presetem
    explicit = dict(
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
    )
    kwargs.update({k: v for k, v in explicit.items() if v is not None})
    return kwargs


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.train(**build_train_kwargs(args))


if __name__ == "__main__":
    main()
