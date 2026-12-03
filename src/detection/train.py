"""Trening YOLO (Ultralytics) z linii poleceń.

Przykłady:
    # sanity check (ok. 30 obrazów), Mac
    python -m src.detection.train --epochs 50 --fraction 0.002 --device mps --name sanity

    # pełny trening na PC z GPU
    python -m src.detection.train --epochs 30 --batch 16 --device 0 --name baseline_n
"""
import argparse

from ultralytics import YOLO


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
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.train(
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


if __name__ == "__main__":
    main()
