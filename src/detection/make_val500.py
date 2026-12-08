"""Dwa zbiory walidacyjne z tych samych 500 obrazów (seed 42, jak w baseline'ie COCO),
tylko z 8 klasami wspólnymi z COCO (bez rider i traffic sign):

    data/val500_bdd8/   etykiety w numeracji BDD  -> dla modeli dotrenowanych na BDD
    data/val500_coco8/  etykiety w numeracji COCO -> dla pretrenowanego yolo26n (COCO)

Obrazy to dowiązania do data/yolo/images/val, etykiety to prawdziwe pliki.
Uruchom z katalogu głównego:  python -m src.detection.make_val500
"""
import random
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SRC_IMG = ROOT / "data/yolo/images/val"
SRC_LAB = ROOT / "data/yolo/labels/val"

BDD_NAMES = ["person", "rider", "car", "truck", "bus", "train", "motor", "bike",
             "traffic light", "traffic sign"]
DROP = {"1", "9"}  # rider, traffic sign: COCO ich nie ma
# numeracja BDD -> numeracja COCO (person, car, truck, bus, train, motor->motorcycle,
# bike->bicycle, traffic light)
BDD_TO_COCO = {"0": "0", "2": "2", "3": "7", "4": "5", "5": "6", "6": "3", "7": "1", "8": "9"}


def build(out, label_map, names):
    (out / "images/val").mkdir(parents=True, exist_ok=True)
    (out / "labels/val").mkdir(parents=True, exist_ok=True)
    if any((out / "labels/val").iterdir()):
        raise SystemExit(f"{out} nie jest pusty - nic nie robię")
    sample = random.Random(42).sample(sorted(SRC_IMG.glob("*.jpg")), 500)
    n_obj = 0
    for img in sample:
        (out / "images/val" / img.name).symlink_to(img.resolve())
        kept = []
        for line in (SRC_LAB / f"{img.stem}.txt").read_text().splitlines():
            cls, rest = line.split(" ", 1)
            if cls in DROP:
                continue
            kept.append(f"{label_map[cls]} {rest}")
        n_obj += len(kept)
        (out / "labels/val" / f"{img.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""))
    yaml = f"train: images/val\nval: images/val\n\nnames:\n"
    yaml += "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    (out / "data.yaml").write_text(yaml)
    print(f"{out.name}: {len(sample)} obrazów, {n_obj} obiektów")


if __name__ == "__main__":
    build(ROOT / "data/val500_bdd8", {k: k for k in BDD_TO_COCO}, BDD_NAMES)
    coco_names = [YOLO(str(ROOT / "weights/yolo26n.pt")).names[i] for i in range(80)]
    build(ROOT / "data/val500_coco8", BDD_TO_COCO, coco_names)
