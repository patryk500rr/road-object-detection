"""Przygotowanie wariantów zbioru do eksperymentów etapu 6.

Dwa podkomendy (obie nie nadpisują istniejących plików):

    # 1) dodatkowe 15 000 obrazów train (razem 30 000) - uruchamiać na Macu,
    #    bo tylko tam są surowe dane BDD100K i ramki z etykietami
    python -m src.detection.make_datasets extra

    # 2) zbiór ze scalonymi klasami (8 klas) - stdlib, można na PC
    python -m src.detection.make_datasets merge

extra:  data/yolo/{images,labels}/train_extra + data/yolo/data_30k.yaml
        (train = images/train + images/train_extra, val bez zmian).
        Dodatkowe obrazy to losowa próbka stratyfikowana po `timeofday`
        (seed 42) z obrazów spoza dotychczasowych 15 000, więc 30k zawiera 15k.
merge:  data/yolo_merge/ + data/yolo_merge/data.yaml z klasami
        person(+rider), car, truck, bus, train, two-wheeler(motor+bike),
        traffic light, traffic sign. Obrazy to dowiązania do data/yolo.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YOLO = ROOT / "data/yolo"

CLASS_TO_ID = {"person": 0, "rider": 1, "car": 2, "truck": 3, "bus": 4, "train": 5,
               "motor": 6, "bike": 7, "traffic light": 8, "traffic sign": 9}

# stare id -> nowe id (rider -> person, motor + bike -> two-wheeler)
MERGE_MAP = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 8: 6, 9: 7}
MERGED_NAMES = ["person", "car", "truck", "bus", "train", "two-wheeler",
                "traffic light", "traffic sign"]


def make_extra(n_extra=15000, seed=42):
    import pandas as pd

    df = pd.read_csv(YOLO / "dataframes/train_objects.csv")
    used = set((YOLO / "train_subset.txt").read_text().split())
    images = df[["name", "timeofday"]].drop_duplicates("name")
    rest = images[~images["name"].isin(used)]
    sample = rest.groupby("timeofday").sample(frac=n_extra / len(rest), random_state=seed)
    names = sorted(sample["name"].tolist())
    print(f"dotychczas {len(used)}, do wyboru {len(rest)}, dodaję {len(names)}")

    img_dir, lab_dir = YOLO / "images/train_extra", YOLO / "labels/train_extra"
    if lab_dir.exists() and any(lab_dir.iterdir()):
        sys.exit(f"{lab_dir} nie jest pusty - nic nie robię")
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    sub = df[df["name"].isin(set(names))].copy()
    sub["cls"] = sub["category"].map(CLASS_TO_ID)
    sub["w_yolo"] = (sub["x2"] - sub["x1"]) / 1280
    sub["h_yolo"] = (sub["y2"] - sub["y1"]) / 720
    sub["cx_yolo"] = (sub["x1"] + sub["x2"]) / 2 / 1280
    sub["cy_yolo"] = (sub["y1"] + sub["y2"]) / 2 / 720
    groups = {n: g for n, g in sub.groupby("name")}
    for name in names:
        g = groups[name]
        lines = [f"{r.cls} {r.cx_yolo:.6f} {r.cy_yolo:.6f} {r.w_yolo:.6f} {r.h_yolo:.6f}\n"
                 for r in g.itertuples()]
        (lab_dir / f"{name}.txt").write_text("".join(lines))
        src = (ROOT / f"data/raw/100k/train/{name}.jpg").resolve()
        if not src.exists():
            raise FileNotFoundError(src)
        (img_dir / f"{name}.jpg").symlink_to(src)

    (YOLO / "train_extra_subset.txt").write_text("".join(f"{n}\n" for n in names))
    (YOLO / "data_30k.yaml").write_text(
        "train: [images/train, images/train_extra]\nval: images/val\n\nnames:\n"
        + "".join(f"  {i}: {n}\n" for n, i in CLASS_TO_ID.items()))
    print("gotowe:", lab_dir, img_dir, YOLO / "data_30k.yaml")


def make_merge():
    out = ROOT / "data/yolo_merge"
    for split in ("train", "val"):
        (out / f"images/{split}").mkdir(parents=True, exist_ok=True)
        (out / f"labels/{split}").mkdir(parents=True, exist_ok=True)
        n = 0
        for lab in sorted((YOLO / f"labels/{split}").glob("*.txt")):
            lines = []
            for line in lab.read_text().splitlines():
                c, rest = line.split(" ", 1)
                lines.append(f"{MERGE_MAP[int(c)]} {rest}\n")
            (out / f"labels/{split}" / lab.name).write_text("".join(lines))
            link = out / f"images/{split}" / f"{lab.stem}.jpg"
            if not link.exists():
                link.symlink_to(YOLO / f"images/{split}/{lab.stem}.jpg")
            n += 1
        print(split, n)
    (out / "data.yaml").write_text(
        "train: images/train\nval: images/val\n\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(MERGED_NAMES)))


if __name__ == "__main__":
    {"extra": make_extra, "merge": make_merge}[sys.argv[1]]()
