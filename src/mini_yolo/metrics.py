"""Metryki mini-YOLO: mAP i mAR (torchmetrics), krzywe P/R/F1, macierz pomyłek i
tabela per klasa. Działa dla jednej klasy i dla wielu.

Boxy z modelu i etykiety GT są w pikselach obrazu `imgsz x imgsz`, więc wynik
dotyczy przeskalowanych obrazów i nie jest wprost porównywalny z mAP liczonym
na oryginalnych obrazach (np. przez `eval_utils`).
"""
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision

from src.mini_yolo.boxes import box_iou, xywhn_to_xyxy
from src.mini_yolo.predict import grid_to_detections, predict_batch


def new_map_metric(class_metrics=False, iou_thresholds=None):
    """Tworzy pustą metrykę mAP/mAR (domyślnie progi IoU 0.50:0.95 jak w COCO).

    Args:
        class_metrics: gdy `True`, metryka liczy też wartości per klasa.
        iou_thresholds: lista progów IoU (`None` = 0.50:0.95); np. `[0.5]`
            daje AP@0.5, także per klasa.
    """
    return MeanAveragePrecision(box_format="xyxy", class_metrics=class_metrics, iou_thresholds=iou_thresholds)


def update_map(metric, pred, labels, S, imgsz, conf=0.01):
    """Dodaje jeden batch do metryki.

    Do mAP nie stosujemy NMS i dajemy niski `conf`, żeby krzywa precision-recall
    nie była ucięta.

    Args:
        metric: obiekt z `new_map_metric`.
        pred: tensor `(B, S, S, 5 + C)` z modelu.
        labels: lista `B` tensorów `(N_i, 5)` `[klasa, cx, cy, w, h]` (xywhn).
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        conf: próg score detekcji.
    """
    preds = [grid_to_detections(p, S, imgsz, conf) for p in pred.detach().cpu()]
    targets = [
        {
            "boxes": xywhn_to_xyxy(y[:, 1:5]) * imgsz,
            "labels": y[:, 0].long(),
        }
        for y in labels
    ]
    metric.update(preds, targets)


def map_scores(metric):
    """Wyniki z metryki jako zwykłe liczby: `map50`, `map` (0.50:0.95) i `mar100`."""
    res = metric.compute()
    return {
        "map50": res["map_50"].item(),
        "map": res["map"].item(),
        "mar100": res["mar_100"].item(),
    }


@torch.no_grad()
def evaluate_map(model, dataloader, S, imgsz, device, conf=0.01):
    """Liczy mAP i mAR modelu na zbiorze z `dataloader`.

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        dataloader: DataLoader z `collate_fn`, zwraca `(images, lista labels (N, 5))`.
        S: rozmiar siatki.
        imgsz: bok obrazu w pikselach.
        device: urządzenie modelu.
        conf: próg score detekcji (niski, żeby nie ucinać krzywej PR).

    Returns:
        Słownik `{"map50", "map", "mar100"}` ze zwykłymi liczbami.
    """
    model.eval()
    metric = new_map_metric()
    for X, Y in dataloader:
        update_map(metric, model(X.to(device)), Y, S, imgsz, conf)
    return map_scores(metric)


@torch.no_grad()
def evaluate_map_per_class(model, dataloader, S, imgsz, device, num_classes, conf=0.01):
    """mAP per klasa: AP@0.5, AP@0.50:0.95 i AR@100 dla każdej klasy.

    Liczy tak samo jak `evaluate_map` (bez NMS, niski `conf`), więc średnie z
    tych wartości zgadzają się z `map50` i `map` z `results.csv`.

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        dataloader: DataLoader z `collate_fn`.
        S, imgsz, device, conf: jak w `evaluate_map`.
        num_classes: liczba klas modelu.

    Returns:
        Słownik tablic `(num_classes,)`: `ap50`, `ap` (0.50:0.95), `mar100`.
        Dla klas bez żadnego obiektu w zbiorze wartość to `nan`.
    """
    model.eval()
    m50 = new_map_metric(class_metrics=True, iou_thresholds=[0.5])
    m_all = new_map_metric(class_metrics=True)
    for X, Y in dataloader:
        pred = model(X.to(device))
        update_map(m50, pred, Y, S, imgsz, conf)
        update_map(m_all, pred, Y, S, imgsz, conf)
    r50, r_all = m50.compute(), m_all.compute()

    def per_class(res, key):
        out = np.full(num_classes, np.nan)
        classes = res["classes"].reshape(-1).tolist()
        vals = res[key].reshape(-1).tolist()
        if len(vals) == len(classes):
            for c, v in zip(classes, vals):
                if v >= 0:
                    out[int(c)] = v
        return out

    return {
        "ap50": per_class(r50, "map_per_class"),
        "ap": per_class(r_all, "map_per_class"),
        "mar100": per_class(r_all, "mar_100_per_class"),
    }


@torch.no_grad()
def match_detections(model, dataloader, S, imgsz, device, num_classes=1,
                     conf=0.001, nms_iou=0.5, match_iou=0.5):
    """Dopasowuje detekcje modelu do etykiet na całym zbiorze (jak w Ultralytics).

    Dla każdego obrazu detekcje (po progu `conf` i NMS per klasa) są
    przeglądane od najpewniejszej. Detekcja jest trafieniem (TP), gdy ma IoU >=
    `match_iou` z jeszcze niedopasowanym boxem GT **tej samej klasy**; wtedy
    ten GT jest "zużyty". Pozostałe są fałszywymi alarmami (FP). Boxy GT bez
    dopasowania to przeoczenia (FN).

    Args:
        model: `MiniYOLO` (zostanie przełączony na `eval()`).
        dataloader: DataLoader z `collate_fn`.
        S, imgsz, device: jak w `evaluate_map`.
        num_classes: liczba klas modelu.
        conf: najniższy score branych pod uwagę detekcji (niski, żeby krzywe
            obejmowały cały zakres pewności).
        nms_iou: próg IoU dla NMS.
        match_iou: próg IoU uznania detekcji za trafienie.

    Returns:
        Słownik:
            `scores` `(n,)`, `tp` `(n,)` bool, `pred_cls` `(n,)` int: dla
            wszystkich detekcji ze zbioru;
            `n_gt` `(num_classes,)` int: liczba obiektów GT każdej klasy;
            `images`: lista słowników na obraz z posortowanymi detekcjami
            (`boxes`, `scores`, `cls`) i GT (`gt_boxes`, `gt_cls`), do macierzy
            pomyłek.
    """
    scores, tps, pcls = [], [], []
    n_gt = np.zeros(num_classes, dtype=int)
    images = []
    for X, Y in dataloader:
        for det, y in zip(predict_batch(model, X, S, imgsz, device, conf, nms_iou), Y):
            gt = xywhn_to_xyxy(y[:, 1:5]) * imgsz
            gt_cls = y[:, 0].long()
            n_gt += np.bincount(gt_cls.numpy(), minlength=num_classes)[:num_classes]
            order = det["scores"].argsort(descending=True)
            boxes, sc, dc = det["boxes"][order], det["scores"][order], det["labels"][order]
            iou = box_iou(boxes, gt) if len(boxes) and len(gt) else torch.zeros(len(boxes), len(gt))
            iou = iou.masked_fill(dc[:, None] != gt_cls[None, :], -1)     # tylko ta sama klasa
            used = torch.zeros(len(gt), dtype=torch.bool)
            tp = torch.zeros(len(boxes), dtype=torch.bool)
            for k in range(len(boxes)):
                if len(gt) == 0:
                    break
                cand = iou[k].masked_fill(used, -1)
                best = cand.argmax()
                if cand[best] >= match_iou:
                    tp[k] = True
                    used[best] = True
            scores.append(sc)
            tps.append(tp)
            pcls.append(dc)
            images.append({"boxes": boxes, "scores": sc, "cls": dc, "gt_boxes": gt, "gt_cls": gt_cls})

    return {
        "scores": torch.cat(scores).numpy() if scores else np.zeros(0),
        "tp": torch.cat(tps).numpy() if tps else np.zeros(0, dtype=bool),
        "pred_cls": torch.cat(pcls).numpy() if pcls else np.zeros(0, dtype=int),
        "n_gt": n_gt,
        "images": images,
    }


def _curve(scores, tp, n_gt, n_points):
    """Krzywe P/R/F1 w funkcji progu pewności i krzywa PR dla jednego zestawu detekcji."""
    n_gt = max(int(n_gt), 1)
    conf = np.linspace(0, 1, n_points)

    precision, recall = np.zeros(n_points), np.zeros(n_points)
    for k, c in enumerate(conf):
        keep = scores >= c
        n_det, n_tp = keep.sum(), tp[keep].sum()
        precision[k] = n_tp / n_det if n_det else 0.0   # brak detekcji powyżej progu: P = 0 (jak w Ultralytics), żeby nie zawyżać średniej
        recall[k] = n_tp / n_gt
    f1 = 2 * precision * recall / (precision + recall + 1e-16)

    order = np.argsort(-scores)
    tpc = np.cumsum(tp[order])
    fpc = np.cumsum(~tp[order])
    rec = tpc / n_gt
    prec = tpc / np.maximum(tpc + fpc, 1)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]       # obwiednia: precision nie rośnie z recall
    ap50 = float(np.sum(np.diff(mrec) * mpre[1:]))       # dokładne pole pod krzywą PR (all-points)

    best = int(f1.argmax())
    return {"conf": conf, "precision": precision, "recall": recall, "f1": f1,
            "pr_recall": mrec, "pr_precision": mpre, "ap50": ap50,
            "best_conf": float(conf[best]), "best_f1": float(f1[best])}


def pr_curves(matches, cls=None, n_points=1001):
    """Krzywe precision/recall/F1 w funkcji progu pewności oraz krzywa PR i AP@0.5.

    Args:
        matches: wynik `match_detections`.
        cls: numer klasy albo `None` (wtedy wszystkie detekcje razem, bez
            względu na klasę).
        n_points: liczba progów pewności od 0 do 1.

    Returns:
        Słownik: `conf` (progi), `precision`, `recall`, `f1` (po `n_points` wartości,
        dla detekcji z `score >= conf`), `pr_recall`, `pr_precision` (krzywa PR
        z obwiednią), `ap50` (dokładne pole pod nią), `best_conf`
        (próg z najwyższym F1) i `best_f1`.
    """
    if cls is None:
        return _curve(matches["scores"], matches["tp"], matches["n_gt"].sum(), n_points)
    sel = matches["pred_cls"] == cls
    return _curve(matches["scores"][sel], matches["tp"][sel], matches["n_gt"][cls], n_points)


def class_curves(matches, n_points=1001):
    """Krzywe per klasa i uśrednione po klasach (jak w Ultralytics).

    Klasy bez żadnego obiektu w zbiorze są pomijane. Krzywa `all` to średnia z
    krzywych klas (P, R, F1 w funkcji progu, a PR po interpolacji na wspólną
    siatkę recall), a jej `ap50` to średnia AP klas.

    Args:
        matches: wynik `match_detections`.
        n_points: liczba progów pewności.

    Returns:
        Słownik `{"per_class": {numer_klasy: krzywe z pr_curves}, "all": krzywe}`.
    """
    per_class = {int(c): pr_curves(matches, int(c), n_points)
                 for c in np.flatnonzero(matches["n_gt"] > 0)}
    if not per_class:
        return {"per_class": {}, "all": _curve(np.zeros(0), np.zeros(0, dtype=bool), 0, n_points)}
    cs = list(per_class.values())
    grid = np.linspace(0, 1, n_points)
    mean = {k: np.mean([c[k] for c in cs], axis=0) for k in ("conf", "precision", "recall")}
    mean["f1"] = np.mean([c["f1"] for c in cs], axis=0)
    mean["pr_recall"] = grid
    mean["pr_precision"] = np.mean([np.interp(grid, c["pr_recall"], c["pr_precision"]) for c in cs], axis=0)
    mean["ap50"] = float(np.mean([c["ap50"] for c in cs]))
    best = int(mean["f1"].argmax())
    mean["best_conf"], mean["best_f1"] = float(mean["conf"][best]), float(mean["f1"][best])
    return {"per_class": per_class, "all": mean}


def confusion_matrix(matches, num_classes, conf=0.25, iou_thr=0.5):
    """Macierz pomyłek `(C + 1) x (C + 1)` jak `confusion_matrix.png` z Ultralytics.

    Detekcje z `score >= conf` są parowane z GT po IoU (niezależnie od klasy;
    najpierw najlepsze pary, każdy box użyty raz). Sparowana detekcja klasy `p`
    z GT klasy `t` zwiększa `[p, t]`: na przekątnej to trafienie, poza nią
    pomyłka klas. GT bez pary to przeoczenie (`[tło, t]`), a detekcja bez pary
    to fałszywy alarm (`[p, tło]`).

    Args:
        matches: wynik `match_detections`.
        num_classes: liczba klas `C`.
        conf: próg score (Ultralytics używa 0.25).
        iou_thr: próg IoU do sparowania.

    Returns:
        Tablica `int` `(C + 1, C + 1)`: wiersze to predykcja, kolumny to prawda,
        ostatni wiersz i ostatnia kolumna to tło. Pole tło/tło jest zawsze 0.
    """
    C = num_classes
    cm = np.zeros((C + 1, C + 1), dtype=int)
    for im in matches["images"]:
        keep = im["scores"] >= conf
        db, dc = im["boxes"][keep], im["cls"][keep]
        gb, gc = im["gt_boxes"], im["gt_cls"]
        used_d, used_g = set(), set()
        if len(db) and len(gb):
            iou = box_iou(db, gb)
            pairs = (iou >= iou_thr).nonzero()
            order = iou[pairs[:, 0], pairs[:, 1]].argsort(descending=True)
            for k in order.tolist():
                d, g = pairs[k].tolist()
                if d in used_d or g in used_g:
                    continue
                used_d.add(d)
                used_g.add(g)
                cm[int(dc[d]), int(gc[g])] += 1
        for g in range(len(gb)):
            if g not in used_g:
                cm[C, int(gc[g])] += 1
        for d in range(len(db)):
            if d not in used_d:
                cm[int(dc[d]), C] += 1
    return cm


def per_class_report(matches, curves, map_pc, names):
    """Tabela per klasa jak w Ultralytics: instancje, P, R, AP50, AP50-95.

    P i R są brane przy progu pewności z najlepszym F1 krzywej uśrednionej po
    klasach (jak w Ultralytics), a AP50 i AP50-95 z `evaluate_map_per_class`.

    Args:
        matches: wynik `match_detections`.
        curves: wynik `class_curves`.
        map_pc: wynik `evaluate_map_per_class`.
        names: lista nazw klas.

    Returns:
        `pandas.DataFrame` z kolumnami `class`, `instances`, `P`, `R`, `AP50`,
        `AP50-95` i wierszem `all` na końcu (średnie po klasach z obiektami).
    """
    i = int(round(curves["all"]["best_conf"] * (len(curves["all"]["conf"]) - 1)))
    rows = []
    for c, name in enumerate(names):
        cc = curves["per_class"].get(c)
        rows.append({"class": name, "instances": int(matches["n_gt"][c]),
                     "P": cc["precision"][i] if cc else np.nan, "R": cc["recall"][i] if cc else np.nan,
                     "AP50": map_pc["ap50"][c], "AP50-95": map_pc["ap"][c]})
    df = pd.DataFrame(rows)
    mean = df[["P", "R", "AP50", "AP50-95"]].mean(skipna=True)
    df.loc[len(df)] = {"class": "all", "instances": int(matches["n_gt"].sum()), **mean.to_dict()}
    return df
