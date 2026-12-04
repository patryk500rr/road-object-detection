# Dziennik eksperymentów

## Etap 3 — Dane (BDD100K → format YOLO)

- Źródło: BDD100K `100k` (train 70 000 / val 10 000 / test 20 000, wszystkie z etykietami boxów); obrazy 1280×720.
- 10 klas (id YOLO): 0 person, 1 rider, 2 car, 3 truck, 4 bus, 5 train, 6 motor, 7 bike, 8 traffic light, 9 traffic sign.
- Podzbiory (próbkowanie warstwowe po `timeofday`, seed 42): train 15 000, val 2 001, test 20 000 (całość).
- Etykiety: jeden `.txt` na obraz (`class cx cy w h`, znormalizowane przez 1280/720), obrazy jako symlinki w `data/yolo/images/{train,val,test}`.
- Obiekty po czyszczeniu (w>0, h>0): train 1 288 010, val 185 526, test 367 621.
- `train` (klasa 5) jest skrajnie rzadka — w próbce 500 obrazów val nie ma ani jednego obiektu.

## Etap 4 — Baseline: pretrenowany `yolo26n.pt` (COCO), bez treningu

**Ustawienia:** 500 obrazów z `data/yolo/images/val` (seed 42), `conf=0.001`, `imgsz=640`, metryka `torchmetrics.MeanAveragePrecision(box_format="xyxy")`, boxy znormalizowane. Kod: `tests/ultralytics_yolo.ipynb`.

**Mapowanie klas COCO → BDD:** person→person, bicycle→bike, car→car, motorcycle→motor, bus→bus, train→train, truck→truck, traffic light→traffic light. Predykcje spoza tego słownika odrzucone. GT przefiltrowane do klas wspólnych (`rider` i `traffic sign` pominięte, bo COCO ich nie ma).

**Wyniki (8 klas wspólnych):**

| Metryka | Wartość |
|---|---|
| mAP50-95 | 0,1485 |
| mAP50 | 0,2605 |
| mAP75 | 0,1396 |
| mAR@1 / @10 / @100 | 0,129 / 0,237 / 0,262 |

| Klasa | AP50-95 |
|---|---|
| person | 0,191 |
| car | 0,288 |
| truck | 0,215 |
| bus | 0,203 |
| train | brak GT w próbce (-1) |
| motor | 0,024 |
| bike | 0,070 |
| traffic light | 0,049 |

`map_small/medium/large` pominięte: boxy są znormalizowane, więc wszystkie trafiają do kategorii „small" (artefakt).

**Obserwacje:**
1. Nawet `car`, najlepsza klasa, ma tylko AP50-95 ≈ 0,29. Model COCO słabo radzi sobie z małymi, odległymi i zasłoniętymi autami z BDD (noc, deszcz).
2. `motor` (0,02) i `bike` (0,07) wypadają najgorzej: rzadkie klasy plus nakładanie się z `rider` (w BDD jadący i pojazd to osobne boxy).
3. `traffic light` (0,05): małe obiekty, a obraz zmniejszany z 1280×720 do 640 gubi światła.
4. `person` (0,19): COCO wykrywa jadących jako `person`, a w BDD są oznaczeni jako `rider`, więc dużo false positives.
5. mAP50 (0,26) jest wyraźnie wyższe niż mAP50-95 (0,15): model częściej trafia z grubsza, niż dokładnie.
6. Baseline nie może wykryć `rider` i `traffic sign` (brak odpowiedników w COCO), więc po fine-tuningu porównuj wyniki tylko na tych samych 8 klasach.

**Wariant `rider` → `person` w GT** (ten sam model i próbka):

| Wariant GT | mAP50-95 | mAP50 | AP person |
|---|---|---|---|
| `rider` odrzucony | 0,1485 | 0,2605 | 0,1906 |
| `rider` → `person` | 0,1492 | 0,2627 | 0,1955 |

Wniosek: różnica jest minimalna (+0,005 dla `person`), więc konwencja etykietowania `rider` nie tłumaczy niskiego AP. Główne przyczyny to rozmiar obiektów, zasłonięcia i warunki (noc, deszcz).

**Do zrobienia:**
- Policzyć liczbę obiektów `motor` / `bike` w próbce (czy niski AP to efekt małej próbki).
- Opcjonalnie `imgsz=1280` (wpływ rozdzielczości na światła i małe obiekty).
- Policzyć na całym val (2 001 obrazów).

## Etap 5 — Pierwszy fine-tuning

### 5.1 Sanity check (overfit na ~30 obrazach)

**Cel:** sprawdzić, czy cały potok (etykiety, `data.yaml`, kod treningu) działa: model ma niemal zapamiętać mały zbiór.

Wspólne: `yolo26n.pt`, `fraction=0.002` (ok. 30 obrazów train), `batch=8`, `imgsz=640`, MPS, `val=False`, `seed=0`.

| Bieg | Ustawienia | box_loss (start → koniec) | cls_loss (start → koniec) |
|---|---|---|---|
| `sanity-2` | 50 epok, domyślne augmentacje i harmonogram lr (`lr0=0.01`, `lrf=0.01`, warmup 3 epoki) | 2,34 → 2,15 | 3,97 → 1,90 |
| `sanity_noaug` | 200 epok, `--sanity`: bez augmentacji, AdamW, `lr0=1e-3`, `lrf=1.0` (stały lr), bez warmupu | 2,36 → **0,59** | 4,13 → **0,22** |

**Wnioski:**
1. Pierwszy bieg wyglądał jak porażka, ale przyczyną były parametry testu, a nie dane: mozaika i inne augmentacje pokazują za każdym razem inne wersje obrazów (nie da się ich zapamiętać), ok. 200 kroków to bardzo mało, a lr spadał do ok. 2e-5.
2. Po wyłączeniu augmentacji, stałym lr i 200 epokach loss spada stale (brak skoków i `nan`). `train_batch0.jpg` potwierdza poprawność etykiet (boxy na autach, światłach, znakach, pieszych).
3. Walidacja na całym `val` pozostaje słaba (mAP50 = 0,066, val box_loss 2,69, val cls_loss 3,33 przy treningowych 0,59 i 0,22), czyli model zapamiętał 30 obrazów i nie uogólnia. To oczekiwany overfitting, a nie błąd.
4. Krzywa F1–pewność: tylko `car` osiąga F1 ok. 0,46, reszta klas poniżej 0,2 (za mało przykładów w 30 obrazach).
5. Sanity check wymaga wyłączenia augmentacji i malejącego lr. W repo służy do tego `python -m src.detection.train --sanity ...`.
6. W logu nie ma `dfl_loss` (jest `l1_loss`): YOLO26 nie ma składowej DFL. MPS zgłasza ostrzeżenie o braku deterministycznej implementacji jednej operacji (nieszkodliwe, ale wyniki na MPS nie są w pełni powtarzalne).

**Status:** sanity check zaliczony, można trenować na pełnym zbiorze.
