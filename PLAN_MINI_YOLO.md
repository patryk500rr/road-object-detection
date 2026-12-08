# Własne YOLO w PyTorch — plan krok po kroku

To rozwinięcie **Etapu 8, pkt 5** z `PLAN.md` („mini-YOLO w stylu v1"). Zaczynamy od najprostszej sieci, która ma *działać*, a potem krok po kroku dokładamy techniki znane z nowoczesnych YOLO (Ultralytics), mierząc każdą zmianę.

> Zasady jak w `PLAN.md`: **jeden etap naraz**, **jedna zmiana na eksperyment**, wpis do `notes/experiments.md`, commit po każdym etapie. Ten plik mówi **co zrobić, jak to sprawdzić i czego użyć**. Kod piszesz Ty. Gdy utkniesz dłużej niż 30 min, wklej kod i błąd, a pomogę.

---

## 0. Co już masz (używamy tego, nie piszemy od nowa)

| Co | Gdzie | Do czego wykorzystasz |
|---|---|---|
| `load_label(path)` → tensor `(N, 5)` (`cls, cx, cy, w, h`, pusty plik → `(0, 5)`) | `src/test.ipynb` | zostaje, przenosisz do `src/mini_yolo/data.py` (Etap 2) |
| `xywhn_to_xyxy(b, w, h)` | `notebooks/00_pytorch_warmup.ipynb` | przenosisz do `src/mini_yolo/boxes.py` (Etap 1) |
| Dane YOLO: `data/yolo/{images,labels}/{train,val,test}`, `data.yaml` | projekt | cały zbiór wejściowy, bez nowej konwersji |
| `eval_utils.load_gt`, `eval_utils.compute_map` (torchmetrics, boxy `xyxy` znormalizowane 0–1) | `src/detection/eval_utils.py` | **liczenie mAP Twojej sieci** (Etap 8), tą samą metodą co modeli Ultralytics |
| Format wyniku `convert_predictions` (`{"boxes","scores","labels"}`) | `src/detection/eval_utils.py` | wzorzec formatu predykcji Twojej sieci |
| Pętle `train(...)` / `test(...)` z `DataLoader` | `notebooks/00_pytorch_warmup.ipynb` | szkielet pętli treningowej (Etap 6–7) |
| Styl CLI (`argparse`, `--name`, `--device`, `--epochs`) | `src/detection/train.py` | ten sam styl dla `src/mini_yolo/train.py` |
| Trening na PC (`ssh pc`, `rsync`, kopie w `runs/pc/`) | procedura z etapu 6 | ten sam sposób dla dłuższych treningów |
| Wyniki Ultralytics (m.in. `s_960_30k_e30`, `baseline_n_e30`) | `notes/experiments.md`, `runs/pc/` | punkt odniesienia dla Twojej sieci (Etap 9) |

Znane drobiazgi do poprawy przy przenoszeniu:
- `xywhn_to_xyxy` kończy się `torch.hstack([...])`. Dla `N` boxów da wektor `(4N,)`, a nie `(N, 4)`. Użyj `torch.stack([...], dim=-1)`.
- Katalog `src/mini_yolo/` nie ma jeszcze `__init__.py` (zrób pusty, tak jak w `src/detection/`).
- `tests/` jest puste, a `pytest` nie jest zainstalowany (`pip install pytest`, dopisz do `requirements.txt`).

## 1. Założenia (zmień, jeśli chcesz inaczej)

- **Wersja 1:** tylko **samochody** (klasa `2` w BDD100K), obraz **256×256**, **jeden box na komórkę** siatki, jedna klasa (`C = 1`).
- **Siatka:** `S = 8` (256 / 32). Każda komórka przewiduje jeden box.
- **Tensor docelowy i wyjście sieci:** `(S, S, 5 + C)` = `(8, 8, 6)` na obraz, w batchu `(B, 8, 8, 6)`. Na komórkę: `objectness, x, y, w, h, klasa`. Kolumnę klasy zostawiamy mimo `C = 1`, bo uogólnienie na wiele klas (Etap B1) będzie jedną zmianą stałej.
- **Sprzęt:** debugowanie na Macu (MPS), dłuższe treningi na PC (`--device 0`).
- **Struktura:**
  ```
  src/mini_yolo/
  ├── __init__.py
  ├── boxes.py      # konwersje, IoU, NMS
  ├── data.py       # load_label, Dataset, collate_fn, encode/decode
  ├── model.py      # sieć
  ├── loss.py       # funkcja straty
  ├── predict.py    # inferencja + format dla compute_map
  └── train.py      # CLI treningu (jak src/detection/train.py)
  tests/
  ├── test_boxes.py
  ├── test_data.py
  ├── test_model.py
  └── test_loss.py
  ```
- **Wynik, którego się spodziewać:** mini-YOLO v1 będzie **dużo słabszy** niż Ultralytics (kilkanaście–kilkadziesiąt razy mniej parametrów i prostszy loss). Cel części A to *działanie i zrozumienie*, nie jakość.

---

# CZĘŚĆ A — Najprostsze YOLO (v1, tylko samochody)

## Etap 1 — Boxy: konwersje, IoU, NMS (`boxes.py`)

**Cel:** fundament, na którym stoi cała reszta (enkoder, loss, ewaluacja).

**Co zrobić**
1. Przenieś `xywhn_to_xyxy` do `boxes.py` i popraw `hstack` → `stack(dim=-1)`. Dopisz odwrotną `xyxy_to_xywhn`.
2. Napisz `box_iou(a, b)`: `a` `(N, 4)`, `b` `(M, 4)`, oba `xyxy` → macierz `(N, M)`.
3. Napisz `nms(boxes, scores, iou_thr)` → indeksy zachowanych boxów (posortowane malejąco po `scores`).
4. Testy w `tests/test_boxes.py`.

**Jak to zrobić (wskazówki)**
- Obie konwersje mają działać dla `(4,)` i `(N, 4)`. Indeksuj przez `[..., 0]`.
- IoU między *każdą parą*: rozszerz `a` do `(N, 1, 4)` i `b` do `(1, M, 4)` (`a[:, None, :]`) i zdaj się na broadcasting. Przecięcie: `torch.maximum` dla lewych/górnych rogów, `torch.minimum` dla prawych/dolnych, potem `(x2 - x1).clamp(min=0)`.
- Pole sumy = `area_a + area_b - przecięcie`. Uważaj na dzielenie przez 0 przy boxach o zerowym polu.
- NMS: `scores.argsort(descending=True)`, w pętli bierzesz najlepszy, liczysz jego IoU z resztą, odrzucasz te powyżej progu.

**Jak sprawdzić**
- Ręczne przypadki w `test_boxes.py`: boxy rozłączne → 0, identyczne → 1, jeden w drugim → pole mniejszego / pole większego, dotykające brzegami → 0.
- Losowy test: `torch.rand(N, 4)` → `xywh`, przelicz na `xyxy` własną funkcją. Porównaj `box_iou` z `torchvision.ops.box_iou` oraz `nms` z `torchvision.ops.nms` (`torch.allclose`, zbiory indeksów równe).
- Test okrężny: `xyxy_to_xywhn(xywhn_to_xyxy(b, w, h) / [w, h, w, h])` ≈ `b`.

**Pytania kontrolne**
- Dlaczego macierz IoU `(N, M)` jest wygodniejsza niż pętla po parach? Gdzie użyjesz jej poza NMS (dopasowanie GT↔predykcja)?
- Co zmienia próg `iou_thr` w NMS? (Masz już odpowiedź z live predictions.)

**Gotowe, gdy:** testy przechodzą, a Twoje `box_iou` i `nms` zgadzają się z `torchvision` na losowych danych.

**Pułapki:** `xyxy` vs `xywh`, piksele vs znormalizowane, dzielenie przez zero, NMS na boxach różnych klas (u nas jedna klasa, ale pamiętaj na przyszłość).

---

## Etap 2 — Dane: Dataset, collate_fn, wizualizacja (`data.py`)

**Cel:** `DataLoader`, który zwraca poprawne obrazy i etykiety samochodów.

**Co zrobić**
1. Przenieś `load_label` z `src/test.ipynb` do `data.py`.
2. Dopisz filtr: zostają tylko wiersze z klasą `2`, a klasę przemapuj na `0` (to jest Twoja jedyna klasa).
3. Napisz `class CarDataset(torch.utils.data.Dataset)`: `__getitem__` zwraca `(image, labels)`, gdzie `image` to `float32 (3, 256, 256)` w zakresie 0–1, a `labels` to `(N, 5)`.
4. Napisz `collate_fn`, bo `N` różni się między obrazami (nie da się ich `stack`-ować). Zwróć `images (B, 3, 256, 256)` i **listę** tensorów etykiet.
5. Wybierz podzbiór do pracy: np. 2000 obrazów z `train` i 500 z `val`, tylko takie, które mają co najmniej jeden samochód.
6. Wizualizacja: narysuj 8 obrazów z boxami GT po resize (rysuj `xyxy` w pikselach 256×256).

**Jak to zrobić (wskazówki)**
- Ścieżkę etykiety budujesz z `Path` tak jak w `test.ipynb` (`images/...jpg` → `labels/...txt`, `p.stem + ".txt"`).
- Wczytanie obrazu: `torchvision.io.decode_image(path)` (zwraca `uint8 (3, H, W)`) albo `PIL.Image.open(path).convert("RGB")`.
- Resize: najprościej zwykły resize do 256×256 (`torchvision.transforms.v2.functional.resize` lub `F.interpolate`). Etykiety są **znormalizowane**, więc przy zwykłym resize nie wymagają żadnej zmiany. Kosztem jest zniekształcenie proporcji (1280×720 → 256×256). Letterbox zostaw na później.
- `DataLoader(ds, batch_size=..., shuffle=True, collate_fn=collate_fn, num_workers=...)`.

**Jak sprawdzić**
- `assert` kształtu i typu: `img.shape == (3, 256, 256)`, `img.dtype == torch.float32`, `0 <= img.min() <= img.max() <= 1`, `labels.shape[1] == 5`.
- **Wizualna kontrola** (najważniejsza): boxy mają leżeć na samochodach po resize. To wychwytuje pomylone `cx/cy`, zamienione osie i złe skalowanie.
- Sprawdź statystyki: ile obrazów ma 0 samochodów, średnia liczba samochodów na obraz, rozkład szerokości boxów (to przyda się do wyboru `S`).

**Pytania kontrolne**
- Dlaczego `collate_fn` jest potrzebny, a etykiety zostają listą?
- Co się stanie z boxami, jeśli przy resize zmienisz proporcje obrazu? Czy etykiety znormalizowane nadal są poprawne?

**Gotowe, gdy:** wizualizacja pokazuje poprawne boxy, a `DataLoader` zwraca batch bez błędów.

**Pułapki:** nie przemapowana klasa (zostaje `2` zamiast `0`), obrazy bez samochodów psujące statystyki, `num_workers > 0` na Macu bywa kapryśne (zacznij od 0).

---

## Etap 3 — Enkoder i dekoder siatki (`data.py`)

**Cel:** zamiana etykiet `(N, 5)` na tensor docelowy `(S, S, 6)` i z powrotem. To jest sedno YOLO: *która komórka odpowiada za który obiekt*.

**Co zrobić**
1. `encode(labels, S)` → `(S, S, 6)`: `[objectness, x, y, w, h, klasa]`.
2. `decode(grid, conf_thr)` → boxy `xyxy` znormalizowane + wyniki (scores).
3. Decyzja o kolizjach: co zrobić, gdy dwa samochody trafiają do tej samej komórki (v1 zostawia jeden). Zapisz wybraną regułę (np. większy box wygrywa).
4. Liczenie strat informacji: jaki odsetek obiektów gubisz przez kolizje przy `S = 8`. Jeśli dużo, rozważ `S = 16` (wtedy backbone ma stride 16).

**Jak to zrobić (wskazówki)**
- Komórka obiektu: `j = int(cx * S)`, `i = int(cy * S)`, przy `cx == 1.0` uważaj na indeks `S` (przytnij `min(..., S - 1)`).
- `x`, `y` w komórce to **przesunięcie względem komórki**: `cx * S - j`, `cy * S - i`, zakres 0–1. `w`, `h` zostaw jako ułamek całego obrazu.
- Dekoder odwraca to: `cx = (j + x) / S`, i tak dalej, a potem `xywhn_to_xyxy`.
- Indeksowanie siatki `grid[i, j]` (wiersz = oś y).

**Jak sprawdzić**
- **Test okrężny:** `decode(encode(labels))` ≈ `labels` dla obrazów bez kolizji. To jest najlepszy test, który wychwytuje zamienione `i/j` i błędne przesunięcia.
- Narysuj zdekodowane boxy na obrazie obok GT. Mają się pokrywać (poza obiektami utraconymi w kolizjach).
- Policz `objectness.sum()` względem liczby obiektów w etykiecie.

**Pytania kontrolne**
- Dlaczego sieć przewiduje przesunięcie w komórce, a nie bezwzględne współrzędne boxa? (Pytanie z początku, teraz odpowiedz własnymi słowami.)
- Skąd sieć „wie", która komórka ma zgłosić obiekt? (Z samego sposobu zbudowania tensora docelowego i funkcji straty.)
- Co tracisz przy kolizjach i jak `S` na to wpływa?

**Gotowe, gdy:** test okrężny przechodzi, a wizualizacja zdekodowanych boxów zgadza się z GT.

**Pułapki:** pomylone `i`/`j` (wiersz vs kolumna), `cx == 1.0`, różne zakresy `x/y` (komórka) i `w/h` (cały obraz).

---

## Etap 4 — Model (`model.py`)

**Cel:** prosta sieć konwolucyjna, która z `(B, 3, 256, 256)` robi `(B, 8, 8, 6)`.

**Co zrobić**
1. Napisz blok `Conv2d → BatchNorm2d → LeakyReLU`.
2. Backbone: kilka takich bloków ze **zmniejszaniem rozdzielczości** `256 → 8` (pięć razy ÷2, czyli stride 32), z rosnącą liczbą kanałów (np. 16 → 32 → 64 → 128 → 256).
3. Głowica: `Conv2d(kanały, 5 + C, kernel_size=1)`.
4. `forward`: przestaw osie z `(B, 6, 8, 8)` na `(B, 8, 8, 6)` (`permute`) i nałóż `sigmoid` na kanały, które mają zakres 0–1 (`objectness`, `x`, `y`, `w`, `h`).

**Jak to zrobić (wskazówki)**
- Zmniejszanie: `nn.MaxPool2d(2)` po bloku albo `Conv2d(..., stride=2)`. Zacznij od prostszego i policz, czy wychodzi `8×8`.
- Kontener `nn.Sequential` jak w `00_pytorch_warmup.ipynb` (klasa `NeuralNetwork`).
- Rozmiar wyjścia sprawdzisz prostym przejściem przez sieć `torch.zeros(1, 3, 256, 256)` i wypisaniem `shape` po każdym bloku.

**Jak sprawdzić**
- Test kształtu w `tests/test_model.py`: wejście `(2, 3, 256, 256)` → wyjście `(2, 8, 8, 6)`, wartości po `sigmoid` w `[0, 1]`.
- Liczba parametrów: `sum(p.numel() for p in model.parameters())` (zapisz w notatkach, to będzie punkt odniesienia dla modeli z Ultralytics).
- `loss.backward()` na sztucznej stracie (np. `out.mean()`) nie rzuca błędu, a gradienty nie są `None` ani `NaN`.

**Pytania kontrolne**
- Co robi jedna komórka siatki na wyjściu i skąd bierze informację (pole recepcyjne)?
- Po co `BatchNorm`, a po co `sigmoid` na wyjściu?

**Gotowe, gdy:** kształty się zgadzają, a przejście w przód i w tył działa na MPS/CPU.

**Pułapki:** `permute` zmienia tylko widok (nie kopiuje), brak `.to(device)` dla modelu lub danych, `sigmoid` na kanale klasy dla wielu klas (tam będzie `softmax` lub `BCE`).

---

## Etap 5 — Funkcja straty (`loss.py`)

**Cel:** stały sygnał uczący z trzech składowych: pozycja boxu, „czy tu jest obiekt", klasa.

**Co zrobić**
1. Napisz `yolo_loss(pred, target)`: oba `(B, S, S, 6)`.
2. Maska obiektów `obj = target[..., 0] == 1` (komórki z samochodem) i maska reszty `noobj`.
3. Składowe (styl YOLOv1):
   - **box**: MSE na `x`, `y` oraz `sqrt(w)`, `sqrt(h)`, tylko w komórkach z obiektem, razy `λ_coord` (ok. 5),
   - **objectness (obiekt)**: MSE między `pred objectness` a 1 w komórkach z obiektem,
   - **objectness (brak obiektu)**: MSE między `pred objectness` a 0 w pozostałych komórkach, razy `λ_noobj` (ok. 0,5),
   - **klasa**: MSE lub `BCE` w komórkach z obiektem (przy `C = 1` to przechodzi niemal bez znaczenia).
4. Zwróć sumę, podziel przez rozmiar batcha. Zwróć też składowe osobno (do logów).

**Jak to zrobić (wskazówki)**
- Indeksowanie maską: `pred[obj]` wyciąga tensor `(K, 6)` z komórek z obiektem.
- `F.mse_loss(a, b, reduction="sum")`.
- Dlaczego `λ_noobj < 1`: komórek bez obiektu jest dużo więcej, więc bez wagi zagłuszą resztę.
- Dlaczego `sqrt(w)`: błąd 5 px w małym boxie waży więcej niż w dużym (w v1 to wersja „na skróty" tego, co później da IoU-loss).

**Jak sprawdzić**
- **Test zerowy:** `yolo_loss(target, target) ≈ 0` (idealna predykcja daje zerową stratę).
- **Test kierunku:** stratę z losowych wag porównaj ze stratą po kilku krokach spadku gradientu na jednym batchu. Powinna maleć.
- **Test wartości przy starcie:** zapisz, jaką stratę ma nietrenowana sieć. To jest punkt odniesienia dla wykresu.
- Brak `NaN`/`inf` (przy `sqrt` dla `pred` ujemnych, ale po `sigmoid` jest ≥ 0, więc to się nie powinno zdarzyć, a `sqrt(0)` ma nieskończony gradient, więc dodaj małe `eps`).

**Pytania kontrolne**
- Dlaczego strata detekcji ma kilka składowych i czemu wagi `λ` są różne?
- Dlaczego liczymy stratę boxu tylko tam, gdzie jest obiekt?
- Czym różni się strata boxu v1 (MSE na `sqrt`) od IoU-loss? (Zostawiamy na Etap B3, ale już teraz zapisz hipotezę.)

**Gotowe, gdy:** testy zerowy i kierunku przechodzą, a składowe straty mają sensowne rzędy wielkości.

**Pułapki:** `sqrt` z zera i ujemnych, nie uśredniony loss (zależy od batcha), pomylona maska, `λ` wpisane odwrotnie.

---

## Etap 6 — Najważniejszy test: przetrenuj jeden batch (overfit)

**Cel:** udowodnić, że model + dane + strata są poprawne, zanim zaczniesz długi trening. To odpowiednik „sanity check" z etapu 5 (`--sanity`).

**Co zrobić**
1. Weź **jeden batch (8 obrazów)** i trenuj tylko na nim przez 200–500 kroków: `AdamW`, `lr ≈ 1e-3`, **bez augmentacji**.
2. Co 50 kroków wypisz składowe straty.
3. Na końcu zdekoduj predykcje (`decode` + własny `nms`) i narysuj je na tych samych 8 obrazach obok GT.

**Jak to zrobić (wskazówki)**
- Pętla jak w `00_pytorch_warmup.ipynb`: `pred = model(X)`, `loss = ...`, `loss.backward()`, `optimizer.step()`, `optimizer.zero_grad()`.
- Używaj `model.train()`, a przy podglądzie `model.eval()` i `torch.no_grad()`.

**Jak sprawdzić**
- Strata spada **blisko zera**, a narysowane boxy leżą na GT. Jeśli nie, szukaj błędu (kolejność poniżej).
- Kolejność diagnozy, gdy strata nie spada: (1) czy `zero_grad()` jest wołane, (2) czy dane i etykiety do siebie pasują (wizualizacja z Etapu 2 i 3), (3) czy enkoder jest poprawny (test okrężny), (4) czy `lr` nie jest za duży/za mały, (5) czy w modelu nie ma `NaN`. Pomocna jest lista kontrolna z Dodatku B w `PLAN.md`.

**Pytania kontrolne**
- Dlaczego przetrenowanie jednego batcha jest dobrym testem poprawności?
- Co by znaczyło, gdyby strata spadała, ale boxy leżały obok GT? (Błąd w dekoderze albo w enkoderze.)

**Gotowe, gdy:** strata prawie 0 i wizualizacja zgadza się z GT.

**Pułapki:** augmentacje włączone (model nie zdąży zapamiętać), `BatchNorm` w trybie `eval` na jednym batchu (zmienia wyniki), źle ustawiony `device`.

---

## Etap 7 — Trening (`train.py`)

**Cel:** pierwszy prawdziwy model na podzbiorze, uruchamiany z terminala jak `src/detection/train.py`.

**Co zrobić**
1. Napisz `src/mini_yolo/train.py` w tym samym stylu CLI: `--epochs`, `--batch`, `--lr`, `--device`, `--name`, `--seed`, `--fraction` (jeśli chcesz mniejszy podzbiór).
2. Pętla po epokach: trening, walidacja (strata na `val`), zapis `last.pt` i `best.pt` (najlepsza strata walidacyjna).
3. Logi do `runs/mini_yolo/<name>/` (np. plik CSV ze stratą i składowymi, jak `results.csv` w Ultralytics).
4. Wykres strat (train vs val) w notebooku, jak w `03_finetuning.ipynb`.
5. Pierwszy bieg na Macu na małym podzbiorze (kilka epok), potem dłuższy na PC (`--device 0`), kopiowanie wyników do `runs/pc/` jak w etapie 6.

**Jak to zrobić (wskazówki)**
- Zapis wag: `torch.save(model.state_dict(), path)`, odczyt `model.load_state_dict(torch.load(path))`.
- Ustaw `torch.manual_seed(seed)` (odtwarzalność).
- `device`: `mps` na Macu, `cuda` na PC (w `src/detection/train.py` to argument `--device`).
- Na PC odpal w `tmux`, jak poprzednie treningi.

**Jak sprawdzić**
- Strata walidacyjna maleje na początku. Gdy `train` spada, a `val` rośnie, to przeuczenie (więcej danych, augmentacje, mniejsza sieć).
- Wizualny podgląd predykcji na kilku obrazach `val` po treningu (Etap 8 da liczby).

**Pytania kontrolne**
- Czym różnią się `train` i `val` i po co potrzebujesz obu?
- Jak rozpoznać przeuczenie po wykresie?

**Gotowe, gdy:** masz zapisany `best.pt`, wykres strat i wpis w `notes/experiments.md` (hipoteza, parametry, wynik).

**Pułapki:** zapomniane `model.eval()`/`torch.no_grad()` w walidacji, mieszanie wag `best` i `last`, brak zapisu konfiguracji razem z wynikiem.

---

## Etap 8 — Inferencja i mAP (`predict.py`)

**Cel:** policzyć jakość sieci **tą samą metodą co modele Ultralytics**, żeby wyniki były porównywalne.

**Co zrobić**
1. `predict(model, images, conf_thr, iou_thr)`: przejście w przód → `decode` → własny `nms` → lista słowników `{"boxes", "scores", "labels"}`. To ma być **ten sam format** co zwraca `convert_predictions` w `eval_utils.py`: `boxes` w `xyxy` znormalizowane, `labels` typu `int64`.
2. Etykiety prawdy: `eval_utils.load_gt` (zwraca `xyxy` znormalizowane), a następnie zostaw tylko klasę samochodu.
3. `eval_utils.compute_map(preds, targets)` → mAP. Samochód ma w BDD id `2`, więc w predykcjach ustaw `labels = 2` (nie `0`), żeby zgadzało się z `load_gt`.
4. Wyciągnij **AP dla klasy samochód** z wyniku (`class_metrics=True` zwraca `map_per_class` oraz listę `classes`).
5. Porównaj z Ultralytics na tym samym zbiorze (te same obrazy `val`, ta sama klasa): wartość AP dla `car` jest w tabeli w `notes/experiments.md` (sekcja 6.2) dla modeli z etapów 5–6.

**Jak to zrobić (wskazówki)**
- `conf_thr` przy liczeniu mAP ustaw **nisko** (np. 0,001), bo mAP potrzebuje całej krzywej PR. Wysoki próg dasz do podglądu (np. 0,25).
- `compute_map` dopasowuje obrazy po nazwie (słowniki `{nazwa: dict}`), więc użyj `Path(...).stem` jako klucza.

**Jak sprawdzić**
- Sanity: model **nietrenowany** daje mAP ≈ 0, a **przetrenowany na jednym batchu** (Etap 6) bardzo wysoki mAP na tych samych obrazach.
- Porównanie dwóch implementacji: Twój `nms` vs `torchvision.ops.nms` w `predict` nie powinny zmienić wyniku mAP.
- Wynik samochodu z Ultralytics (np. `baseline_n_e30`) jako górna granica realności Twojego wyniku.

**Pytania kontrolne**
- Dlaczego do mAP potrzebny jest niski próg `conf`, a do podglądu wysoki?
- Co znaczy, że AP dla samochodów jest niższe niż w Ultralytics i skąd ta różnica (rozdzielczość 256 vs 640/960, mały model, prosty loss)?

**Gotowe, gdy:** masz mAP (i AP samochodu) dla swojego `best.pt` i wiersz porównawczy z modelami Ultralytics w `notes/experiments.md`.

**Pułapki:** `labels` w predykcjach i w GT muszą mieć ten sam id, boxy w pikselach zamiast znormalizowanych, brak sortowania po `scores`.

---

## Etap 9 — Analiza i szybkie ablacje części A

**Cel:** zrozumieć, co ogranicza Twoją sieć v1, zanim dołożysz coś nowego.

**Co zrobić (jedna zmiana naraz, każda jako wpis w `notes/experiments.md`)**
1. **Wartość `S`:** 8 vs 16 (zmiana stride backbone'u). Hipoteza: `S = 16` gubi mniej obiektów w kolizjach.
2. **Wagi strat:** `λ_coord` i `λ_noobj`.
3. **Augmentacja:** odbicie poziome (musisz sam odbić etykiety: `cx → 1 - cx`), potem zmiana jasności.
4. **Ilość danych:** 500 / 2000 / 8000 obrazów (krzywa jakości w zależności od liczby danych).
5. **Analiza błędów:** gdzie model zawodzi (małe samochody, obiekty przy krawędziach, tłum, noc), z galerią obrazów jak w etapie 7 głównego planu.

**Gotowe, gdy:** masz tabelę z wynikami ablacji i krótkim wnioskiem, co najbardziej poprawiło wynik.

---

# CZĘŚĆ B — Droga do nowoczesnego YOLO (jedna technika naraz)

Każdy krok to **osobny eksperyment** z hipotezą przed treningiem (jak w etapie 6 głównego planu). Porównuj zawsze z poprzednim wariantem na tych samych danych i tą samą metryką (`compute_map`).

## B1 — Wiele klas
- Zmień `C = 1` na `C = 8` lub `10`: klasa w tensorze docelowym jako **one-hot** (`torch.nn.functional.one_hot`), strata klasyfikacji `BCE` lub `cross_entropy` zamiast MSE.
- Użyj tych samych klas co w `data.yaml` (albo 8 klas z `data/yolo_merge`, jeśli tam są).
- **Sprawdź:** AP per klasa z `compute_map` (`class_metrics=True`), porównanie z tabelą per klasa z Ultralytics.

## B2 — Lepszy backbone
- Dołóż **bloki rezydualne** (skip connection), potem spróbuj gotowy **pretrenowany** backbone z `torchvision.models` (np. `resnet18(weights="DEFAULT")`, bez ostatnich warstw `avgpool`/`fc`) i nauczaj tylko głowicę, a potem całość.
- **Sprawdź:** czy transfer z ImageNet daje skok (jak fine-tuning z COCO w etapie 5), i ile parametrów/ms dokładasz.

## B3 — Strata oparta na IoU
- Zamiast MSE na `x, y, sqrt(w), sqrt(h)` użyj straty z **IoU**: `torchvision.ops.generalized_box_iou_loss` lub `complete_box_iou_loss`. Możesz też wykorzystać swoje `box_iou` z Etapu 1.
- Boxy dla straty musisz najpierw zdekodować do `xyxy` (Twój `decode`).
- **Sprawdź:** czy mAP@0.5:0.95 rośnie bardziej niż mAP@0.5 (IoU-loss poprawia dokładność lokalizacji).

## B4 — Wiele skal (neck: FPN/PAN)
- Wyjścia z kilku głębokości sieci (np. stride 8, 16, 32), połączone w górę ścieżką `upsample` + `cat`.
- Obiekt przypisujesz do skali według rozmiaru boxu.
- **Sprawdź:** AP dla małych samochodów (to główny zysk wielu skal).

## B5 — Głowica bez kotwic i „decoupled"
- Rozdziel gałęzie: osobna dla klasyfikacji (`BCE`, `F.binary_cross_entropy_with_logits`), osobna dla boxu. Zamiast jednego `objectness` użyj samych wyników klas (styl YOLOv8).
- **Przypisywanie etykiet:** zamiast „jedna komórka = jeden obiekt" przypisz kilka komórek blisko środka obiektu (*center sampling*), a docelowo zbliż się do dopasowania opartego na jakości predykcji.
- **Zajrzyj do kodu Ultralytics (czytaj, nie kopiuj):** `.venv/lib/python3.12/site-packages/ultralytics/utils/tal.py` (klasa `TaskAlignedAssigner`) i `ultralytics/utils/loss.py` (`v8DetectionLoss`, `BboxLoss`, `DFLoss`).
- **Sprawdź:** czy spada odsetek obiektów gubionych przez kolizje (policz jak w Etapie 3) i czy rośnie recall.

## B6 — Augmentacje i rozdzielczość
- Mozaika, przesunięcia/skala, zmiany HSV (patrz `ultralytics/data/augment.py`), potem większy obraz (np. 384 lub 512).
- **Sprawdź:** czy wnioski z etapu 6 głównego planu (rozdzielczość daje najwięcej) powtarzają się na Twojej sieci.

## B7 — Podsumowanie
- Tabela końcowa: Twoja sieć v1 → po każdym kroku B1–B6 → modele Ultralytics (`baseline_n_e30`, `s_e30`, `s_960_30k_e30`): mAP50-95, AP samochodu, parametry, ms/obraz, czas treningu.
- (Opcjonalnie) Podłącz swoją sieć do `04_live_predictions.ipynb` albo do API (`src/api/app.py`) przez adapter do formatu `{"boxes","scores","labels"}`, żeby zobaczyć ją na wideo obok modeli Ultralytics.
- Wnioski: które techniki dały najwięcej, a które prawie nic i dlaczego.

**Gotowe, gdy:** potrafisz bez notatek opisać drogę od piksela do boxa w swojej sieci i wyjaśnić, czym różni się od YOLO v1 i od YOLO z Ultralytics.

---

## Dodatek A — Kontrole poprawności (stosuj w każdym etapie)

| Co sprawdzasz | Jak |
|---|---|
| Kształty | `assert x.shape == (...)` po każdej transformacji; testy w `tests/` |
| Dane | wizualizacja boxów po resize i po enkodowaniu/dekodowaniu |
| Enkoder/dekoder | test okrężny `decode(encode(x)) ≈ x` |
| Strata | `loss(target, target) ≈ 0`; spadek na jednym batchu |
| Cały pipeline | przetrenowanie jednego batcha do prawie zerowej straty |
| Jakość | `compute_map` z `eval_utils.py`; porównanie z Ultralytics |
| Odtwarzalność | seed, zapis konfiguracji, wpis w `notes/experiments.md` |

## Dodatek B — Przydatne funkcje PyTorcha (ściąga)

- Warstwy: `nn.Conv2d`, `nn.BatchNorm2d`, `nn.LeakyReLU`, `nn.MaxPool2d`, `nn.Upsample`, `nn.Sequential`, `nn.ModuleList`.
- Tensory: `torch.stack`, `torch.cat`, `unsqueeze`/`[:, None]`, `permute`, `expand`, `clamp`, `torch.maximum`/`minimum`, `argsort`, `torch.where`, indeksowanie maską.
- Strata: `F.mse_loss`, `F.binary_cross_entropy_with_logits`, `F.cross_entropy`, `F.one_hot`.
- Boxy (do porównań z własnymi): `torchvision.ops.box_iou`, `nms`, `batched_nms`, `generalized_box_iou_loss`, `complete_box_iou_loss`.
- Dane: `torch.utils.data.Dataset`, `DataLoader` (`collate_fn`), `torchvision.io.decode_image`, `torchvision.transforms.v2`.
- Debug: `torch.isnan(x).any()`, `sum(p.numel() ...)`, `torch.no_grad()`, `model.eval()`/`model.train()`.

## Dodatek C — Szablon wpisu w dzienniku

Jak w `PLAN.md` (Dodatek A), a w tytule dopisz prefiks `mini-yolo`, np. `### EXP-M01 — mini-yolo v1, S=8, tylko samochody`. Zapisuj: hipotezę, `S`, `λ`, rozdzielczość, liczbę parametrów, mAP / AP samochodu, wniosek.
