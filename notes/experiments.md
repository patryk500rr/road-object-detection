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

### 5.2 Pierwszy właściwy trening (15 000 obrazów): hipoteza przed treningiem

**Planowane ustawienia:** `yolo26n`, `imgsz=640`, `epochs=30`, `batch=16` (docelowo 32 na RTX 3090), domyślne augmentacje i harmonogram lr, walidacja włączona, 10 klas, `name=baseline_n_e30`. To punkt odniesienia dla etapu 6, więc w tym biegu nie zmieniam nic poza tym, co wyżej.

**Rozmiar batcha: ustalenia**
- Obraz 640×360 ma 230 400 pikseli, czyli ok. 0,7 MB w uint8 (pierwotnie źle policzone 10× za dużo).
- Limitem jest pamięć GPU (VRAM, 24 GB w RTX 3090), a nie RAM. VRAM zajmują głównie aktywacje zapamiętane do propagacji wstecznej (rosną liniowo z batchem), do tego wagi, gradienty i stany optymalizatora; obraz wchodzi do sieci jako float i dopełniony do 640×640.
- Dane z logu na MPS: `batch=8` ≈ 3,2 GB. Skalowanie do 32 daje rząd kilkunastu GB. Po pierwszej epoce sprawdzę `nvidia-smi`.

**Liczebność klas w 15 000 obrazach train (obiekty / obrazy z klasą):**
car 153 175 / 14 836, traffic sign 51 068 / 12 214, traffic light 39 673 / 8 392, person 20 169 / 4 770, truck 6 449 / 4 072, bus 2 545 / 1 963, bike 1 607 / 958, rider 991 / 778, motor 600 / 470, **train 33 / 31**.

**Hipoteza:**
1. Największy wzrost AP względem baseline'u spodziewam się dla klas, w których baseline był słaby, a przykładów jest sporo: `traffic light` (0,05) i `person` (0,19). `bike` (0,07) i `motor` (0,02) też zyskają, ale mają tylko 600–1600 obiektów.
2. `rider` i `traffic sign` nie mają baseline'u (COCO ich nie zna), więc oceniam je tylko wartością bezwzględną i w kolejnych eksperymentach. Przewiduję, że `rider` będzie jedną z najsłabszych klas (991 obiektów, podobny do `person`).
3. `train` (33 obiekty w 31 obrazach) się nie nauczy: AP bliskie zera lub bardzo niestabilne.
4. Klasy `rider` nie eliminuję ani nie łączę z `person` przed tym biegiem. Decyzję o łączeniu podejmę w etapie 6, na podstawie wyniku.
5. Plateau mAP spodziewam się po ok. 20–30 epokach; jeśli krzywe wciąż rosną po 30, wydłużę trening.

**Kryteria sukcesu (ustalone przed treningiem):**
- Główne: mAP50-95 na 8 wspólnych klasach (porównywalnych z baseline'em 0,149) ≥ 0,30, czyli co najmniej dwukrotnie wyższe. *Próg to propozycja startowa, do skorygowania po zobaczeniu wyniku; zmianę zapiszę osobno.*
- Per klasa: AP wyższe niż w baseline dla person, car, truck, bus, motor, bike, traffic light.
- Zdrowie treningu: brak rozbieżności (val loss nie rośnie wyraźnie przy spadającym train loss), mAP rośnie przez większość epok.

**Wynik:** bieg `baseline_n_e30` (PC, RTX 3090, `batch=32`, 30 epok, ok. 36 min, ok. 72 s na epokę). Wagi i wykresy: `runs/pc/baseline_n_e30/` (poza gitem).

**Metryki końcowe** (log Ultralytics, 10 klas, cały val 2 001 obrazów; epoka 30, najlepsza epoka 29):

| Metryka | Wartość |
|---|---|
| mAP50-95 | 0,206 (najlepsza 0,207) |
| mAP50 | 0,390 |
| precision / recall | 0,608 / 0,369 |
| box_loss train / val | 1,983 / 1,972 |
| cls_loss train / val | 1,211 / 1,245 |

**AP50-95 per klasa** (Ultralytics, 2 001 obrazów) vs baseline COCO (torchmetrics, 500 obrazów). Protokoły się różnią, więc porównanie orientacyjne:

| Klasa | Baseline | Po treningu |
|---|---|---|
| person | 0,191 | 0,231 |
| rider | brak | 0,096 |
| car | 0,288 | 0,417 |
| truck | 0,215 | 0,346 |
| bus | 0,203 | 0,354 |
| train | brak GT | 0,000 (2 obiekty w val) |
| motor | 0,024 | 0,115 |
| bike | 0,070 | 0,103 |
| traffic light | 0,049 | 0,162 |
| traffic sign | brak | 0,247 |

**Ocena kryteriów:**
- **Główne: NIE spełnione.** Przybliżone mAP50-95 na klasach wspólnych: ok. 0,247 (średnia 7 klas z GT, bez `train`) lub ok. 0,216 (z `train` = 0); próg to 0,30. To szacunek z tabeli Ultralytics; dokładne porównanie na tych samych 500 obrazach i 8 klasach (torchmetrics) jest jeszcze do zrobienia. Progu nie zmieniam po fakcie.
- Per klasa: spełnione, wszystkie 7 klas powyżej baseline'u.
- Zdrowie treningu: spełnione, train i val loss spadają razem do końca, brak overfittingu.

**Hipoteza vs wynik:**
1. `traffic light` zyskał najwięcej wśród oczekiwanych (×3,3), ale `person` tylko +0,04 (słabiej, niż zakładałem). Zaskoczył `motor` (×4,8 przy ok. 600 obiektach).
2. `rider` jest najsłabszą klasą (0,096, poza `train`), `bike` tuż obok (0,103). Zgodnie z hipotezą.
3. `train`: AP = 0. Zgodnie z hipotezą, ale w val są tylko 2 obiekty, więc nic to nie dowodzi.
5. Plateau: tak. Przyrost mAP50-95 na epokę: 0,0017 (epoki 15–20), 0,0003 (20–25), 0,0005 (25–30). Uwaga: lr spadł pod koniec do ok. 0, więc spłaszczenie jest częściowo skutkiem harmonogramu lr, a nie tylko wyczerpania modelu.

**Diagnostyka:**
- To nie overfitting, tylko niedouczenie lub ograniczenie modelu i danych: obie straty są wciąż wysokie i bliskie sobie.
- Macierz pomyłek (znormalizowana po klasie prawdziwej): 36 % `rider` rozpoznawanych jako `person` i 25 % pominiętych; `truck` → `car` 31 %; `bus` → `car` 25 % i → `truck` 20 %; `bike` i `motor` mylone ze sobą, ok. 25–29 % tych klas pomijane; 34 % fałszywych alarmów to `car` (prawdopodobnie nieoznaczone odległe auta).
- Krzywa PR: `car` wysoko (AP50 = 0,70); `rider`, `motor`, `bike` nie przekraczają recall ≈ 0,6.

**Prawdopodobne przyczyny (hipotezy, niesprawdzone):** rozdzielczość 640 przy obrazach 1280×720 (małe obiekty: światła, znaki, odległe auta), mały model (`yolo26n`, 2,4 mln parametrów), 15 000 z 70 000 obrazów, mało przykładów `rider`/`motor`/`bike`. Próg 0,30 był moją propozycją bez empirycznego uzasadnienia i mógł być zbyt ambitny.

**Plan etapu 6 (po jednej zmiennej):**
1. `imgsz=960` (potem ewentualnie 1280); VRAM ma zapas (7 z 24 GB), czas epoki wzrośnie orientacyjnie ok. 2,25×.
2. `yolo26s` zamiast `n`.
3. Więcej danych (30 tys. lub 70 tys. obrazów), wymaga konwersji kolejnych etykiet.
4. Dłuższy trening lub inny harmonogram lr: niski priorytet.

**Do zrobienia:** porównanie `best.pt` z baseline'em na tych samych 500 obrazach i 8 klasach (kod `eval_utils`, bez mapowania COCO → BDD dla predykcji modelu).

### 6.2 `yolo26s`, imgsz=960: hipoteza przed treningiem

**Ustawienia:** `yolo26s`, `imgsz=960`, `epochs=30`, `batch=16` (efektywny 64 dzięki akumulacji gradientów, jak `batch=32` w `s_e30`), domyślne augmentacje i harmonogram lr, `name=s_960_e30`. Jedyna zmiana względem `s_e30` to rozdzielczość (batch tylko pod VRAM). Walidacja też działa przy 960. Odniesienie: `s_e30` (mAP50-95 = 0,260).

**Dane odniesienia (`s_e30`, AP50-95 na całym val, 10 klas):** car 0,460, bus 0,413, truck 0,405, traffic sign 0,326, person 0,290, traffic light 0,227, rider 0,165, bike 0,161, motor 0,155, train 0,000.

**Rozmiar obiektów (etykiety train, wysokość boxu przy obrazie 640×360 → 960×540):**

| Klasa | Mediana wysokości | Udział obiektów < 16 px |
|---|---|---|
| traffic sign | 9,4 → 14,1 px | 77 % → 57 % |
| traffic light | 10,1 → 15,2 px | 75 % → 53 % |
| car | 17,2 → 25,7 px | 47 % → 29 % |
| rider / motor / bike | 27–30 → 40–45 px | 20–27 % → 7–13 % |
| truck / bus | 34–36 → 51–54 px | ok. 20 % → ok. 10 % |

**Uzasadnienie:** w klasach `traffic sign`, `traffic light` i `car` większość obiektów ma przy 640 mniej niż 16 px wysokości, więc obraz zmniejszany z 1280 do 640 gubi szczegóły. Przy 960 udział takich obiektów spada z 75–77 % do 53–57 %.

**Hipoteza:**
1. mAP50-95 (10 klas) wzrośnie względem `s_e30` o co najmniej 0,02 (≥ 0,28).
2. Największy wzrost AP50-95 wystąpi w klasach z największym udziałem małych obiektów: `traffic light`, `traffic sign`, `car`.
3. Klasy `rider`, `motor`, `bike` zyskają **mniej** niż klasy z punktu 2. Ich obiekty są większe (mediana 27–30 px), więc wąskim gardłem jest raczej mała liczba przykładów i mylenie klas, a nie rozdzielczość. Jeśli te klasy zyskają równie dużo, hipoteza o wpływie rozmiaru się osłabia.
4. Czas biegu wyniesie ok. 2,2–2,5× czas `s_e30` (34 min → ok. 80–85 min), VRAM ok. 12 GB.
5. `train` nadal AP ≈ 0 (2 obiekty w val, bez wniosków).

**Kryteria sukcesu (przed wynikiem):**
- Główne: mAP50-95 (10 klas) ≥ 0,28.
- Per klasa: `traffic light` i `traffic sign` poprawiają się o ≥ 0,03 każda.
- Test hipotezy o rozmiarze: średni wzrost w `traffic light`/`traffic sign`/`car` większy niż w `rider`/`motor`/`bike`.
- Zdrowie treningu: brak rozbieżności train/val loss.

**Zastrzeżenia:** jedno ziarno na model, więc nie znamy szumu między biegami. Batch 16 zamiast 32 zmienia statystyki BatchNorm, więc mała część różnicy może wynikać z tego, a nie z rozdzielczości. Cel 0,30 na 8 klasach pozostaje nierozstrzygnięty do osobnego porównania.

**Wynik (częściowy, 5.12.2026):** bieg `s_960_e30` (PC, 30 epok, 4605 s ≈ 77 min): mAP50-95 = 0,3047 (najlepsza epoka 29: 0,3048), mAP50 = 0,5456, precision / recall = 0,654 / 0,492 (ostatnia epoka). Względem `s_e30` (0,2596) wzrost +0,045, więc kryterium głównego (≥ 0,28) spełnione, czas ok. 2,3× (prognoza 2,2–2,5×). Loss walidacyjny nadal spada (box 1,681, cls 1,041), bez objawów przeuczenia. 
**AP50-95 per klasa (log końcowej walidacji `best.pt`, cały val):**

| Klasa | `s_e30` (640) | `s_960_e30` | Δ |
|---|---|---|---|
| person | 0,290 | 0,347 | +0,057 |
| rider | 0,165 | 0,200 | +0,035 |
| car | 0,460 | 0,499 | +0,039 |
| truck | 0,405 | 0,455 | +0,050 |
| bus | 0,413 | 0,454 | +0,041 |
| train | 0,000 | 0,000 | 0 |
| motor | 0,155 | 0,246 | +0,091 |
| bike | 0,161 | 0,210 | +0,049 |
| traffic light | 0,227 | 0,261 | +0,034 |
| traffic sign | 0,326 | 0,376 | +0,050 |

**Ocena hipotezy:**
1. **Potwierdzona:** 0,3047 ≥ 0,28 (+0,045 względem `s_e30`, o +0,025 więcej niż próg).
2. **Nie potwierdzona w tej formie.** Największe przyrosty miały `motor` (+0,091), `person` (+0,057), `truck` i `traffic sign` (po +0,050). `traffic light` (+0,034) i `car` (+0,039) są wśród najmniejszych. Z trzech klas „małych obiektów" tylko `traffic sign` zyskał dużo.
3. **Obalona:** średni wzrost `rider`/`motor`/`bike` (+0,058) jest **większy** niż `traffic light`/`traffic sign`/`car` (+0,041), odwrotnie niż zakładałem. Rozdzielczość pomogła wszystkim klasom, a najbardziej `motor` i `bike`, więc wąskim gardłem nie była tylko liczba przykładów: obiekty o medianie 27–30 px (20–27 % poniżej 16 px) też zyskują na większej rozdzielczości. Hipoteza o samym rozmiarze obiektów jako wyjaśnieniu rozkładu przyrostu jest zbyt prosta.
4. Czas 4605 s ≈ 77 min (prognoza 80–85 min), `train` AP = 0.
**Kryteria:** główne (≥ 0,28) spełnione; `traffic light` ≥ +0,03 (+0,034) i `traffic sign` ≥ +0,03 (+0,050) spełnione; kryterium rozmiaru **niespełnione** (patrz wyżej); zdrowie treningu: loss walidacyjny spada do końca, bez rozbieżności.

### 6.3–6.6 Kolejka czterech biegów na PC (start 5.12.2026 ok. 17:55, bez nadzoru)

Wszystkie biegi są porównywane z **`s_e30`** (`yolo26s`, 640, 30 epok, `batch=32`, domyślne augmentacje, 10 klas, 15 000 obrazów train, val 2 001; mAP50-95 = 0,2596). Zmieniam w każdym biegu **jedną rzecz**. Wspólne ustawienia: `--device 0 --batch 32` (efektywny batch 64 dzięki `nbs=64`), `imgsz=640`, `seed=0`, domyślne augmentacje i lr, `close_mosaic=10`. Skrypt kolejki: `src/detection/queue_stage6.sh` (tmux `queue` na PC, logi `train_<name>.log`, porażka jednego biegu nie zatrzymuje reszty). Wyniki w `runs/detect/<name>` na PC.

| # | `name` | Zmiana względem `s_e30` | Szac. czas |
|---|---|---|---|
| 6.3 | `m_e30` | model `yolo26m` (`weights/yolo26m.pt`) | ok. 70–75 min (zmierzone: 3,8 it/s, ok. 2,1 min/epoka; VRAM 17,6 GB) |
| 6.4 | `s_e45` | 45 epok zamiast 30 | ok. 51 min |
| 6.5 | `s_merge_e30` | scalone klasy (8 klas), dane `data/yolo_merge/data.yaml` | ok. 34 min |
| 6.6 | `s_30k_e30` | 30 000 obrazów train zamiast 15 000, dane `data/yolo/data_30k.yaml` | ok. 65–70 min (2× więcej iteracji na epokę) |

Razem ok. 3 h 45 min, planowany koniec ok. 21:45. **`imgsz=1280` świadomie pominięty:** to ok. 4× koszt względem 640 (jeden bieg `s` 30 epok to ponad 2,5 h), co nie mieści się w budżecie 3–4 h. Do rozważenia na końcu etapu, razem z najlepszą kombinacją ustawień.

**Dane do 6.5 i 6.6** (skrypt `src/detection/make_datasets.py`): do 30k dodano 15 001 obrazów wylosowanych (stratyfikacja po `timeofday`, seed 42) spoza dotychczasowych 15 000, więc zbiór 30k zawiera pierwotne 15k (`train_extra_subset.txt` na liście). Scalanie klas: `rider` → `person`, `motor` + `bike` → `two-wheeler`; nowe id: 0 person, 1 car, 2 truck, 3 bus, 4 train, 5 two-wheeler, 6 traffic light, 7 traffic sign. Walidacja bez zmian (te same 2 001 obrazów). Sprawdzono, że do każdego obrazu istnieje etykieta (30 001 / 30 001 oraz 15 000 / 15 000 dla train 8-klasowego).

#### 6.3 `m_e30`: `yolo26m`, 640, 30 epok, `batch=32`: hipoteza
Przejście `n` → `s` dało ok. +0,05 mAP50-95 na tych samych danych, więc zakładam, że pojemność modelu nadal ogranicza wynik.
1. mAP50-95 ≥ 0,28 (wzrost ≥ 0,02 względem `s_e30`); typowy zakres, który przewiduję: 0,28–0,30.
2. Wzrost obejmie większość klas; największe bezwzględne przyrosty spodziewam się w klasach z umiarkowaną liczbą przykładów (`truck`, `bus`, `person`, `traffic light`). Rzadkie klasy (`rider`, `motor`, `bike`) zyskają mniej, bo ogranicza je liczba przykładów.
3. Czas ok. 70–75 min; ryzyko przeuczenia większe niż dla `s` (więcej parametrów, te same 15k obrazów): obserwuję, czy loss walidacyjny nie rośnie.
**Kryteria sukcesu:** mAP50-95 ≥ 0,28; AP wyższe niż `s_e30` w co najmniej 8 z 10 klas; brak rozbieżności train/val loss.
**Wynik:** bieg `m_e30` (PC, 30 epok, 3910 s ≈ 65 min; prognoza 70–75 min). mAP50-95 = **0,2906** (najlepsza epoka 30, `best.pt` = ostatnia), mAP50 = 0,525, precision / recall = 0,608 / 0,493. Względem `s_e30`: **+0,031**. Wyniki: `runs/pc/m_e30/`.

| Klasa | `s_e30` | `m_e30` | Δ |
|---|---|---|---|
| person | 0,290 | 0,324 | +0,034 |
| rider | 0,165 | 0,189 | +0,024 |
| car | 0,460 | 0,485 | +0,025 |
| truck | 0,405 | 0,447 | +0,042 |
| bus | 0,413 | 0,454 | +0,041 |
| train | 0,000 | 0,000 | 0 |
| motor | 0,155 | 0,220 | +0,065 |
| bike | 0,161 | 0,172 | +0,011 |
| traffic light | 0,227 | 0,252 | +0,025 |
| traffic sign | 0,326 | 0,363 | +0,037 |

**Ocena hipotezy:**
1. **Potwierdzona:** 0,2906 ≥ 0,28 (+0,031).
2. **Częściowo.** Wzrost obejmuje 9 z 10 klas (`train` bez zmian), największy dla `motor` (+0,065), `truck` (+0,042) i `bus` (+0,041). Rzadkie klasy nie zyskały systematycznie mniej: `motor` zyskał najwięcej, `bike` (+0,011) i `rider` (+0,024) najmniej. Hipoteza o „mniejszym zysku rzadkich klas" jest więc zbyt ogólna.
3. Czas 65 min (prognoza 70–75). Przeuczenia nie widać: loss walidacyjny cls spada do końca (0,987), mAP rośnie do ostatniej epoki. Model nie osiągnął jeszcze plateau przy 30 epokach.
**Kryteria:** mAP50-95 ≥ 0,28 spełnione; AP wyższe w 9 z 10 klas (≥ 8) spełnione; brak rozbieżności train/val spełnione.

#### 6.4 `s_e45`: `yolo26s`, 640, 45 epok, `batch=32`: hipoteza
W `s_e30` mAP50-95 rósł jeszcze w ostatnich epokach, a lr spada liniowo do końca biegu, więc przy dłuższym harmonogramie model ma więcej czasu na zbieżność.
1. mAP50-95 ≥ 0,275 (wzrost ≥ 0,015); typowy zakres: 0,27–0,285. Zysk mniejszy niż z dodania danych lub zmiany modelu.
2. Wzrost rozłożony dość równomiernie; brak wyraźnej przewagi rzadkich klas.
3. Brak przeuczenia: loss walidacyjny nie rośnie wyraźnie przy 45 epokach.
**Kryteria sukcesu:** mAP50-95 ≥ 0,275; loss walidacyjny nie rośnie. Jeśli wynik ≤ 0,265, wniosek: trening 30 epok był blisko plateau, a wąskim gardłem są dane lub model.
**Wynik:** bieg `s_e45` (PC, 45 epok, 3270 s ≈ 55 min). `best.pt` z epoki 34: mAP50-95 = **0,2636**; ostatnia epoka (45): 0,2583. Względem `s_e30` (0,2596): +0,004 (najlepsza) / −0,001 (ostatnia). Wyniki: `runs/pc/s_e45/`.

Per klasa (`best.pt`, epoka 34) względem `s_e30`: person 0,287 (−0,003), rider 0,168 (+0,003), car 0,462 (+0,002), truck 0,398 (−0,007), bus 0,417 (+0,004), motor 0,194 (+0,039), bike 0,152 (−0,009), traffic light 0,229 (+0,002), traffic sign 0,330 (+0,004), train 0.

**Ocena hipotezy:**
1. **Obalona:** najlepsze 0,2636 < 0,275, a nawet w przedziale „≤ 0,265", który w kryteriach oznaczał plateau. Dłuższy trening nie pomaga.
2. Zmiany per klasa są w granicach szumu (±0,01) poza `motor` (+0,039; klasa ma 95 obiektów w val, więc wynik niepewny).
3. Przeuczenie łagodne: mAP najwyższy w epoce 34, potem spada o ok. 0,005, a cls loss walidacyjny rośnie z minimum 1,066 do 1,072.
**Wniosek:** 30 epok było już blisko plateau dla `yolo26s` na 15 tys. obrazów; wąskim gardłem są dane, rozdzielczość i pojemność modelu, nie długość treningu. W kolejnych biegach zostaję przy 30 epokach.

#### 6.5 `s_merge_e30`: `yolo26s`, 640, 30 epok, 8 klas (scalone): hipoteza
`rider` jest mylony z `person`, a `motor` z `bike` (oba mają mało przykładów); scalenie usuwa tę pomyłkę, ale zmienia zadanie. **Ogólne mAP50-95 nie jest porównywalne z `s_e30`** (inny zestaw klas); porównuję klasy niezmienione oraz klasy scalone osobno.
1. Klasy niezmienione (`car`, `truck`, `bus`, `traffic light`, `traffic sign`): średni AP50-95 w granicach ±0,01 od `s_e30` (0,366 w `s_e30`: car 0,460, truck 0,405, bus 0,413, light 0,227, sign 0,326; średnia z pięciu).
2. `person` (z `rider`): AP50-95 ≥ 0,29 (wartość `person` w `s_e30`), bo znika konkurencja `person`/`rider`.
3. `two-wheeler` (`motor` + `bike`): AP50-95 ≥ 0,18 (w `s_e30`: motor 0,155, bike 0,161, średnia 0,158), czyli co najmniej +0,02.
4. Czas ok. 34 min (takie same obrazy i liczba iteracji jak w `s_e30`).
**Kryteria sukcesu:** punkty 1–3 spełnione. Jeśli `person` spadnie poniżej 0,28, scalenie `rider` z `person` jest szkodliwe (różny wygląd, rider na rowerze/motocyklu).
**Wynik:** bieg `s_merge_e30` (PC, 30 epok, 2041 s ≈ 34 min, 8 klas). mAP50-95 = 0,2872 (epoka 26; ostatnia 0,2863) na **8 klasach**, więc **nie porównywalne** z 0,2596. Wyniki: `runs/pc/s_merge_e30/`.

| Klasa | `s_e30` | `s_merge_e30` | Δ |
|---|---|---|---|
| person (+rider) | 0,290 | 0,291 | +0,001 |
| car | 0,460 | 0,461 | +0,001 |
| truck | 0,405 | 0,410 | +0,005 |
| bus | 0,413 | 0,408 | −0,005 |
| train | 0 | 0 | 0 |
| two-wheeler (motor+bike) | 0,155 / 0,161 (śr. 0,158) | 0,179 | +0,021 względem średniej |
| traffic light | 0,227 | 0,225 | −0,002 |
| traffic sign | 0,326 | 0,324 | −0,002 |

**Ocena hipotezy:**
1. **Potwierdzona:** średnia z pięciu niezmienionych klas 0,3656 vs 0,3662 w `s_e30` (Δ −0,0006, próg ±0,01).
2. **Granicznie potwierdzona:** `person` 0,291 ≥ 0,29 (praktycznie bez zmian, scalenie z `rider` mu nie szkodzi).
3. **Granicznie niespełniona:** `two-wheeler` 0,179 < 0,18 (próg), choć zysk względem średniej `motor`/`bike` wynosi +0,021 (czyli „co najmniej +0,02" spełnione). Scalenie dało umiarkowany zysk, a nie przełom.
4. Czas 34 min, zgodnie z prognozą.
**Wniosek:** scalenie `rider` → `person` nie szkodzi, a `motor`+`bike` zyskują ok. +0,02. To mały zysk w metryce za utratę rozróżnienia klas, więc decyzja o scalaniu zależy od zastosowania, nie od wyniku mAP.

#### 6.6 `s_30k_e30`: `yolo26s`, 640, 30 epok, 30 000 obrazów train: hipoteza
Rzadkie klasy ograniczają liczba przykładów (np. `rider` 991, `motor` 600 w 15k obrazach; po podwojeniu zbioru ok. 2×).
1. mAP50-95 ≥ 0,275 (wzrost ≥ 0,015); typowy zakres: 0,275–0,295.
2. Największe względne przyrosty w rzadkich klasach: `rider`, `motor`, `bike` ≥ +0,02 każda; klasy częste (`car`) prawie bez zmian (≤ +0,01).
3. `train` nadal ok. 0 (kilkadziesiąt obiektów w całym zbiorze, brak wniosków).
4. Czas ok. 65–70 min (938 iteracji na epokę zamiast 469); liczba epok bez zmian, więc łącznie 2× więcej kroków optymalizatora.
**Kryteria sukcesu:** mAP50-95 ≥ 0,275; `rider`, `motor`, `bike` średnio ≥ +0,02; zdrowe krzywe.
**Wynik:** bieg `s_30k_e30` (PC, 30 epok, 4185 s ≈ 70 min). `best.pt` (epoka 28): mAP50-95 = **0,2794** (ostatnia epoka 0,2777), mAP50 = 0,510. Względem `s_e30`: **+0,019**. Wyniki: `runs/pc/s_30k_e30/`.

| Klasa | `s_e30` (15k) | `s_30k_e30` | Δ |
|---|---|---|---|
| person | 0,290 | 0,297 | +0,007 |
| rider | 0,165 | 0,173 | +0,008 |
| car | 0,460 | 0,471 | +0,011 |
| truck | 0,405 | 0,435 | +0,030 |
| bus | 0,413 | 0,441 | +0,028 |
| train | 0,000 | 0,003 | +0,003 |
| motor | 0,155 | 0,228 | +0,073 |
| bike | 0,161 | 0,160 | −0,001 |
| traffic light | 0,227 | 0,244 | +0,017 |
| traffic sign | 0,326 | 0,343 | +0,017 |

**Ocena hipotezy:**
1. **Potwierdzona z małym zapasem:** 0,2794 ≥ 0,275 (+0,019, dolna część przewidywanego zakresu 0,275–0,295).
2. **Częściowo.** Średni przyrost `rider`/`motor`/`bike` = +0,027 (≥ +0,02), ale tylko dzięki `motor` (+0,073); `rider` +0,008 i `bike` −0,001 praktycznie bez zmian, więc kryterium „każda ≥ +0,02" niespełnione. `car` +0,011 (próg ≤ +0,01, minimalnie powyżej). Największe przyrosty: `motor`, `truck` (+0,030), `bus` (+0,028).
3. `train` nadal ≈ 0 (0,003), zgodnie z przewidywaniem.
4. Czas 70 min (prognoza 65–70).
**Wniosek:** podwojenie danych daje mniej niż rozdzielczość 960 (+0,045) i mniej niż model `m` (+0,031). `rider` i `bike` nie reagują na samo dołożenie przykładów, co sugeruje, że ograniczają je niejednoznaczność etykiet (rider vs person, bike vs motor) i rozmiar obiektów, a nie tylko liczba przykładów (to hipoteza, niesprawdzona).

**Co dalej po kolejce:** wybrać zmiany, które dały zysk (model, dane, długość, rozdzielczość 960), połączyć je w jednym biegu końcowym i dopiero wtedy ocenić cel 0,30 na 8 klasach (osobne porównanie z baseline'em COCO na 500 obrazach).

### Zestawienie etapu 6 (mAP50-95, 10 klas, val 2 001 obrazów; `s_merge_e30` na 8 klasach)

| Bieg | Zmiana względem `s_e30` | mAP50-95 | Δ | Czas |
|---|---|---|---|---|
| `baseline_n_e30` | `yolo26n` | 0,207 | −0,053 | 36 min |
| `s_e30` | punkt odniesienia (`yolo26s`, 640, 15k, 30 ep.) | 0,2596 | 0 | 34 min |
| `s_e45` | 45 epok | 0,2636 | +0,004 | 55 min |
| `s_30k_e30` | 30k obrazów | 0,2794 | +0,019 | 70 min |
| `m_e30` | `yolo26m` | 0,2906 | +0,031 | 65 min |
| `s_960_e30` | imgsz 960 | 0,3047 | +0,045 | 77 min |
| `s_merge_e30` | scalone klasy (8 klas) | 0,2872 | nie porównywalne | 34 min |
| `s_960_30k_e30` | imgsz 960 + 30k obrazów | **0,3184** | **+0,059** | 153 min |

Kolejność skuteczności pojedynczych zmian: rozdzielczość 960 > model `m` > więcej danych > dłuższy trening (bez efektu). Pierwotny cel 0,30 (na 8 klasach COCO) wymaga nadal osobnego porównania na 500 obrazach; na 10 klasach próg 0,30 przekroczyły oba biegi z rozdzielczością 960 (`s_960_e30` 0,3047 i `s_960_30k_e30` 0,3184).

### 6.7 `s_960_30k_e30`: bieg końcowy etapu 6 (start automatycznie po kolejce, 21:36)

Na polecenie użytkownika to ostatni bieg tej serii. Wybrałem połączenie dwóch zmian, które już pomogły osobno: imgsz 960 (`s_960_e30`: 0,3047, +0,045 względem `s_e30`) i 30 tys. obrazów (`s_30k_e30` miał już w epoce 17 mAP50-95 = 0,270, wobec ok. 0,250 dla `s_e30` w epoce 18; decyzja podjęta przed końcem tego biegu). Pominąłem większy model (`m`), bo `m` + 960 + 30k to ok. 5 h.

**Ustawienia:** `yolo26s`, `imgsz=960`, `epochs=30`, `batch=16` (efektywny 64, jak w `s_960_e30`), dane `data/yolo/data_30k.yaml` (30 000 obrazów train, val 2 001), domyślne augmentacje i lr, `seed=0`, `name=s_960_30k_e30`. Skrypt: `src/detection/queue_final.sh` (tmux `final` na PC, log `train_s_960_30k_e30.log`). Odniesienia: `s_960_e30` (0,3047; zmiana tylko: dane 15k → 30k) i `s_30k_e30` (zmiana tylko: 640 → 960).

**Hipoteza:**
1. mAP50-95 (10 klas) ≥ 0,32, czyli wzrost ≥ 0,015 względem `s_960_e30`; zakres, który przewiduję: 0,32–0,34. Efekty powinny się częściowo sumować, ale nie w pełni (część zysku z danych to poprawa małych obiektów, którą daje już rozdzielczość).
2. Największe przyrosty względem `s_960_e30` w rzadkich klasach (`rider`, `motor`, `bike`, `bus`, `truck`); `traffic light` i `traffic sign` zyskają mniej, bo rozdzielczość już im pomogła.
3. Czas ok. 150–160 min (2× więcej iteracji niż `s_960_e30`, 77 min); VRAM ok. 12 GB.
**Kryteria sukcesu:** mAP50-95 ≥ 0,32; wynik wyższy niż `s_960_e30` i `s_30k_e30`; zdrowe krzywe (loss walidacyjny nie rośnie).
**Wynik:** bieg `s_960_30k_e30` (PC, 30 epok, 9162 s ≈ 153 min; VRAM 12,7 GB; start 5.12 21:36, koniec 6.12 ok. 00:10). `best.pt` z epoki 22: mAP50-95 = **0,3184** (log końcowej walidacji: 0,319), mAP50 = 0,561, precision / recall (log) = 0,735 / 0,561; ostatnia epoka (30): 0,3138. Względem `s_960_e30` (0,3047): **+0,014**; względem `s_e30` (0,2596): **+0,059**. Wyniki: `runs/pc/s_960_30k_e30/`.

| Klasa | `s_e30` | `s_30k_e30` | `s_960_e30` | `s_960_30k_e30` | Δ vs `s_960_e30` |
|---|---|---|---|---|---|
| person | 0,290 | 0,297 | 0,347 | 0,353 | +0,006 |
| rider | 0,165 | 0,173 | 0,200 | 0,220 | +0,020 |
| car | 0,460 | 0,471 | 0,499 | 0,508 | +0,009 |
| truck | 0,405 | 0,435 | 0,455 | 0,477 | +0,022 |
| bus | 0,413 | 0,441 | 0,454 | 0,482 | +0,028 |
| train | 0 | 0,003 | 0 | 0 | 0 |
| motor | 0,155 | 0,228 | 0,246 | 0,270 | +0,024 |
| bike | 0,161 | 0,160 | 0,210 | 0,208 | −0,002 |
| traffic light | 0,227 | 0,244 | 0,261 | 0,275 | +0,014 |
| traffic sign | 0,326 | 0,343 | 0,376 | 0,392 | +0,016 |

**Ocena hipotezy:**
1. **Niespełniona, o włos:** 0,3184 < 0,32 (próg), wzrost względem `s_960_e30` = +0,014 < +0,015. Wynik jest poniżej przewidywanego zakresu 0,32–0,34.
2. **Potwierdzona w większości:** największe przyrosty względem `s_960_e30` są w `bus` (+0,028), `motor` (+0,024), `truck` (+0,022) i `rider` (+0,020), a `traffic light`/`traffic sign` zyskały mniej (+0,014 / +0,016), zgodnie z tym, że rozdzielczość już im pomogła. Wyjątek: `bike` (−0,002, jak w `s_30k_e30` praktycznie bez zmian).
3. **Potwierdzona:** czas 153 min (prognoza 150–160), VRAM 12,7 GB (prognoza ok. 12).
**Addytywność:** zysk 960 (+0,045) i zysk 30k (+0,019) dały razem +0,059, czyli ok. 92 % sumy (+0,064). Efekty są prawie addytywne, z niewielkim nakładaniem się.
**Kryteria:** mAP50-95 ≥ 0,32 **niespełnione** (0,3184); wynik wyższy niż `s_960_e30` i `s_30k_e30` **spełnione**; zdrowe krzywe: loss walidacyjny cls spada do końca (1,007), ale mAP osiąga maksimum w epoce 22 (po wyłączeniu mozaiki w epoce 21) i do końca spada o ok. 0,005, co wskazuje na łagodne przeuczenie przy 30 epokach.
**Wniosek:** to najlepszy model etapu 6 na 10 klasach. Cel 0,30 został przekroczony na 10 klasach przez oba biegi z rozdzielczością 960; na 8 klasach COCO nadal nie jest zmierzony.

### 6.8 Porównanie z baseline'em COCO: 8 klas wspólnych, 500 obrazów (domknięcie celu 0,30)

**Ustawienia:** te same 500 obrazów val co w etapie 4 (`random.Random(42).sample`), tylko 8 klas wspólnych z COCO (bez `rider` i `traffic sign`); w próbce nie ma `train`, więc średnia obejmuje **7 klas** (person, car, truck, bus, motor, bike, traffic light). Walidacja przez Ultralytics `model.val()` (`conf=0.001`, `iou=0.7`, `batch=16`), na PC (RTX 3090) przez endpoint API `/validate`. Zbiory: `data/val500_bdd8/` (etykiety BDD, dla modeli BDD) i `data/val500_coco8/` (etykiety COCO, dla `yolo26n` z COCO), skrypt `src/detection/make_val500.py`. Pełne wyniki (JSON): `runs/api_val/`. Każdy model w swojej rozdzielczości treningowej.

| Model | imgsz | mAP50-95 | mAP50 | Precision | Recall | Inferencja (ms/obraz, RTX 3090) |
|---|---|---|---|---|---|---|
| COCO `yolo26n` (bez treningu) | 640 | 0,1557 | 0,263 | 0,404 | 0,276 | 0,6 |
| `baseline_n_e30` | 640 | 0,2604 | 0,466 | 0,623 | 0,416 | 0,6 |
| `s_e30` | 640 | 0,3035 | 0,533 | 0,593 | 0,538 | 1,3 |
| `m_e30` | 640 | 0,3391 | 0,586 | 0,635 | 0,573 | 2,9 |
| `s_960_e30` | 960 | 0,3572 | 0,622 | 0,691 | 0,573 | 2,7 |
| **`s_960_30k_e30`** | 960 | **0,3622** | 0,626 | 0,673 | 0,600 | 2,7 |

AP50-95 per klasa:

| Model | person | car | truck | bus | motor | bike | traffic light |
|---|---|---|---|---|---|---|---|
| COCO `yolo26n` | 0,193 | 0,293 | 0,227 | 0,242 | 0,019 | 0,066 | 0,050 |
| `baseline_n_e30` | 0,236 | 0,424 | 0,377 | 0,409 | 0,124 | 0,085 | 0,168 |
| `s_e30` | 0,292 | 0,472 | 0,428 | 0,472 | 0,118 | 0,114 | 0,228 |
| `m_e30` | 0,329 | 0,497 | 0,448 | 0,526 | 0,165 | 0,153 | 0,256 |
| `s_960_e30` | 0,348 | 0,509 | 0,466 | 0,496 | 0,245 | 0,169 | 0,267 |
| `s_960_30k_e30` | 0,357 | 0,517 | 0,471 | 0,512 | 0,219 | 0,179 | 0,279 |

**Wnioski:**
- **Cel z etapu 5 (mAP50-95 ≥ 0,30 na klasach wspólnych) jest spełniony** przez `s_e30` (0,3035), `m_e30`, `s_960_e30` i `s_960_30k_e30` (0,3622, ponad 2,3× wartości baseline'u COCO). `baseline_n_e30` (0,2604) go nie osiąga: cel z etapu 5 został wtedy przekroczony dopiero w etapie 6.
- Baseline COCO policzony tą samą metodą (Ultralytics): **0,1557**; wcześniej z `torchmetrics`: 0,1485. Różnica ok. 0,007, więc oba narzędzia dają zbliżony wynik, a poniższe porównania są wiarygodne.
- Kolejność modeli w tej próbce zgadza się z kolejnością na pełnym val (10 klas, 2 001 obrazów), ale wartości są wyższe (np. 0,3622 vs 0,3184), bo zbiór jest inny (bez `rider` i `traffic sign`, które są trudne).
- **Szybkość:** `m` ma ok. 2,2× dłuższą inferencję niż `s` przy 640 (2,9 vs 1,3 ms), a `s` przy 960 ok. 2× dłuższą niż przy 640 (2,7 vs 1,3 ms). `s_960` i `m_e30` mają zbliżony czas (2,7 vs 2,9 ms), ale `s_960` jest dokładniejszy (0,357 vs 0,339), więc rozdzielczość jest tu lepszą inwestycją niż większy model.
- **Zastrzeżenia:** `motor` ma w próbce tylko 16 obiektów, `bike` 65, więc AP tych klas jest bardzo niepewne (np. `motor` 0,245 vs 0,219 między `s_960_e30` a `s_960_30k_e30` to szum). Czasy to pojedynczy pomiar z rozgrzewką i wliczonym ładowaniem pierwszego batcha.
