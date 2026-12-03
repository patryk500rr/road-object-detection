# Road Object Detection — plan projektu (YOLO + U-Net, PyTorch)

Projekt: wykrywanie pieszych, pojazdów i świateł na nagraniach z jazdy autem (**Część I — detekcja, YOLO**), a potem segmentacja sceny drogowej (**Część II — U-Net**). Dataset: **BDD100K**.

> Ten plik mówi **co** zrobić i **po co**. Nie zawiera gotowego kodu — to zadanie dla Ciebie. Jeśli utkniesz, najpierw zajrzyj do sekcji „Pułapki" przy danym etapie, potem do zasobów na końcu.

---

## 0. Jak korzystać z tego planu

Każdy etap ma ten sam układ:

- **Cel** — po co ten etap istnieje.
- **Co zrobić** — konkretne kroki, w kolejności.
- **Pytania kontrolne** — jeśli nie umiesz odpowiedzieć własnymi słowami, nie przechodź dalej. To jest sedno nauki.
- **Gotowe, gdy** — twarde kryterium zakończenia etapu.
- **Pułapki** — typowe miejsca, w których ludzie tracą godziny.

Czasy podane przy etapach to orientacyjne godziny pracy, nie doby.

## 1. Zasady pracy (żeby się nie pogubić)

1. **Jeden etap naraz.** Nie zaczynaj kolejnego, dopóki „Gotowe, gdy" nie jest spełnione.
2. **Zasada 30 minut.** Utknąłeś na jednym błędzie dłużej niż 30 min → zapisz w dzienniku, co próbowałeś, i dopiero wtedy szukaj pomocy. Samo spisanie problemu często go rozwiązuje.
3. **Jedna zmiana na eksperyment.** Zmieniasz rozmiar modelu *albo* augmentację *albo* learning rate — nigdy kilku naraz. Inaczej nie wiesz, co zadziałało.
4. **Dziennik eksperymentów od pierwszego dnia** (szablon na końcu). Każdy trening = jeden wpis: hipoteza, zmiana, wynik, wniosek.
5. **Najpierw mały i szybki, potem duży.** Każdy pipeline sprawdź najpierw na 8–64 obrazkach. Trening na pełnym zbiorze to ostatni krok, nie pierwszy.
6. **Najpierw pipeline, potem model.** W detekcji większość błędów siedzi w danych (zła konwersja boxów, pomylone klasy), nie w modelu. Zawsze wizualizuj dane *po* konwersji, zanim zaczniesz trening.
7. **Nie dotykaj zbioru testowego** do samego końca. Do decyzji używaj zbioru walidacyjnego (`val`).
8. **Commity często i małe.** Git to Twoja siatka bezpieczeństwa i historia nauki. Wiadomości w stylu „stage 3: konwersja BDD→YOLO działa".
9. **Odtwarzalność.** Ustaw seed, zapisuj konfigurację (hiperparametry, wersja datasetu, commit) razem z wynikiem.
10. **Notuj, czego nie rozumiesz.** Plik `notes/questions.md` — wracaj do niego po każdym etapie.

## 2. Struktura repozytorium (proponowana)

```
road-object-detection/
├── PLAN.md
├── README.md              # na koniec: opis projektu, wyniki, demo
├── requirements.txt       # zamroź po etapie 0
├── .gitignore
├── data/                  # NIE w gicie
│   ├── raw/               # pobrane zipy / rozpakowane oryginały BDD100K
│   └── yolo/              # dane po konwersji (images/, labels/, data.yaml)
├── src/
│   ├── detection/         # Część I: metryki, ewaluacja, trening (eval_utils.py, train.py)
│   └── segmentation/      # Część II: dataset, model U-Net, trening
├── notebooks/             # eksploracja, numerowane wg etapów (00_..., 01_..., 02_...)
├── weights/               # wagi modeli — NIE w gicie
├── notes/
│   ├── experiments.md     # dziennik eksperymentów
│   └── questions.md       # pytania „do doczytania"
├── runs/                  # wyniki treningów — NIE w gicie
└── tests/                 # małe testy (IoU, NMS, kształty U-Neta)
```

Pliki, które właśnie pobierasz, przenieś do `data/raw/` **po** zakończeniu pobierania (nie ruszaj plików `.crdownload`, dopóki Chrome je zapisuje).

## 3. Mapa projektu

| # | Etap | Czas | Rezultat |
|---|------|------|----------|
| **I** | **DETEKCJA (YOLO)** | | |
| 0 | Środowisko i szkielet repo | 1–2 h | działające `venv`, PyTorch widzi MPS |
| 1 | Rozgrzewka z PyTorch | 3–5 h | własna pętla treningowa na małym zadaniu |
| 2 | Teoria detekcji + metryki od zera | 6–10 h | własne IoU, NMS, mAP z testami |
| 3 | Dane: BDD100K, EDA, konwersja do YOLO | 6–10 h | zwizualizowany, zweryfikowany dataset |
| 4 | Baseline: pretrenowany YOLO bez treningu | 2–3 h | liczby odniesienia + lista porażek |
| 5 | Pierwszy fine-tuning | 3–5 h | pierwszy model, umiesz czytać wykresy |
| 6 | Eksperymenty kontrolowane | 10–15 h | tabela porównawcza z wnioskami |
| 7 | Analiza błędów | 4–6 h | wiesz, *gdzie i dlaczego* model zawodzi |
| 8 | Pod maską (architektura i loss) | 5–8 h | rozumiesz, co robi YOLO w środku |
| 9 | Wideo, tracking, demo | 4–6 h | film z detekcją i liczeniem obiektów |
| **II** | **SEGMENTACJA (U-NET)** | | |
| 10 | Teoria segmentacji i U-Net | 3–5 h | rozumiesz każdy blok architektury |
| 11 | Dane do segmentacji | 4–6 h | `Dataset` z synchronizowaną augmentacją |
| 12 | U-Net od zera | 5–8 h | model, który przechodzi test „overfit one batch" |
| 13 | Trening i metryki (mIoU) | 5–8 h | pierwszy sensowny wynik |
| 14 | Eksperymenty z segmentacją | 8–12 h | tabela porównawcza (loss, encoder, itd.) |
| 15 | Analiza błędów segmentacji | 3–5 h | confusion matrix, galeria błędów |
| 16 | Integracja: detekcja + segmentacja | 4–6 h | wspólne demo na wideo |
| 17 | Domknięcie projektu | 3–5 h | README, wyniki, wnioski |

---

# CZĘŚĆ I — Detekcja obiektów (YOLO)

## Etap 0 — Środowisko i szkielet repo

**Cel:** czysta, powtarzalna baza do pracy.

**Co zrobić**
1. Aktywuj `.venv` (został utworzony razem z repozytorium).
2. Zainstaluj zależności: `torch`, `torchvision`, `ultralytics`, `opencv-python`, `matplotlib`, `numpy`, `pandas`, `tqdm`, `jupyter`, `torchmetrics`, `tensorboard`. Zamroź wersje do `requirements.txt`.
3. Sprawdź, czy PyTorch widzi akcelerator Apple: `torch.backends.mps.is_available()`. Zrób prosty benchmark mnożenia dużych macierzy na `cpu` vs `mps`, żeby zobaczyć różnicę.
4. Załóż strukturę katalogów z sekcji 2 i pierwszy commit.
5. Przygotuj maszynę do cięższych treningów: własny PC z RTX 3090 (Linux, dostęp przez SSH) albo Colab/Kaggle — sprawdź GPU przez `nvidia-smi`.

**Pytania kontrolne**
- Czym różni się `device="cpu"`, `"mps"` i `"cuda"`? Co się dzieje, gdy tensor i model są na różnych urządzeniach?
- Dlaczego zamrażamy wersje bibliotek?

**Gotowe, gdy:** `import torch, ultralytics` działa w `.venv`, a Ty wiesz, na jakim urządzeniu będziesz trenować lokalnie.

**Pułapki:** instalacja `torch` poza `venv` (sprawdź `which python`); niektóre operacje na MPS nie są zaimplementowane — pomaga zmienna `PYTORCH_ENABLE_MPS_FALLBACK=1`.

---

## Etap 1 — Rozgrzewka z PyTorch

**Cel:** zanim dotkniesz detekcji, upewnij się, że rozumiesz mechanikę PyTorcha. Detekcja i segmentacja to te same klocki, tylko większe.

**Co zrobić**
1. Napisz **od zera, bez Lightning i bez gotowych trenerów**, pętlę treningową dla prostego klasyfikatora (np. CIFAR-10 lub MNIST): `Dataset` → `DataLoader` → `nn.Module` → loss → `optimizer.zero_grad()` / `backward()` / `step()` → ewaluacja.
2. Dodaj: wybór urządzenia, zapis i wczytanie checkpointu, wykres loss/accuracy (TensorBoard lub matplotlib).
3. Zrób test **„overfit one batch"**: model musi dojść do ~0 loss na jednym batchu. Jeśli nie umie — masz błąd w pipeline, nie w modelu. Będziesz tego używać w całym projekcie.
4. Sprawdź kształty tensorów na każdym kroku (`.shape`) i narysuj je na kartce.

**Pytania kontrolne**
- Co robi `loss.backward()`, a co `optimizer.step()`? Dlaczego `zero_grad()` jest potrzebne?
- Jaka jest różnica między `model.train()` a `model.eval()` i `torch.no_grad()`? Które warstwy zmieniają zachowanie?
- Jaki powinien być loss na początku treningu klasyfikatora na C klas (podpowiedź: logarytm)?
- Po co `DataLoader` ma `num_workers` i `shuffle`?

**Gotowe, gdy:** masz własną, działającą pętlę, a test overfit-one-batch przechodzi.

**Pułapki:** zapomniany `model.eval()` przy walidacji; brak `.to(device)` na danych; normalizacja obrazów inna w treningu i ewaluacji.

---

## Etap 2 — Teoria detekcji i metryki od zera

**Cel:** zrozumieć, *co* model przewiduje i *jak* ocenia się detekcję. Bez tego wykresy z treningu to tylko liczby.

**Co zrobić**
1. Przeczytaj/obejrzyj wprowadzenie do detekcji: różnica między klasyfikacją, detekcją, segmentacją; detektory dwuetapowe vs jednoetapowe; idea siatki i kotwic (anchors) vs podejścia *anchor-free*.
2. Przeczytaj oryginalną pracę **YOLOv1** — nawet jeśli dzisiejsze wersje wyglądają inaczej, to tam jest idea.
3. Zaimplementuj **od zera** (NumPy lub PyTorch):
   - konwersje formatów boxów: `xyxy` ↔ `xywh` ↔ znormalizowane `cxcywh`,
   - **IoU** (pojedyncza para i wersja macierzowa),
   - **NMS** (Non-Maximum Suppression),
   - **Precision/Recall** dla jednej klasy przy zadanym progu IoU,
   - **AP** (pole pod krzywą PR) i **mAP@0.5**, później **mAP@0.5:0.95**.
4. Napisz testy jednostkowe w `tests/` z ręcznie policzonymi przypadkami (boxy rozłączne, identyczne, zawarte jeden w drugim).
5. Porównaj swoje wyniki z `torchvision.ops.box_iou`, `torchvision.ops.nms` i `torchmetrics.detection.MeanAveragePrecision`. Różnice → szukaj błędu, aż się zgodzą.

**Pytania kontrolne**
- Co to jest IoU i dlaczego próg 0.5 vs 0.75 zmienia wynik?
- Co robi NMS i co się stanie, jeśli próg IoU w NMS ustawisz zbyt nisko / zbyt wysoko (pomyśl o tłumie pieszych)?
- Czym różni się *precision* od *recall* w detekcji? Co to jest FP, FN, TP w kontekście boxów?
- Jak powstaje krzywa PR i dlaczego mAP jest średnią po klasach?
- Czym jest `confidence` i jak próg confidence wpływa na precision/recall?

**Gotowe, gdy:** Twoje IoU/NMS/mAP zgadzają się z torchvision/torchmetrics na losowych danych, a Ty potrafisz wytłumaczyć mAP komuś bez wzoru.

**Pułapki:** boxy w pikselach vs znormalizowane; sortowanie detekcji po confidence przed liczeniem PR; każdy box GT może być dopasowany tylko raz.

---

## Etap 3 — Dane: BDD100K, EDA, konwersja do formatu YOLO

**Cel:** mieć poprawny, *zweryfikowany wzrokowo* dataset. To najważniejszy etap całej części I.

**Co zrobić**
1. Pobierz obrazy i etykiety detekcji BDD100K (rejestracja na stronie datasetu). Rozpakuj do `data/raw/`.
2. **Eksploracja (EDA)** w notebooku:
   - otwórz plik JSON etykiet i sam sprawdź jego strukturę (pola `name`, `attributes`, `labels`, `category`, `box2d`…),
   - policz klasy i ich częstość (wykres słupkowy) — **zweryfikuj faktyczne nazwy kategorii w pliku**, mogą się różnić między wersjami datasetu,
   - policz rozkład rozmiarów boxów (małe/średnie/duże) i liczbę obiektów na obraz,
   - rozkład atrybutów obrazu: pora dnia, pogoda, scena,
   - narysuj kilkanaście losowych obrazów z boxami.
3. **Konwersja do formatu YOLO:** jeden plik `.txt` na obraz, linia = `class cx cy w h` (znormalizowane do 0–1), struktura `images/{train,val,test}` + `labels/{train,val,test}`, plik `data.yaml` z listą klas. Zdecyduj, które klasy zostają, czy łączysz je (np. `rider` + `person`?) i *uzasadnij decyzję* w notatkach.
4. **Podział danych:** w paczce detekcyjnej `100k` etykiety są dostępne dla wszystkich trzech podziałów (train 70k / val 10k / test 20k), więc używaj oficjalnego podziału: `val` do decyzji, `test` **dopiero na końcu** (nie dotykaj do etapu 7). Do nauki wystarczy podzbiór 10–20 tys. obrazów treningowych — wylosuj go z ustalonym seedem, zachowując podobny rozkład pora-dnia/pogoda.
5. **Weryfikacja po konwersji:** napisz funkcję, która wczytuje obraz *i plik `.txt`* z powrotem i rysuje boxy. Obejrzyj minimum 30 losowych próbek. Policz, ile obrazów nie ma etykiet i ile boxów odrzuciłeś (np. zerowej szerokości).

**Pytania kontrolne**
- Dlaczego YOLO używa współrzędnych znormalizowanych i środka boxa zamiast rogów?
- Które klasy są najrzadsze i jak to wpłynie na trening? Jakie masz opcje?
- Czemu dzielimy po *obrazach*, a nie po boxach? Czy klatki z tego samego nagrania mogą trafić do train i dev jednocześnie — i czemu to problem (wyciek danych)?
- Jak wygląda rozkład rozmiarów świateł drogowych w porównaniu do samochodów i co to znaczy dla rozdzielczości wejściowej?

**Gotowe, gdy:** wizualna kontrola 30+ próbek *po konwersji* nie pokazuje przesuniętych/odwróconych boxów, a `data.yaml` jest gotowy.

**Pułapki:** zamienione osie (x/y, w/h); zła normalizacja (obrazy 1280×720, nie kwadrat); niezgodność indeksów klas między `data.yaml` a etykietami; ścieżki względne vs bezwzględne w `data.yaml`.

---

## Etap 4 — Baseline: pretrenowany YOLO bez treningu

**Cel:** poznać punkt odniesienia i zobaczyć, czego model *nie* umie, zanim zainwestujesz czas w trening.

**Co zrobić**
1. Pobierz wagi pretrenowane na COCO (najmniejszy wariant najnowszej wersji YOLO dostępnej w Ultralytics — sprawdź w dokumentacji).
2. Uruchom inferencję na kilkudziesięciu obrazach BDD. Klasy COCO (`person`, `car`, `traffic light`…) częściowo pokrywają się z Twoimi — zrób **mapowanie klas COCO → BDD** na papierze.
3. Policz mAP na zbiorze `val` używając pretrenowanego modelu (z mapowaniem lub tylko dla klas wspólnych).
4. Zapisz w dzienniku: które klasy działają, które nie, jak wypadają światła i noc.

**Pytania kontrolne**
- Dlaczego pretrenowany model nie ma klas `rider`/`traffic sign` w tej samej postaci co Twój dataset?
- Co to jest *transfer learning* i dlaczego fine-tuning zwykle bije trening od zera?

**Gotowe, gdy:** masz liczbę (mAP) i listę 5+ konkretnych obserwacji o słabościach baseline'u.

---

## Etap 5 — Pierwszy fine-tuning

**Cel:** przejść cały cykl dane → trening → ewaluacja i umieć **czytać** wyniki.

**Co zrobić**
1. Zacznij od sanity checku: trening na 16–32 obrazach przez wiele epok. Model powinien niemal idealnie je zapamiętać. Jeśli nie — wróć do etapu 3.
2. Pierwszy właściwy trening: najmniejszy model, `imgsz=640`, podzbiór treningowy z etapu 3, kilkanaście–kilkadziesiąt epok. Lokalnie na MPS, na własnym PC z GPU albo na Colab/Kaggle.
3. Przeczytaj katalog wyników treningu: `results.csv`, krzywe loss i metryk, krzywe PR/F1, macierz pomyłek, podglądy batchy (`train_batch*.jpg`, `val_batch*_pred.jpg`).
4. Wczytaj najlepszy checkpoint i zrób inferencję na kilku obrazach z `val`.
5. Uruchom **własny** kod mAP z etapu 2 na predykcjach i porównaj z liczbą raportowaną przez Ultralytics. Wyjaśnij różnice (np. progi, interpolacja).

**Pytania kontrolne**
- Co oznaczają trzy składowe lossu (box, cls, dfl) i które powinny spadać najszybciej?
- Czym różni się mAP50 od mAP50-95 i dlaczego ta druga jest niższa?
- Po czym poznasz **overfitting** na wykresach? A **underfitting**?
- Co pokazuje macierz pomyłek — i czym jest w niej „background"?
- Dlaczego `val_batch_pred` warto oglądać oczami, a nie tylko patrzeć na liczby?

**Gotowe, gdy:** masz model, który coś wykrywa, umiesz wytłumaczyć każdy plik z katalogu wyników i Twój mAP jest zbliżony do raportowanego.

**Pułapki:** `data.yaml` wskazujący złe ścieżki (model „trenuje" na zerze obrazów); zbyt duży `batch` na MPS (OOM); zbyt mało epok, żeby cokolwiek ocenić.

---

## Etap 6 — Eksperymenty kontrolowane

**Cel:** zbudować intuicję, *co* wpływa na wynik. Tu uczysz się najwięcej.

**Co zrobić** — każdy punkt to osobna seria runów, **zmieniasz jedną rzecz**, resztę trzymasz stałą. Wpisujesz wszystko do dziennika.
1. **Rozmiar modelu:** `n` vs `s` vs `m` (zysk w mAP vs czas treningu i FPS).
2. **Rozdzielczość:** `imgsz` 480 / 640 / 960 — jak wpływa na światła i małe obiekty?
3. **Pretrenowanie:** wagi COCO vs trening od zera (przy tym samym budżecie epok).
4. **Zamrażanie warstw:** trenowanie tylko głowy vs całej sieci.
5. **Augmentacje:** mozaika, skala, flip, HSV — wyłączaj/włączaj po kolei. Czy flip poziomy ma sens dla znaków i świateł? (pomyśl!)
6. **Learning rate i optymalizator**, harmonogram (cosine vs liniowy), liczba epok.
7. **Ilość danych:** 2k vs 5k vs 10k vs 20k obrazów — narysuj krzywą „wynik vs liczba danych".
8. **Klasy rzadkie:** co się dzieje z `train`/`motorcycle`/`rider`? Spróbuj zmniejszyć problem (np. scalenie klas, nadpróbkowanie) i zmierz efekt.

**Pytania kontrolne**
- Który czynnik dał największy zysk, a który najmniejszy? Czy to Cię zaskoczyło?
- Czy różnica 0.5 pkt mAP między dwoma runami jest istotna, czy to szum? Jak to sprawdzić (powtórz run z innym seedem)?
- Jaki jest kompromis dokładność ↔ szybkość i czego potrzebuje auto jadące 50 km/h?

**Gotowe, gdy:** masz tabelę eksperymentów (min. 12 runów) z wnioskami przy każdym i jednym akapitem podsumowania „co zadziałało i dlaczego".

**Pułapki:** zmienianie kilku rzeczy naraz; porównywanie runów o różnej liczbie epok; wybieranie najlepszego modelu po wyniku na zbiorze testowym.

---

## Etap 7 — Analiza błędów

**Cel:** przejść od „mAP = X" do „model myli się tu, bo…".

**Co zrobić**
1. **Dopiero teraz** użyj oficjalnego zbioru `val` (Twojego testu) dla najlepszego modelu z etapu 6.
2. Rozbij wynik: AP per klasa; per pora dnia (dzień/noc/świt); per pogoda; per rozmiar boxa (małe/średnie/duże).
3. Zrób **galerie błędów**: najpewniejsze fałszywe alarmy (FP), pominięte obiekty (FN), złe klasy, słabe lokalizacje. Obejrzyj po 30 sztuk każdego typu.
4. Skategoryzuj błędy (np. „zasłonięty pieszy", „światło w oddali", „odbicie w szybie", „błąd etykiety") i policz udział każdej kategorii.
5. Zbadaj próg confidence: narysuj krzywą precision/recall vs próg i wybierz próg operacyjny dla scenariusza „asystent kierowcy" — uzasadnij wybór.
6. Sprawdź, czy część „błędów" to w rzeczywistości błędy w etykietach BDD.

**Pytania kontrolne**
- Dlaczego światła/znaki wypadają gorzej niż samochody? Co mogłoby to poprawić?
- Co jest groźniejsze w aucie: FN czy FP? Jak to wpływa na wybór progu?
- Które 2–3 zmiany dałyby największy zysk, gdybyś miał jeszcze tydzień?

**Gotowe, gdy:** masz raport z liczbami i obrazkami, który wskazuje 3 główne źródła błędów i pomysły na ich redukcję.

---

## Etap 8 — Pod maską: architektura i loss

**Cel:** przestać traktować YOLO jak czarną skrzynkę. Ultralytics to PyTorch — wszystko da się obejrzeć.

**Co zrobić**
1. Wypisz architekturę załadowanego modelu (`print`/`summary`). Zidentyfikuj: **backbone**, **neck** (łączenie skal, FPN/PAN), **head** (warstwa `Detect`). Policz parametry i FLOPs.
2. Narysuj na kartce przepływ danych: obraz 640×640 → mapy cech w kilku skalach → predykcje. Ile komórek siatki w każdej skali? Ile wartości wychodzi na komórkę?
3. Przeczytaj w kodzie źródłowym Ultralytics: jak wyjście sieci jest dekodowane do boxów, gdzie odbywa się NMS, jak działa **przypisanie etykiet** (assigner) i z czego składa się loss (box/IoU-loss, klasyfikacja, DFL).
4. Przeczytaj o różnicach: anchor-based (YOLOv3/v5) vs anchor-free (nowsze wersje).
5. **Zadanie rozszerzone (opcjonalne, ale bardzo pouczające):** zaimplementuj **mini-YOLO w stylu v1** w czystym PyTorchu na bardzo małym zbiorze (np. same samochody, 1–2 klasy, 256×256): prosty backbone, siatka S×S, własny loss (box + objectness + klasa), własny dekoder i NMS. Nie musi być dokładny — ma *działać* i pokazać, jak z tensora powstają boxy.
6. **Opcjonalnie:** porównaj z detektorem dwuetapowym z `torchvision` (np. Faster R-CNN z lekkim backbone) na tym samym mini-zbiorze: dokładność vs szybkość.

**Pytania kontrolne**
- Co dokładnie przewiduje jedna komórka siatki? Skąd model wie, *która* komórka odpowiada za dany obiekt?
- Po co jest neck i dlaczego potrzebne są różne skale?
- Dlaczego loss detekcji ma kilka składowych i czym różni się IoU-loss od zwykłego MSE na współrzędnych?
- Gdzie w pipeline dzieje się NMS: w treningu, w inferencji, czy w obu?

**Gotowe, gdy:** potrafisz bez zaglądania w notatki narysować i opisać drogę od piksela do boxa, a (opcjonalnie) Twój mini-YOLO wykrywa cokolwiek na zbiorze treningowym.

---

## Etap 9 — Wideo, tracking i demo

**Cel:** zamienić model w coś, co da się pokazać.

**Co zrobić**
1. Przygotuj klip (własne nagranie z jazdy lub klip BDD). Przetwarzaj go klatka po klatce (OpenCV): wczytaj → inferencja → narysuj boxy → zapisz.
2. Zmierz **FPS** (z podziałem na czas inferencji i czas rysowania). Sprawdź wpływ `imgsz`, rozmiaru modelu, `half` precision.
3. Włącz **tracking** (ByteTrack/BoT-SORT dostępne w Ultralytics) — nadaj obiektom stałe ID między klatkami.
4. Dodaj logikę aplikacyjną: licznik pieszych/aut, które przekroczyły linię; kolor światła (zanalizuj kolor wnętrza boxa świateł, np. w HSV, albo użyj atrybutu `trafficLightColor` z BDD do wytrenowania małego klasyfikatora).
5. Wyeksportuj model do ONNX i porównaj prędkość inferencji.
6. Nagraj krótki film demo (30–60 s).

**Pytania kontrolne**
- Dlaczego detekcja na wideo „migocze" i jak tracking to naprawia?
- Co to jest ID switch i jak go rozpoznasz?
- Co ogranicza FPS na Twoim sprzęcie — model, kodowanie wideo, rysowanie?

**Gotowe, gdy:** masz film demo z boxami, ID obiektów i przynajmniej jednym licznikiem, oraz tabelkę FPS.

---

# CZĘŚĆ II — Segmentacja semantyczna (U-Net)

> W części I każdy obiekt dostawał prostokąt. Teraz każdy **piksel** dostaje klasę (jezdnia, chodnik, niebo, samochód…). Pipeline jest podobny, ale inne są dane, model, loss i metryki.

## Etap 10 — Teoria segmentacji i U-Net

**Cel:** zrozumieć, dlaczego U-Net wygląda tak, jak wygląda, *zanim* zaczniesz go pisać.

**Co zrobić**
1. Przeczytaj pracę **U-Net** (Ronneberger i in., 2015) oraz krótko o **FCN**. Skup się na rysunku architektury.
2. Zrozum różnice: segmentacja semantyczna vs instancji vs panoptyczna.
3. Zrozum bloki: konwolucje 3×3 + aktywacja, *downsampling* (max-pool / stride), *upsampling* (transposed convolution vs interpolacja + conv), **skip connections** z konkatenacją.
4. Na kartce wylicz **kształty tensorów** w każdym punkcie U-Neta dla wejścia np. 3×256×512 i 4 poziomów. Ile kanałów po konkatenacji skipa?
5. Poznaj metryki: pixel accuracy, **IoU per klasa**, **mIoU**, współczynnik **Dice**; i losy: cross-entropy (z wagami klas i `ignore_index`), Dice loss, focal loss.

**Pytania kontrolne**
- Po co skip connections? Co gubi sieć enkoder-dekoder bez nich?
- Dlaczego pixel accuracy jest złą metryką, gdy 40% pikseli to jezdnia, a 0.1% to piesi?
- Czym różni się IoU w detekcji (box) i w segmentacji (maska)?
- Co się stanie z wymiarami, jeśli rozmiar wejścia nie dzieli się przez 2^liczba_poziomów?

**Gotowe, gdy:** masz na kartce schemat U-Neta z kształtami i potrafisz go wytłumaczyć.

---

## Etap 11 — Dane do segmentacji

**Cel:** poprawny `Dataset` zwracający parę (obraz, maska) i poprawnie wizualizujący wyniki.

**Co zrobić**
1. Pobierz z BDD100K podzbiór z **maskami segmentacji semantycznej** (ok. 10 tys. obrazów; osobne archiwa obrazów i etykiet — sprawdź na stronie datasetu, które dokładnie). Zwróć uwagę na podział train/val i dostępność etykiet testowych.
2. **EDA:** sprawdź format masek (PNG, wartości pikseli = ID klas), znajdź wartość „ignore" (255?), policz **częstość klas na poziomie pikseli**, narysuj wykres. Przygotuj paletę kolorów i funkcję rysowania maski nałożonej na obraz.
3. Zdecyduj o zestawie klas (np. wszystkie 19, albo zredukowane: jezdnia / chodnik / pojazd / człowiek / niebo / reszta) i **uzasadnij** wybór — na start redukcja ułatwia debugowanie.
4. Napisz `Dataset` (PyTorch): wczytanie, **zmniejszenie rozdzielczości** (np. do 256×448 lub 360×640), konwersja do tensorów, normalizacja. Maska musi być typu `long` i **skalowana najbliższym sąsiadem** (nie interpolacją!).
5. **Augmentacje synchronizowane:** ta sama losowa transformacja musi trafić do obrazu i maski (flip, crop, skala, zmiana jasności tylko na obrazie). Zdecyduj, czy zrobisz to ręcznie, czy biblioteką — i zrozum, czemu inaczej się nie da.
6. Wizualna kontrola: 20+ par (obraz, maska) *po* augmentacjach.

**Pytania kontrolne**
- Czemu maski skaluje się interpolacją „nearest"? Co się stanie przy bilinearnej?
- Co oznacza `ignore_index` i które piksele nim oznaczysz?
- Które transformacje wolno stosować tylko do obrazu, a które do obu?

**Gotowe, gdy:** `DataLoader` zwraca batch `[B,3,H,W]` i `[B,H,W]`, a wizualizacja pokazuje maskę idealnie pasującą do obrazu.

**Pułapki:** maska jako `float`; niezsynchronizowany flip; zmiana typu/zakresu wartości maski przy resize; różne rozmiary obrazu i maski.

---

## Etap 12 — U-Net od zera

**Cel:** zbudować architekturę własnymi rękami i udowodnić, że działa.

**Co zrobić**
1. Napisz klasę `DoubleConv`, bloki w dół i w górę oraz całą sieć U-Net jako `nn.Module`. Parametry: liczba kanałów wejściowych, liczba klas, bazowa szerokość (np. 32 zamiast oryginalnych 64 — lżej dla Maca).
2. **Test kształtów:** losowy tensor na wejściu → wyjście `[B, C, H, W]`. Test jednostkowy w `tests/`.
3. Policz liczbę parametrów i porównaj z obliczeniami z kartki.
4. **Test „overfit one batch"** na 1–2 obrazach: loss musi spaść niemal do zera, a predykcja pokrywać maskę. Jeśli nie — debuguj *teraz*.
5. Sprawdź **loss początkowy**: przy losowych wagach powinien być bliski ln(C). Jeśli nie jest, coś jest nie tak.
6. Zdecyduj o `BatchNorm`, `padding` (same vs valid — czym się to różni od oryginalnej pracy?) i sposobie upsamplingu; zapisz decyzje w notatkach.

**Pytania kontrolne**
- Jak dobierasz liczbę poziomów i szerokość? Co daje, a co kosztuje większy U-Net?
- Czemu oryginalny U-Net z papieru zwraca mniejszą maskę niż wejście, a nowoczesne implementacje zwykle nie?
- Co robi `BatchNorm` i czemu przy małym batchu bywa kłopotliwy?

**Gotowe, gdy:** model przechodzi test kształtów oraz overfit-one-batch.

---

## Etap 13 — Trening i metryki (mIoU)

**Cel:** pierwszy sensowny wynik i **własna** implementacja metryk.

**Co zrobić**
1. Pętla treningowa z etapu 1 rozszerzona o segmentację: `CrossEntropyLoss` z `ignore_index`, optymalizator (np. Adam/AdamW), harmonogram LR, zapis najlepszego checkpointu.
2. **Własne metryki:** zaimplementuj **macierz pomyłek** akumulowaną po całym zbiorze walidacyjnym, z niej IoU per klasa, mIoU i pixel accuracy. Uwaga: **mIoU liczy się z zsumowanej macierzy**, a nie jako średnia z per-batch IoU — zrozum, czemu.
3. Porównaj z `torchmetrics` (np. `MulticlassJaccardIndex`) — wyniki mają się zgadzać.
4. Logowanie do TensorBoard: loss train/val, mIoU, i **podglądy** (obraz | prawda | predykcja) co kilka epok.
5. Pierwszy pełny trening na małej rozdzielczości. Zapisz wynik bazowy w dzienniku.

**Pytania kontrolne**
- Dlaczego model uczy się najpierw jezdni i nieba, a dopiero potem pieszych?
- Co mówi mIoU, czego nie mówi pixel accuracy?
- Czy loss i mIoU zawsze poruszają się razem? Skąd bierze się rozbieżność?

**Gotowe, gdy:** masz krzywe uczenia, podglądy predykcji i mIoU zgodne z torchmetrics.

**Pułapki:** `softmax` przed `CrossEntropyLoss` (ona robi to sama); etykiety `255` w macierzy pomyłek; liczenie metryk na obrazach w trybie `train()`.

---

## Etap 14 — Eksperymenty z segmentacją

**Cel:** zrozumieć wpływ elementów układanki — znów po jednej zmianie.

**Co zrobić**
1. **Funkcja straty:** CE vs CE z wagami klas vs Dice vs CE+Dice vs focal. Co robią z klasami rzadkimi?
2. **Rozdzielczość** wejścia.
3. **Architektura:** liczba poziomów, bazowa szerokość, transposed conv vs interpolacja, BatchNorm vs GroupNorm.
4. **Enkoder pretrenowany:** zastąp enkoder U-Neta ResNetem z `torchvision` (wagi ImageNet) i porównaj z U-Netem od zera — to klasyczny sposób na duży skok jakości.
5. **Augmentacje.**
6. **Ilość danych** i długość treningu.

**Pytania kontrolne**
- Czy Dice poprawiło IoU rzadkich klas kosztem klas dużych?
- Ile daje pretrenowany enkoder i dlaczego?
- Co jest w tej tabeli *prawdziwą* przyczyną różnic — a co szumem?

**Gotowe, gdy:** masz tabelę min. 8 runów z wnioskami.

---

## Etap 15 — Analiza błędów segmentacji

**Co zrobić**
1. Najlepszy model uruchom na oficjalnym zbiorze `val` (Twój test).
2. IoU per klasa, znormalizowana macierz pomyłek — które klasy się mylą (np. `sidewalk` ↔ `road`, `rider` ↔ `person`)?
3. Galeria najgorszych obrazów; analiza **granic obiektów** vs wnętrz; wpływ pory dnia i pogody; małe vs duże obiekty.
4. Zdecyduj, które klasy są „niezaliczone" i dlaczego (rzadkość? rozmiar? niejednoznaczność?).

**Pytania kontrolne**
- Które błędy to wina modelu, a które etykiet?
- Co poprawiłoby wynik: więcej danych, wyższa rozdzielczość, inny loss, inny enkoder?

**Gotowe, gdy:** masz raport z liczbami i obrazkami.

---

## Etap 16 — Integracja: detekcja + segmentacja

**Cel:** połączyć obie części w jedno demo — to pokazuje, że rozumiesz, co każda z nich daje.

**Co zrobić**
1. Uruchom oba modele na tym samym klipie wideo.
2. Wymyśl i zaimplementuj **jedną** regułę łączącą wyniki, np.:
   - oznacz pieszych, których box nachodzi na maskę **jezdni**, jako „na drodze",
   - ignoruj detekcje samochodów całkowicie poza obszarem drogi/chodnika (czy to ma sens?),
   - nałóż półprzezroczystą maskę segmentacji i boxy na jednym obrazie.
3. Zmierz łączny FPS i zastanów się, co zoptymalizować.

**Pytania kontrolne**
- Co daje segmentacja, czego nie daje detekcja (i odwrotnie)?
- Jaki jest koszt uruchamiania dwóch modeli i jak byś go zmniejszył (jeden wspólny enkoder?)?

**Gotowe, gdy:** masz film, na którym obie informacje są widoczne i użyte w co najmniej jednej regule.

---

## Etap 17 — Domknięcie projektu

**Co zrobić**
1. `README.md`: cel, dataset, instrukcja uruchomienia, tabele wyników z obu części, 3–4 najlepsze obrazki, demo.
2. Uporządkuj repo: usuń martwy kod, sprawdź, że `requirements.txt` jest aktualny, a testy przechodzą.
3. Napisz „retrospektywę" (1 strona): czego się nauczyłeś, co poszło źle, co zrobiłbyś inaczej, jakie są następne kroki (np. detekcja instancji, segmentacja panoptyczna, YOLO-seg, transformery typu DETR/SegFormer, dane z innego miasta).

**Gotowe, gdy:** ktoś obcy może sklonować repo, zrozumieć projekt i odtworzyć wynik.

---

## Dodatek A — Szablon wpisu w dzienniku eksperymentów

Skopiuj do `notes/experiments.md` dla każdego runu:

```
### EXP-XXX — krótki tytuł
- Data / commit:
- Hipoteza: (co myślisz, że się stanie i dlaczego)
- Zmiana względem poprzedniego runu: (JEDNA rzecz)
- Konfiguracja: model, imgsz, epoki, batch, lr, augmentacje, seed, rozmiar danych
- Czas treningu / urządzenie:
- Wynik: mAP50 / mAP50-95 / mIoU / FPS (ew. per klasa)
- Wniosek: (czy hipoteza potwierdzona? co dalej?)
- Ścieżka do runu / checkpointu:
```

## Dodatek B — Debugowanie: lista kontrolna, gdy „nic nie działa"

1. Czy dane są poprawne? (wizualizacja *po* całym przetwarzaniu — to pierwszy podejrzany)
2. Czy model przechodzi overfit-one-batch? Jeśli nie, problem jest w kodzie, nie w hiperparametrach.
3. Czy loss początkowy ma sensowną wartość?
4. Czy etykiety i predykcje mają ten sam format (kolejność klas, normalizacja, typ danych)?
5. Czy model jest w odpowiednim trybie (`train`/`eval`) i na właściwym urządzeniu?
6. Czy learning rate nie jest ekstremalny? Spróbuj go zmniejszyć 10×.
7. Czy pomogłoby zmniejszenie problemu (mniej danych, mniej klas, mniejsze obrazy)?

## Dodatek C — Zasoby

**Prace**
- BDD100K: https://arxiv.org/abs/1805.04687 (dokumentacja: https://doc.bdd100k.com/)
- YOLOv1 — *You Only Look Once*: https://arxiv.org/abs/1506.02640
- U-Net: https://arxiv.org/abs/1505.04597
- Focal Loss (RetinaNet): https://arxiv.org/abs/1708.02002

**Dokumentacja i kursy**
- Ultralytics: https://docs.ultralytics.com
- PyTorch Tutorials: https://pytorch.org/tutorials
- Andrej Karpathy, *A Recipe for Training Neural Networks*: https://karpathy.github.io/2019/04/25/recipe/ — przeczytaj przed etapem 5 i wracaj w razie kłopotów.
- Stanford CS231n — wykłady o detekcji i segmentacji.

**Hasła do wyszukania, gdy czegoś nie rozumiesz:** *IoU, NMS, mAP, anchor-free detection, FPN, DFL, CIoU loss, task-aligned assigner, mosaic augmentation, transposed convolution, skip connection, Dice coefficient, confusion matrix mIoU, ByteTrack*.

## Dodatek D — Końcowa lista kontrolna

**Część I**
- [ ] Własne IoU, NMS i mAP zgodne z torchvision/torchmetrics
- [ ] Zweryfikowany wizualnie dataset w formacie YOLO
- [ ] Baseline COCO oraz fine-tuning z udokumentowanymi wynikami
- [ ] ≥ 12 eksperymentów w dzienniku z wnioskami
- [ ] Analiza błędów po porze dnia, pogodzie i rozmiarze
- [ ] Rozumiem architekturę i loss YOLO (opcjonalnie: mini-YOLO)
- [ ] Film demo z trackingiem

**Część II**
- [ ] Dataset z synchronizowanymi augmentacjami
- [ ] U-Net od zera: test kształtów, overfit-one-batch
- [ ] Własny mIoU zgodny z torchmetrics
- [ ] ≥ 8 eksperymentów (loss, encoder, augmentacje, …)
- [ ] Analiza błędów (confusion matrix, galeria)
- [ ] Wspólne demo detekcja + segmentacja

**Projekt**
- [ ] README z wynikami, repo uporządkowane, retrospektywa
