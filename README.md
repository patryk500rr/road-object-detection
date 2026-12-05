# Road object detection (YOLO) + segmentation (U-Net)

Projekt do nauki: detekcja obiektów na drodze (pieszych, pojazdów, świateł, znaków) na zbiorze BDD100K z użyciem PyTorch / Ultralytics YOLO, a w części II segmentacja U-Net.
Plan etapów: [PLAN.md](PLAN.md). Dziennik eksperymentów: [notes/experiments.md](notes/experiments.md).

## Struktura
```
notebooks/   eksploracja, numerowane wg etapów (00 warm-up, 01 dane, 02 baseline, 03 fine-tuning)
src/         kod wielokrotnego użytku (src/detection: ewaluacja, trening; src/api: serwer FastAPI)
tests/       testy (np. IoU, NMS) - dodawane w miarę postępów
notes/       dziennik eksperymentów, pytania do doczytania
data/        NIE w gicie: raw/ (BDD100K), yolo/ (po konwersji), mnist/
weights/     NIE w gicie: wagi modeli (np. yolo26n.pt)
runs/        NIE w gicie: wyniki treningów Ultralytics
```

## Uruchomienie
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # na PC z CUDA: wheel z pytorch.org
pip install -r requirements.txt
```

Notebooki uruchamiaj z ich katalogu (`notebooks/`), ścieżki do danych są względne (`../data/...`).

Trening z linii poleceń (patrz `python -m src.detection.train --help`):
```bash
python -m src.detection.train --epochs 50 --fraction 0.002 --device mps --name sanity
```

## Demo w przeglądarce (API)
Wgrywasz obraz, wybierasz model, `conf`, `iou`, `imgsz` i klasy, a dostajesz obraz z predykcjami (i tabelę detekcji).
```bash
uvicorn src.api.app:app --reload      # z katalogu głównego, potem http://127.0.0.1:8000
```
Modele: nasz `runs/pc/baseline_n_e30/weights/best.pt` (BDD100K) i `weights/yolo26n.pt` (COCO); brakujące wagi są pomijane.
Dokumentacja endpointów (Swagger): `http://127.0.0.1:8000/docs`.

## Dane
BDD100K (100k images + detection labels), konwersja do formatu YOLO w `notebooks/01_data_eda_yolo.ipynb`. Pliki danych nie są w repozytorium.
