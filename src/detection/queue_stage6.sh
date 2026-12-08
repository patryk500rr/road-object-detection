#!/bin/bash
# Kolejka treningów etapu 6 (PC). Uruchamiać z katalogu głównego projektu, w tmux.
# Każdy bieg zapisuje log w train_<name>.log; porażka jednego nie zatrzymuje kolejki.
# Ostatni bieg czeka na plik-znacznik data/yolo/.extra_ready (dane 30k wgrane z Maca).
source .venv/bin/activate
T="python -m src.detection.train --device 0 --batch 32"

$T --weights weights/yolo26m.pt --epochs 30 --name m_e30 2>&1 | tee train_m_e30.log
$T --weights weights/yolo26s.pt --epochs 45 --name s_e45 2>&1 | tee train_s_e45.log
$T --weights weights/yolo26s.pt --epochs 30 --data data/yolo_merge/data.yaml --name s_merge_e30 2>&1 | tee train_s_merge_e30.log
while [ ! -f data/yolo/.extra_ready ]; do sleep 30; done
$T --weights weights/yolo26s.pt --epochs 30 --data data/yolo/data_30k.yaml --name s_30k_e30 2>&1 | tee train_s_30k_e30.log
echo "KOLEJKA ZAKONCZONA $(date)" | tee queue_done.txt
