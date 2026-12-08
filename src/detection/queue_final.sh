#!/bin/bash
# Ostatni bieg etapu 6: startuje po zakończeniu kolejki queue_stage6.sh (plik queue_done.txt).
cd ~/road-object-detection
source .venv/bin/activate
while [ ! -f queue_done.txt ]; do sleep 30; done
python -m src.detection.train --device 0 --batch 16 --imgsz 960 --epochs 30 \
  --weights weights/yolo26s.pt --data data/yolo/data_30k.yaml --name s_960_30k_e30 2>&1 | tee train_s_960_30k_e30.log
echo "BIEG KONCOWY ZAKONCZONY $(date)" | tee final_done.txt
