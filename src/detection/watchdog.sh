#!/bin/bash
# Pilnuje temperatur PC podczas treningów. Co 30 s loguje GPU/CPU do monitor.log.
# Gdy GPU > 85 °C lub CPU > 92 °C, wstrzymuje trening (SIGSTOP) do ochłodzenia
# (GPU < 78 °C i CPU < 82 °C), potem wznawia (SIGCONT).
GPU_MAX=85; CPU_MAX=92; GPU_OK=78; CPU_OK=82
paused=0
while true; do
  g=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
  c=$(sensors 2>/dev/null | awk '/Tctl|Package id 0/ {gsub(/[+°C]/,"",$2); print int($2); exit}')
  c=${c:-0}
  echo "$(date +%F\ %T) gpu=${g}C cpu=${c}C paused=$paused" >> monitor.log
  if [ "$paused" = 0 ] && { [ "$g" -ge $GPU_MAX ] || [ "$c" -ge $CPU_MAX ]; }; then
    pkill -STOP -f "src.detection.train"; paused=1
    echo "$(date +%T) PRZEGRZANIE -> trening wstrzymany" >> monitor.log
  elif [ "$paused" = 1 ] && [ "$g" -le $GPU_OK ] && [ "$c" -le $CPU_OK ]; then
    pkill -CONT -f "src.detection.train"; paused=0
    echo "$(date +%T) ochłodzone -> trening wznowiony" >> monitor.log
  fi
  sleep 30
done
