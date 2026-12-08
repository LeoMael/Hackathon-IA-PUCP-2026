#!/usr/bin/env bash
# Expertos nuevos de E250 usados por los presets de train/y17_blend.py (cada uno ~1-2 min en CPU).
# Requiere data/ y outputs/y-cache/experts (python -m train.y_cache_experts).
set -e
export PYTHONPATH=. PYTHONIOENCODING=utf-8
PY=${PY:-python}
E="$PY -m train.y17_expert"
L='{"radius":0.15,"weather_rank":32,"wrf_rank":40,"observation_noise":0.25}'     # local estrecho
LR='{"radius":0.15,"weather_rank":32,"wrf_rank":40,"observation_noise":0.40,"regimes":true}'
R='{"radius":0.25,"wrf_rank":44,"observation_noise":0.20}'                        # regional estrecho
R35='{"radius":0.35,"wrf_rank":44,"observation_noise":0.28}'
# Y15 / Y16
$E r15n25 "$L"; $E loc_r15reg "$LR"; $E reg_r25n20 "$R"; $E reg_r35 "$R35"
# Y17: mismas recetas con otras divisiones en zonas (5x3 por defecto)
for m in L R; do
  k=$([ $m = L ] && echo "$L" || echo "$R")
  CS_ZR=4 CS_ZC=2 $E ${m}_z42 "$k"
  CS_ZR=7 CS_ZC=4 $E ${m}_z74 "$k"
  CS_ROFF=7 CS_COFF=6 $E ${m}_s53 "$k"
  CS_ZR=4 CS_ZC=2 CS_ROFF=9 CS_COFF=9 $E ${m}_s42 "$k"
  CS_ROFF=3 CS_COFF=3 $E ${m}_s53b "$k"
  CS_ZR=4 CS_ZC=2 CS_ROFF=4 CS_COFF=5 $E ${m}_s42b "$k"
done
CS_ZR=4 CS_ZC=2 $E LR_z42 "$LR"
CS_ZR=7 CS_ZC=4 $E LR_z74 "$LR"
CS_ROFF=7 CS_COFF=6 $E LR_s53 "$LR"
