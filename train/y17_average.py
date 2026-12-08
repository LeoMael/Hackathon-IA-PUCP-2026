"""Promedia predicciones de U-Net por periodo: python -m train.y17_average OUT DIR[:PESO] ...

Y13/Y17 usan outputs/avg-all21 = promedio 50/50 de
  avg-all13 = y-unet11:5 y-unet-init00:2 y-unet-wind2:2 y-unet-w64:2 y-unet-metric:2
  ens8      = ens-s10 ... ens-s17 (pesos iguales)
"""
import sys
from pathlib import Path

import numpy as np

PERIODS = ["2024042100", "2024050500", "2024051900", "2024060200", "2024061600", "2024070200"]


def main(out, specs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [(Path(s.split(":")[0]), float(s.split(":")[1]) if ":" in s else 1.) for s in specs]
    total = sum(w for _, w in dirs)
    for s in PERIODS:
        arrs = [(np.load(d / f"{s}.npz"), w) for d, w in dirs]
        t = arrs[0][0]["times"]
        for a, _ in arrs[1:]:
            assert (a["times"] == t).all()
        pred = sum(w * a["predictions"].astype(np.float64) for a, w in arrs) / total
        np.savez(out / f"{s}.npz", times=t, predictions=pred.astype(np.float32))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
