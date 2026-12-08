"""Calcula un experto de E250 con `train.y17_cycle_smoother` para todos los periodos (validación + test).

Mismo protocolo que `train.y_cache_experts`: para cada corte solo se usa WRF anterior. Tarda ~10-20 s por periodo.
Salida: outputs/y-cache/new/<NAME>/<start>.npz (times, pred) con las horas 3-horarias distintas de 00 UTC.

Uso:
    CS_ZR=4 CS_ZC=2 python -m train.y17_expert R_z42 '{"radius":0.25,"wrf_rank":44,"observation_noise":0.20}'
    python -m train.y17_expert L_oof '{...}' --anchor-nn outputs/avg-all21   # experimento 3 (anclaje U-Net)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import train.y17_cycle_smoother as cs
from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, split_rows, utc_hours


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("kwargs", help="JSON con los argumentos de smooth_forecast")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/y-cache/new"))
    p.add_argument("--anchor-nn", help="carpeta U-Net para el bloque (experimento 3); requiere outputs/nn-oof")
    args = p.parse_args()
    kw = json.loads(args.kwargs)
    out_dir = args.out_dir / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    times, raw, truth, test_period = forecast_series(args.data_dir.resolve(), include_test=True)
    with np.load(args.data_dir / "static.npz") as a:
        grid = {k: a[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    for start, end in [*zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]), test_period]:
        path = out_dir / f"{start}.npz"
        if path.exists():
            continue
        t0 = time.time()
        train, query = split_rows(times, start, end)
        n = int(train.sum())
        qt = times[query]
        qt = qt[utc_hours(qt) % 3 == 0]
        act = utc_hours(qt) != 0
        if args.anchor_nn:
            with np.load(f"outputs/nn-oof/{start}.npz") as z:
                assert np.array_equal(z["times"], times[:n])
                a_tr = z["pred"].astype(np.float32)
            with np.load(Path(args.anchor_nn) / f"{start}.npz") as z:
                assert np.array_equal(z["times"], qt)
                a_q = z["predictions"][act].astype(np.float32)
            cs.ANCH = (a_tr, a_q)
        context = times < end
        pred = cs.smooth_forecast(raw[context], times[context], truth[:n], grid, **kw)
        np.savez(path, times=qt[act], pred=pred.astype(np.float32))
        print(args.name, start, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
