"""Prepare the dated E186/E232 base forecasts for an E250 run from official data."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from train.calibracion_gfs import ROLLING_BOUNDARIES, VARIABLES, load_fold_predictions, split_rows
from train.predict_e203 import save_fold


def combine_mos(members, start, stamps, shape):
    def load(name):
        return load_fold_predictions(members / name / f"{start}.npz", stamps, shape)
    thermo = .5 * (load("wrf-thermo")[..., :2] + load("gfs-thermo")[..., :2])
    wind = .5 * (load("wrf-wind")[..., 2:] + load("gfs-wind")[..., 2:])
    return np.concatenate((thermo, wind), axis=-1)


def prepare(data):
    outputs = Path("outputs")
    members = outputs / "historical-mos-members"
    fit = ["bash", str(Path(__file__).with_name("fit_e203_test.sh"))]
    with np.load(data / "train.npz") as train, np.load(data / "static.npz") as grid:
        times = train["times"]
        geometry = (len(grid["wrf_lats"]), len(grid["wrf_lons"]), len(VARIABLES))
    periods = ("2024032500", "2024040700", *ROLLING_BOUNDARIES)
    for start, end in zip(periods, periods[1:]):
        _, mask = split_rows(times, start, end)
        stamps = times[mask]
        shape = (len(stamps), *geometry)
        path = outputs / "e168-mos-history" / f"{start}.npz"
        if not path.exists():
            subprocess.run([*fit, "mos", data, members, start, end], check=True)
            save_fold(path, stamps, combine_mos(members, start, stamps, shape))
        load_fold_predictions(path, stamps, shape)
        if start >= ROLLING_BOUNDARIES[0]:
            subprocess.run([*fit, "neural", data, outputs, start, end], check=True)
    python = [sys.executable, "-m"]
    if not all((outputs / "e186-aligned" / f"{s}.npz").is_file() for s in ROLLING_BOUNDARIES[:-1]):
        subprocess.run([*python, "train.mos_residual", "--data-dir", data, "--preset", "e186", "--score-starts",
                        *ROLLING_BOUNDARIES[:-1], "--prediction-dir", outputs / "e186-aligned"], check=True)
    if not all((outputs / "e232-aligned" / f"{s}.npz").is_file() for s in ROLLING_BOUNDARIES[1:-1]):
        subprocess.run([*python, "train.ensemble_residual", "--data-dir", data, "--preset", "e232",
                        "--prediction-dir", outputs / "e232-aligned"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    prepare(parser.parse_args().data_dir.resolve())
