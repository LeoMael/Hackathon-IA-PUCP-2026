"""Generate and validate E203 or E232 from the six fitted official-test members."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from train import ensemble_residual, mos_residual
from train.calibracion_gfs import VARIABLES, load_fold_predictions, score_errors, utc_hours
from train.check_submission import validate_submission
from train.evaluate_v5 import materialize_modules
from train.run_v5_reference import DATA_FILES, file_sha256, write_manifest


def save_fold(path, stamps, prediction):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        archive = Path(staging) / path.name
        np.savez_compressed(archive, times=stamps, predictions=prediction)
        archive.replace(path)


HISTORICAL_CONTROL = {"e203": .5044173605442993, "e232": .506358737}


def write_validated_csv(predictions, times, data_dir, workspace, name):
    """Use the original exporter, then check every ID and value against the sample."""
    materialize_modules(Path(__file__).with_name("colab_v5_champion.ipynb"), workspace)
    os.environ.update(HACKATHON_RUNTIME="local", HACKATHON_RAW_DIR=str(data_dir),
                      HACKATHON_WORK_DIR=str(workspace))
    sys.path.insert(0, str(workspace))
    try:
        from src.submission import save_submission
        sample = data_dir / "sample_submission.csv"
        path = save_submission(predictions, times, workspace.resolve() / name, sample_sub_path=sample, compress=False)
        return path, validate_submission(path, sample)
    finally:
        sys.path.remove(str(workspace))


def run(data_dir, run_dir, *, preset="e203", member_dir=None):
    member_dir = run_dir if member_dir is None else member_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir / "test.npz") as test, np.load(data_dir / "static.npz") as grid:
        times = test["times"]
        stamps = times[utc_hours(times) % 3 == 0]
        shape = (len(stamps), len(grid["wrf_lats"]), len(grid["wrf_lons"]), len(VARIABLES))
        if tuple(grid["vars"]) != VARIABLES or shape != (264, 70, 35, 4):
            raise ValueError(f"Unexpected official test grid or variable order: {shape}.")
    filename = f"{times[0]}.npz"
    members = ("wrf-thermo", "wrf-wind", "gfs-thermo", "gfs-wind", "direct", "wind")
    member_hashes = {name: file_sha256(member_dir / name / filename) for name in members}
    output = run_dir / f"submission_{preset}.csv"
    if output.exists() or (run_dir / "manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite a completed candidate in {run_dir}.")

    def load(name):
        return load_fold_predictions(member_dir / name / filename, stamps, shape)

    if member_dir == run_dir:
        thermo = .5 * (load("wrf-thermo")[..., :2] + load("gfs-thermo")[..., :2])
        wind = .5 * (load("wrf-wind")[..., 2:] + load("gfs-wind")[..., 2:])
        save_fold(run_dir / "mos" / filename, stamps, np.concatenate((thermo, wind), axis=-1))
        base_times, base = mos_residual.main(["--preset", "e186", "--data-dir", str(data_dir), "--test-dir", str(run_dir)])
        if not np.array_equal(stamps, base_times):
            raise ValueError("E186 forecast hours do not match the official test.")
        save_fold(run_dir / "e186" / filename, stamps, base)
    base_hashes = {name: file_sha256(member_dir / name / filename) for name in ("mos", "e186")}
    selected_times, selected, replay = ensemble_residual.evaluate(
        data_dir, Path("outputs/e186-aligned"), Path("outputs/e168-mos-history"),
        Path("outputs/v5-direct-2fold-width80"), Path("outputs/v5-wind-2fold"), preset=preset, test_dir=member_dir,
    )
    if not np.array_equal(stamps, selected_times):
        raise ValueError(f"{preset} forecast hours do not match the official test.")
    if preset == "e203":
        midnight = utc_hours(stamps) == 0
        np.testing.assert_array_equal(selected[midnight], load("e186")[midnight])
    errors = replay[preset.upper()]
    skill, rmse = score_errors(errors)
    if len(errors) != 439 or abs(skill - HISTORICAL_CONTROL[preset]) > 1e-6 or not np.isfinite(skill):
        raise ValueError(f"{preset} did not reproduce its historical control: {skill}.")
    selected_path = run_dir / preset / filename
    save_fold(selected_path, stamps, selected)
    verified = load_fold_predictions(selected_path, stamps, shape)
    notebook = Path(__file__).with_name("colab_v5_champion.ipynb")
    with TemporaryDirectory(dir=run_dir) as staging:
        workspace = Path(staging)
        csv_path, rows = write_validated_csv(verified, times, data_dir, workspace, output.name)
        manifest = {
            "model": preset.upper(), "test_hours": len(stamps), "csv": output.name, "csv_rows": rows,
            "csv_sha256": file_sha256(csv_path), "historical_skill": skill, "historical_rmse": rmse.tolist(),
            "data_sha256": {name: file_sha256(data_dir / name) for name in DATA_FILES},
            "member_sha256": member_hashes, "base_sha256": base_hashes, "notebook_sha256": file_sha256(notebook),
        }
        os.link(csv_path, output)
        write_manifest(run_dir, manifest)
    print(f"Validated {output}: {rows:,} rows; SHA-256 {manifest['csv_sha256']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--preset", choices=HISTORICAL_CONTROL, default="e203")
    parser.add_argument("--member-dir", type=Path, help="Reuse previously prepared test members, MOS and E186.")
    parser.add_argument("--run-dir", type=Path, help="Output directory; defaults to outputs/<preset>-kaggle.")
    args = parser.parse_args()
    directory = args.run_dir or Path("outputs") / f"{args.preset}-kaggle"
    run(args.data_dir.resolve(), directory.resolve(), preset=args.preset,
        member_dir=args.member_dir.resolve() if args.member_dir else None)
