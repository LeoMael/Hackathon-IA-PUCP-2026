"""Train selected families from Leo's v5 notebook and retain the local artifacts."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from train.check_submission import validate_submission
from train.evaluate_v5 import LIGHTGBM_RUN, MOS_RUNS, materialize_modules


DATA_FILES = ("train.npz", "test.npz", "static.npz", "sample_submission.csv")


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_manifest(directory, manifest):
    pending = directory / ".manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(directory / "manifest.json")


def run_reference(notebook, data_dir, run_dir, family):
    data_hashes = {name: file_sha256(data_dir / name) for name in DATA_FILES}
    packages = ["numpy", "scipy", "pandas", "scikit-learn", "torch"]
    if family == "lightgbm":
        packages.append("lightgbm")
    experiments = list(MOS_RUNS) if family == "mos" else [LIGHTGBM_RUN]
    manifest = {
        "status": "running",
        "notebook_sha256": file_sha256(notebook),
        "data_sha256": data_hashes,
        "packages": {name: version(name) for name in packages},
        "python": sys.version.split()[0],
        "experiments": experiments,
        "settings": {"n_folds": 5, "val_days": 14, "gap_hours": 24},
    }
    if family == "lightgbm":
        manifest["settings"].update(train_pixel_stride=2, n_estimators=700)

    run_dir.mkdir(parents=True)
    write_manifest(run_dir, manifest)
    # Keep generated source and model artifacts together without changing the upstream notebook.
    materialize_modules(notebook, run_dir)
    os.environ.update(
        HACKATHON_RUNTIME="local",
        HACKATHON_RAW_DIR=str(data_dir),
        HACKATHON_WORK_DIR=str(run_dir),
    )
    sys.path.insert(0, str(run_dir))
    if family == "mos":
        from src.models.mos_v5_gpu import run_mos_v5_gpu_cv

        run_mos_v5_gpu_cv(**manifest["settings"])
        from scripts.ensemble import main as assemble

        weights_path = run_dir / "outputs" / "ensemble_weights.json"
        zip_path = run_dir / "submissions" / "mos_reference.csv.zip"
        original_argv = sys.argv[:]
        try:
            sys.argv[:] = [
                "ensemble", "--exps", *experiments, "--out", str(zip_path),
                "--weights-out", str(weights_path),
            ]
            assemble()
        finally:
            sys.argv[:] = original_argv
        from zipfile import ZipFile

        csv_path = zip_path.with_suffix("")
        with ZipFile(zip_path) as archive, archive.open(csv_path.name) as source:
            with csv_path.open("xb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
    else:
        from src.data import load_raw_data
        from src.submission import save_submission
        from src.trainer_v5 import run_lgbm_v5_cv

        run_lgbm_v5_cv(exp_name=LIGHTGBM_RUN, **manifest["settings"])
        data = load_raw_data()
        with np.load(run_dir / "outputs" / LIGHTGBM_RUN / "oof_and_test.npz") as result:
            csv_path = save_submission(
                result["test_preds"], data.t_test, run_dir / "submissions" / "lightgbm_reference.csv",
                compress=False,
            )

    rows = validate_submission(csv_path, data_dir / "sample_submission.csv")
    manifest.update(
        status="completed",
        csv=str(csv_path.relative_to(run_dir)),
        csv_rows=rows,
        csv_sha256=file_sha256(csv_path),
        checkpoints=sorted(str(path.relative_to(run_dir)) for path in (run_dir / "models").iterdir()),
    )
    write_manifest(run_dir, manifest)
    print(f"Local reference verified: {rows:,} rows. Artifacts: {run_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--family", choices=("mos", "lightgbm"), required=True)
    args = parser.parse_args()
    try:
        run_reference(
            Path(__file__).with_name("colab_v5_champion.ipynb"),
            args.data_dir.resolve(), args.run_dir.resolve(), args.family,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
