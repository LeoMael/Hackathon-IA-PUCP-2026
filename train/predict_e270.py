"""Reproduce E270 (E260 physical state-space + midnight_v2 + 2-family OOF residual boosters
[ConvNeXt-ASPP + HistGBDT] + SuperReg delta transfer + GroupNorm/Advection/Mixup Pillar-2
expansion + CenteredSimplex 4-band chronological blend) and optionally generate a validated
official-test submission CSV (never uploads).
"""

import argparse
from pathlib import Path

from train.meta_blend import evaluate_ensemble
from train.predict_e260 import LOC_EXPERTS, NN_DIRS, REG_EXPERTS, VARSPLIT_EXPERTS
from train.run_v5_reference import DATA_FILES, file_sha256, write_manifest

NN9_DIRS = NN_DIRS + [
    "nn-cnxt-v2-gn",
    "nn-dual-v2-gn",
]
NN9_WEIGHTS = [1.0] * len(NN_DIRS) + [2.0, 2.0]


def build_specs(base_dir):
    base_dir = Path(base_dir)
    st = base_dir / "state-experts"

    expert_specs = [
        {"name": "super_reg", "combine": [{"path": st / k} for k in REG_EXPERTS]},
        {"name": "super_loc", "combine": [{"path": st / k} for k in LOC_EXPERTS]},
        {"name": "varsplit_phys", "combine": [{"path": st / k} for k in VARSPLIT_EXPERTS]},
        {"name": "nn9_gn", "combine": [{"path": base_dir / d} for d in NN9_DIRS], "weights": NN9_WEIGHTS},
        {
            "name": "wind_spec_uv",
            "path": base_dir / "v5-wind-2fold",
            "test_path": base_dir / "e203-kaggle" / "wind",
            "channels": [2, 3],
        },
        {
            "name": "booster_cnxt_gbdt",
            "combine": [
                {"path": base_dir / "booster-cnxt-v2"},
                {"path": base_dir / "booster-gbdt-v2"},
            ],
            "weights": [0.80, 0.20],
        },
        {
            "name": "sr_cnxt_gbdt",
            "path": base_dir / "booster-cnxt-gbdt-sr-transfer",
        },
    ]
    prior_weights = [0.5, 0.5, 0.5, 2.6, 0.5, 1.5, 1.5]
    zero_specs = [
        {"name": "midnight_v2", "path": base_dir / "midnight-v2"},
        {"name": "nn9_00z", "combine": [{"path": base_dir / d} for d in NN9_DIRS]},
    ]
    return expert_specs, zero_specs, prior_weights


def run(data_dir, base_dir, run_dir=None, *, official_test=False):
    data_dir = Path(data_dir).resolve()
    base_dir = Path(base_dir).resolve()
    expert_specs, zero_specs, prior_weights = build_specs(base_dir)
    report = evaluate_ensemble(
        data_dir,
        base_dir,
        expert_specs,
        zero_specs=zero_specs,
        penalty=1.2,
        prior_weights=prior_weights,
        strict_channel_mask=True,
        blend_mode="centered_band4",
        base_prior_weight=1.5,
        zero_penalty=0.10,
        zero_mix=0.90,
        zero_prior=0.50,
        official_test=official_test,
        run_dir=run_dir,
        csv_name="submission_e270.csv",
        verbose=True,
    )
    report["model"] = "E270"
    report["nn_members"] = NN9_DIRS
    report["nn_weights"] = NN9_WEIGHTS
    report["prior_weights"] = prior_weights
    report["blend_mode"] = "centered_band4"
    report["data_sha256"] = {
        f: file_sha256(data_dir / f) for f in DATA_FILES if official_test or f in ("train.npz", "static.npz")
    }
    if abs(report["pooled"]["skill"] - 0.519679) > 2e-5:
        raise ValueError(f"Unexpected E270 historical skill: {report['pooled']}")
    if official_test and run_dir is not None:
        write_manifest(Path(run_dir).resolve(), report)
        print(f"Manifest saved in {Path(run_dir).resolve() / 'manifest.json'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--base-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/e270-kaggle"))
    parser.add_argument("--official-test", action="store_true", help="Generate validated official-test CSV. Never uploads.")
    args = parser.parse_args()
    run(args.data_dir, args.base_dir, args.run_dir if args.official_test else None, official_test=args.official_test)
