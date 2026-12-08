"""Reproduce E260 (seam-free/sharp/zone-diverse physical state-space + midnight_v2 +
7-net 3-architecture synoptic-topographic U-Nets + UV-only WindSpecialist)
and optionally generate a validated official-test submission CSV (never uploads).
"""

import argparse
from pathlib import Path

from train.meta_blend import evaluate_ensemble
from train.run_v5_reference import DATA_FILES, file_sha256, write_manifest


NN_DIRS = [
    "nn-classic-s0",
    "nn-classic-s1",
    "nn-classic-s2",
    "nn-dual-s0",
    "nn-dual-s1",
    "nn-cnxt-s0",
    "nn-cnxt-s1",
]

REG_EXPERTS = [
    "overlap_sharp_reg", "coarse_4x2_sharp_reg", "fine_7x4_sharp_reg", "shifted_sharp_reg",
    "tight_regional", "tight_regional_regime",
    "overlap_clean_reg", "overlap_clean_reg_regime", "overlap_split_regional", "overlap_reg_regime",
    "overlap_varsplit_reg", "overlap_alpha_reg",
    "coarse_4x2_reg", "coarse_4x2_reg_regime", "shifted_clean_reg", "fine_7x4_clean_reg",
]

LOC_EXPERTS = [
    "overlap_sharp_loc", "overlap_sharp_split_loc", "overlap_sharp_fine_loc",
    "coarse_4x2_sharp_loc", "fine_7x4_sharp_loc", "shifted_sharp_loc",
    "tight_local", "tight_local_regime",
    "overlap_tight_local", "overlap_tight_local_regime", "overlap_split_local",
    "overlap_varsplit_loc", "overlap_alpha_local",
    "overlap_fine_local", "overlap_fine_wind", "overlap_fine_wind_daily", "overlap_fine_varsplit_tight",
    "coarse_4x2_loc", "shifted_clean_loc", "fine_7x4_clean_loc",
]

VARSPLIT_EXPERTS = [
    "overlap_varsplit_reg", "overlap_varsplit_loc",
    "overlap_split_local", "overlap_split_regional",
    "overlap_alpha_local", "overlap_alpha_reg",
]


def build_specs(base_dir):
    base_dir = Path(base_dir)
    st = base_dir / "state-experts"

    expert_specs = [
        {"name": "super_reg", "combine": [{"path": st / k} for k in REG_EXPERTS]},
        {"name": "super_loc", "combine": [{"path": st / k} for k in LOC_EXPERTS]},
        {"name": "varsplit_phys", "combine": [{"path": st / k} for k in VARSPLIT_EXPERTS]},
        {"name": "nn7_3arch", "combine": [{"path": base_dir / d} for d in NN_DIRS]},
        {
            "name": "wind_spec_uv",
            "path": base_dir / "v5-wind-2fold",
            "test_path": base_dir / "e203-kaggle" / "wind",
            "channels": [2, 3],
        },
    ]
    prior_weights = [1.0, 1.0, 1.0, 2.0, 0.5]
    zero_specs = [
        {"name": "midnight_v2", "path": base_dir / "midnight-v2"},
        {"name": "nn7_00z", "combine": [{"path": base_dir / d} for d in NN_DIRS]},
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
        prior_weights=prior_weights,
        official_test=official_test,
        run_dir=run_dir,
        csv_name="submission_e260.csv",
        verbose=True,
    )
    report["model"] = "E260"
    report["nn_members"] = NN_DIRS
    report["prior_weights"] = prior_weights
    report["data_sha256"] = {
        f: file_sha256(data_dir / f) for f in DATA_FILES if official_test or f in ("train.npz", "static.npz")
    }
    if abs(report["pooled"]["skill"] - 0.517939) > 2e-5:
        raise ValueError(f"Unexpected E260 historical skill: {report['pooled']}")
    if official_test and run_dir is not None:
        write_manifest(Path(run_dir).resolve(), report)
        print(f"Manifest saved in {Path(run_dir).resolve() / 'manifest.json'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--base-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/e260-kaggle"))
    parser.add_argument("--official-test", action="store_true", help="Generate validated official-test CSV. Never uploads.")
    args = parser.parse_args()
    run(args.data_dir, args.base_dir, args.run_dir if args.official_test else None, official_test=args.official_test)
