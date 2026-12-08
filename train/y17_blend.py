"""Y13b-Y17: mezcla E250 ampliada + ensamble de U-Nets, con validación secuencial y CSV oficial.

Capas (todo lo aprendido usa solo bloques anteriores al evaluado):
1. E250 (`train.y_blend.E250`, ScaleBlend por escalas) con pares de expertos ampliados: el par regional y el local
   se combinan como (1-w)*par_original + w*promedio(expertos nuevos de outputs/y-cache/new/).
2. NNMix: E250 + w_c*(U-Net - E250) en horas != 00 UTC (peso por variable aprendido de bloques previos).
3. 00 UTC (Y13b): base + w0_c*(U-Net - base), w0 = 0.5*clip(LS de bloques previos, 0, 0.5).

Presets (439 h de validación; público de Kaggle entre paréntesis):
  y13b  0.515612 (0.51831)   y15  0.516172 (0.51915)   y16  0.516655 (0.51944)   y17  0.517533 (0.51997)

Uso:
    python -m train.y17_blend --preset y17
    python -m train.y17_blend --preset y17 --official-test --run-dir outputs/y17-test
Requiere outputs/{e186-aligned,e232-aligned,e232-kaggle,y-cache/experts}, la carpeta U-Net y los expertos nuevos
(ver `train/y17_build_experts.sh`). No envía nada a Kaggle.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import train.y_blend as yb
from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, load_fold_predictions, split_rows, utc_hours

_R = ["R_z42", "R_z74", "R_s53", "R_s42", "reg_r35", "R_s53b", "R_s42b"]
_L = ["L_z42", "L_z74", "L_s53", "L_s42", "loc_r15reg", "L_s53b", "L_s42b", "LR_z42", "LR_z74", "LR_s53"]
PRESETS = {
    "y13b": dict(new_a=[], new_b=[], w_a=0., w_b=0.),
    "y15": dict(new_a=[], new_b=["r15n25", "loc_r15reg"], w_a=0., w_b=.7),
    "y16": dict(new_a=["reg_r25n20", "reg_r35"], new_b=["r15n25", "loc_r15reg"], w_a=.6, w_b=.7),
    "y17": dict(new_a=_R, new_b=_L, w_a=.8, w_b=.9),
}


def make_experts(new_a, new_b, w_a, w_b):
    def group(c, keys, new, w):
        old = .5 * (c[keys[0]] + c[keys[1]])
        if not new:
            return old
        return (1 - w) * old + w * np.mean([c["x_" + k] for k in new], 0)

    def experts(c):
        return (group(c, ("regional", "regional_regime"), new_a, w_a),
                group(c, ("local", "local_regime"), new_b, w_b))
    return experts


def run(nn_dir, cfg, official_test=False, run_dir=None, data_dir=Path("data"), base_dir=Path("outputs"),
        cache_dir=Path("outputs/y-cache/experts"), new_dir=Path("outputs/y-cache/new"), csv_name="submission.csv"):
    yb.E250.experts = staticmethod(make_experts(**cfg))
    data_dir, base_dir = data_dir.resolve(), base_dir.resolve()
    times, _, truth, test_period = forecast_series(data_dir, include_test=official_test)
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if test_period:
        periods.append(test_period)
    model = yb.NNMix(nn_dir=nn_dir, shrink=.25)
    c0, e0 = np.zeros(4), np.zeros(4)
    errors, report = [], {"config": cfg, "nn_dir": str(nn_dir), "blocks": {}}
    for i, (start, end) in enumerate(periods):
        _, query = split_rows(times, start, end)
        stamps = times[query]
        active = utc_hours(stamps) != 0
        zero = ~active
        is_test = (start, end) == test_period
        folder = base_dir / "e232-kaggle" / "e232" if is_test else base_dir / ("e232-aligned" if i else "e186-aligned")
        base = load_fold_predictions(folder / f"{start}.npz", stamps, (len(stamps), 70, 35, 4))
        with np.load(cache_dir / f"{start}.npz") as a:
            if not np.array_equal(a["times"], stamps):
                raise ValueError(f"{start}: cached experts do not match the evaluated rows.")
            c = {k: a[k] for k in a.files if k != "times"}
        for name in cfg["new_a"] + cfg["new_b"]:
            with np.load(new_dir / name / f"{start}.npz") as x:
                if not np.array_equal(x["times"], stamps[active]):
                    raise ValueError(f"{name}/{start}: rows do not match.")
                c["x_" + name] = x["pred"]
        nn_full = np.mean([load_fold_predictions(d / f"{start}.npz", stamps, base.shape) for d in model.nn_dir], 0)
        c["nn"] = nn_full[active]
        forecast = base.copy()
        forecast[active] = model.predict(base[active], c, stamps[active])
        w0 = .5 * np.clip(c0 / e0, 0, .5) if e0.any() else np.zeros(4)
        forecast[zero] += w0 * (nn_full[zero] - base[zero])
        np.clip(forecast[..., 0], 0, 100, out=forecast[..., 0])
        if is_test:
            from train.predict_e203 import write_validated_csv
            run_dir.mkdir(parents=True, exist_ok=False)
            path, rows = write_validated_csv(forecast, times[len(truth):], data_dir, run_dir, csv_name)
            report.update(csv=str(path), csv_rows=rows, weights=model.weights().tolist(), w0=w0.tolist())
            (run_dir / "report.json").write_text(json.dumps(report, indent=2))
            print("csv", path, rows)
            return report
        y = truth[np.flatnonzero(query)]
        if i:
            errors.append(((forecast - y) ** 2).mean(axis=(1, 2)))
            report["blocks"][start] = yb.metrics(errors[-1])
            print(start, report["blocks"][start], flush=True)
        d, r = (nn_full - base)[zero], (y - base)[zero]
        c0 += np.sum(d * r, axis=(0, 1, 2), dtype=np.float64)
        e0 += np.sum(d * d, axis=(0, 1, 2), dtype=np.float64)
        model.observe(base[active], c, y[active], stamps[active])
    report["pooled"] = yb.metrics(np.concatenate(errors))
    print(json.dumps(report["pooled"]), "delta vs E250 %+.6f" % (report["pooled"]["skill"] - yb.E250_SKILL))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="y17", choices=sorted(PRESETS))
    p.add_argument("--nn-dir", default="outputs/avg-all21")
    p.add_argument("--official-test", action="store_true")
    p.add_argument("--run-dir", type=Path)
    args = p.parse_args()
    if args.official_test and not args.run_dir:
        p.error("--official-test requires --run-dir")
    run(args.nn_dir, PRESETS[args.preset], args.official_test, args.run_dir.resolve() if args.run_dir else None,
        csv_name=f"submission_{args.preset}.csv")
