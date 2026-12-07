"""Replay the E250 blending layer from cached experts (seconds instead of ~35 min).

Variant "e250" must reproduce 0.512070232 on the 439 development hours; any other
variant is compared against it on exactly the same blocks and hours.
Usage:
    python -m train.y_blend --variant e250
    python -m train.y_blend --variant e250 --official-test --run-dir outputs/y-e250-test
"""

import argparse
import json
from pathlib import Path

import numpy as np

from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, load_fold_predictions, score_errors, \
    split_rows, utc_hours
from train.scale_blend import ScaleBlend

E250_SKILL = .512070232


def metrics(errors):
    skill, rmse = score_errors(errors)
    return {"hours": len(errors), "skill": float(skill), "rmse_rh_t_u_v": [float(x) for x in rmse]}


class E250:
    """Reference recipe: average the expert pairs and blend them by spatial/temporal scale."""

    def __init__(self):
        self.blend = ScaleBlend()

    @staticmethod
    def experts(c):
        return .5 * (c["regional"] + c["regional_regime"]), .5 * (c["local"] + c["local_regime"])

    def predict(self, base, c, stamps):
        a, b = self.experts(c)
        return self.blend.predict(base, a, b, stamps)

    def observe(self, base, c, truth, stamps):
        a, b = self.experts(c)
        self.blend.observe(base, a, b, truth, stamps)


class TunedBlend(ScaleBlend):
    """ScaleBlend with configurable ridge penalty and shrinkage toward the historical prior."""

    def __init__(self, penalty=.15, mix=.75):
        super().__init__()
        self.penalty, self.mix = penalty, mix

    def coefficients(self, band):
        prior = np.repeat((self.history.weights() / 2)[:, None], 2, axis=1)
        gram, cross = self.gram[band], self.cross[band]
        penalty = self.penalty * gram.trace(axis1=1, axis2=2) + 1e-8
        gram = gram + penalty[:, None, None] * np.eye(2)
        cross = cross + penalty[:, None] * prior
        free = np.linalg.solve(gram, cross[..., None])[..., 0]
        candidates = [free]
        for i in range(2):
            edge = np.zeros_like(free)
            edge[:, i] = (cross[:, i] / gram[:, i, i]).clip(0, 1)
            candidates.append(edge)
        direction = np.array([1., -1.])
        fraction = (((cross - gram[:, :, 1]) @ direction) / (direction @ gram @ direction)).clip(0, 1)
        candidates.append(np.column_stack((fraction, 1 - fraction)))
        candidates = np.stack(candidates, axis=1)
        costs = np.sum(((candidates @ gram) - 2 * cross[:, None]) * candidates, axis=-1)
        costs[(candidates < 0).any(axis=-1) | (candidates.sum(axis=-1) > 1 + 1e-12)] = np.inf
        best = candidates[np.arange(4), costs.argmin(axis=1)]
        return self.mix * best + (1 - self.mix) * prior


class Tuned(E250):
    """Y01: same recipe, different penalty / prior shrinkage."""

    def __init__(self, penalty=.15, mix=.75):
        self.blend = TunedBlend(float(penalty), float(mix))


class Pairing(E250):
    """Y02: weight inside each expert pair (w=0.5 is E250)."""

    def __init__(self, wr=.5, wl=.5):
        super().__init__()
        self.wr, self.wl = float(wr), float(wl)

    def experts(self, c):
        return (self.wr * c["regional"] + (1 - self.wr) * c["regional_regime"],
                self.wl * c["local"] + (1 - self.wl) * c["local_regime"])


GROUPS = {
    "late": {3: 0, 6: 0, 9: 0, 12: 0, 15: 0, 18: 0, 21: 1},
    "halfday": {3: 0, 6: 0, 9: 0, 12: 1, 15: 1, 18: 1, 21: 1},
    "four": {3: 0, 6: 0, 9: 1, 12: 1, 15: 2, 18: 2, 21: 3},
}


class Grouped(E250):
    """Y03: a separate ScaleBlend per group of UTC hours; `share` mixes in the global blend."""

    def __init__(self, groups="late", share=0.):
        self.map = GROUPS[groups]
        self.share = float(share)
        self.glob = ScaleBlend()
        self.blends = {g: ScaleBlend() for g in set(self.map.values())}

    def _split(self, stamps):
        g = np.array([self.map[h] for h in utc_hours(stamps)])
        return {k: g == k for k in self.blends}

    def predict(self, base, c, stamps):
        a, b = self.experts(c)
        glob = self.glob.predict(base, a, b, stamps)
        out = glob.copy()
        for k, rows in self._split(stamps).items():
            if rows.any():
                own = self.blends[k].predict(base[rows], a[rows], b[rows], stamps[rows])
                out[rows] = self.share * glob[rows] + (1 - self.share) * own
        return out

    def observe(self, base, c, truth, stamps):
        a, b = self.experts(c)
        self.glob.observe(base, a, b, truth, stamps)
        for k, rows in self._split(stamps).items():
            if rows.any():
                self.blends[k].observe(base[rows], a[rows], b[rows], truth[rows], stamps[rows])


class Gain(E250):
    """Y04: scale E250's correction (forecast - base) by a per-variable[/hour] gain learned
    only from earlier blocks' out-of-sample forecasts. shrink pulls the gain toward 1."""

    def __init__(self, shrink=.5, by_hour=0, lo=.7, hi=1.6):
        super().__init__()
        self.shrink, self.by_hour, self.lo, self.hi = float(shrink), int(by_hour), float(lo), float(hi)
        self.cross, self.energy = {}, {}
        self.last = None

    def _keys(self, stamps):
        return utc_hours(stamps) if self.by_hour else np.zeros(len(stamps), int)

    def predict(self, base, c, stamps):
        e250 = super().predict(base, c, stamps)
        delta = e250 - base
        self.last = delta
        out = e250.copy()
        for k in np.unique(self._keys(stamps)):
            rows = self._keys(stamps) == k
            if k in self.energy:
                g = np.clip(self.cross[k] / self.energy[k], self.lo, self.hi)
                g = 1 + (1 - self.shrink) * (g - 1)
                out[rows] = base[rows] + g * delta[rows]
        return out

    def observe(self, base, c, truth, stamps):
        delta = self.last
        for k in np.unique(self._keys(stamps)):
            rows = self._keys(stamps) == k
            d, r = delta[rows], truth[rows] - base[rows]
            self.cross[k] = self.cross.get(k, 0) + np.sum(d * r, axis=(0, 1, 2), dtype=np.float64)
            self.energy[k] = self.energy.get(k, 0) + np.sum(d * d, axis=(0, 1, 2), dtype=np.float64)
        super().observe(base, c, truth, stamps)


class NNMix(E250):
    """Y10: mezcla E250 con un modelo externo (p. ej. la U-Net de Kaggle).
    w='auto' aprende un peso por variable solo con bloques anteriores; un número fija el peso."""

    def __init__(self, nn_dir="outputs/y-unet", w="auto", shrink=.25, cap=.8):
        super().__init__()
        self.nn_dir = Path(nn_dir).resolve()
        self.w, self.shrink, self.cap = w, float(shrink), float(cap)
        self.cross, self.energy, self.last = np.zeros(4), np.zeros(4), None

    def weights(self):
        if self.w != "auto":
            return np.full(4, float(self.w))
        if not self.energy.any():
            return np.full(4, .3)
        return (1 - self.shrink) * np.clip(self.cross / self.energy, 0, self.cap) + self.shrink * .3

    def predict(self, base, c, stamps):
        e250 = super().predict(base, c, stamps)
        self.last = e250
        return e250 + self.weights() * (c["nn"] - e250)

    def observe(self, base, c, truth, stamps):
        d = c["nn"] - self.last
        self.cross += np.sum(d * (truth - self.last), axis=(0, 1, 2), dtype=np.float64)
        self.energy += np.sum(d * d, axis=(0, 1, 2), dtype=np.float64)
        super().observe(base, c, truth, stamps)


VARIANTS = {"e250": E250, "tuned": Tuned, "pairing": Pairing, "grouped": Grouped, "gain": Gain, "nnmix": NNMix}


def run(variant, data_dir, base_dir, cache_dir, run_dir=None, official_test=False, params=None):
    times, _, truth, test_period = forecast_series(data_dir, include_test=official_test)
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if test_period:
        periods.append(test_period)
    params = params or {}
    model = VARIANTS[variant](**params)
    errors, hours, report = [], [], {"variant": variant, "params": params, "blocks": {}}
    for i, (start, end) in enumerate(periods):
        _, query = split_rows(times, start, end)
        stamps = times[query]
        active = utc_hours(stamps) != 0
        is_test = (start, end) == test_period
        if is_test:
            folder = base_dir / "e232-kaggle" / "e232"
        else:
            folder = base_dir / ("e232-aligned" if i else "e186-aligned")
        base = load_fold_predictions(folder / f"{start}.npz", stamps, (len(stamps), 70, 35, 4))
        with np.load(cache_dir / f"{start}.npz") as archive:
            if not np.array_equal(archive["times"], stamps):
                raise ValueError(f"{start}: cached experts do not match the evaluated rows.")
            c = {k: archive[k] for k in archive.files if k != "times"}
        if hasattr(model, "nn_dir"):
            c["nn"] = load_fold_predictions(model.nn_dir / f"{start}.npz", stamps, base.shape)[active]
        forecast = base.copy()
        forecast[active] = model.predict(base[active], c, stamps[active])
        np.clip(forecast[..., 0], 0, 100, out=forecast[..., 0])
        if is_test:
            from train.predict_e203 import write_validated_csv
            run_dir.mkdir(parents=True, exist_ok=False)
            # Round-trip through float32 like save_fold/load_fold_predictions in predict_cycle.
            csv_path, rows = write_validated_csv(forecast.astype(np.float32), times[len(truth):], data_dir,
                                                 run_dir, f"submission_{variant}.csv")
            report.update(csv=str(csv_path), csv_rows=rows)
            break
        if i:
            forecast = forecast.astype(np.float32)  # predict_cycle scores the saved float32 maps
            actual = truth[np.flatnonzero(query)]
            errors.append(((forecast - actual)**2).mean(axis=(1, 2)))
            hours.append(utc_hours(stamps))
            report["blocks"][start] = metrics(errors[-1])
            print(start, report["blocks"][start], flush=True)
        model.observe(base[active], c, truth[np.flatnonzero(query)][active], stamps[active])
    error, utc = np.concatenate(errors), np.concatenate(hours)
    report["pooled"] = metrics(error)
    report["delta_vs_e250"] = report["pooled"]["skill"] - E250_SKILL
    report["utc"] = {str(h): round(metrics(error[utc == h])["skill"], 5) for h in np.unique(utc)}
    print(json.dumps(report["pooled"]))
    print("delta vs E250:", f"{report['delta_vs_e250']:+.6f}")
    print("skill por hora UTC:", report["utc"])
    if variant == "e250" and not params and abs(report["delta_vs_e250"]) > 1e-6:
        raise ValueError("E250 control not reproduced from cache.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="e250", choices=sorted(VARIANTS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--base-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/y-cache/experts"))
    parser.add_argument("--run-dir", type=Path, help="Required with --official-test. Does not upload.")
    parser.add_argument("--official-test", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="Variant parameters as key=value.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.official_test and not args.run_dir:
        parser.error("--official-test requires --run-dir")
    run(args.variant, args.data_dir.resolve(), args.base_dir.resolve(), args.cache_dir.resolve(),
        args.run_dir.resolve() if args.run_dir else None, args.official_test,
        dict(kv.split('=', 1) for kv in args.set))
