"""Generalized chronological multi-expert scale-band blending and evaluation harness."""

import argparse
import json
from pathlib import Path

import numpy as np

from train.calibracion_gfs import (
    ROLLING_BOUNDARIES,
    forecast_series,
    load_fold_predictions,
    score_errors,
    split_rows,
    utc_hours,
)
from train.scale_blend import ScaleBlend, split_bands

E250_SKILL = 0.512070232


def metrics(errors):
    skill, rmse = score_errors(errors)
    return {"hours": int(len(errors)), "skill": float(skill), "rmse_rh_t_u_v": [float(x) for x in rmse]}


def project_capped_simplex(v, cap=1.0):
    """Euclidean projection onto {w >= 0, sum(w) <= cap}."""
    w = np.maximum(v, 0.0)
    if w.sum() <= cap:
        return w
    u = np.sort(w)[::-1]
    cssv = np.cumsum(u) - cap
    ind = np.arange(1, len(u) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(w - theta, 0.0)


def solve_simplex_qp(gram, cross, prior, penalty_scale=0.15, cap=1.0, steps=120):
    """Solve min_{w>=0, sum(w)<=cap} w^T (G + p I) w - 2 (c + p*prior)^T w for each variable."""
    n_vars, k = cross.shape
    out = np.empty((n_vars, k), dtype=np.float64)
    eye = np.eye(k, dtype=np.float64)
    for v in range(n_vars):
        tr = float(np.trace(gram[v]))
        pen = penalty_scale * tr + 1e-8
        q = gram[v] + pen * eye
        b = cross[v] + pen * prior[v]
        # Exact Lipschitz constant for smooth FISTA on small KxK SPD matrix.
        lip = float(np.linalg.eigvalsh(q)[-1])
        step = 1.0 / max(lip, 1e-12)
        w = project_capped_simplex(prior[v].copy(), cap=cap)
        y = w.copy()
        t = 1.0
        for _ in range(steps):
            grad = q @ y - b
            w_next = project_capped_simplex(y - step * grad, cap=cap)
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = w_next + ((t - 1.0) / t_next) * (w_next - w)
            if np.max(np.abs(w_next - w)) < 1e-10:
                w = w_next
                break
            w, t = w_next, t_next
        out[v] = w
    return out


class MultiScaleBlend:
    """Chronological N-expert convex blend across four space-time DCT bands."""

    def __init__(self, n_experts, *, penalty=0.15, mix=0.75, prior_total=0.35, prior_weights=None, cap=1.0, channel_masks=None):
        self.k = int(n_experts)
        self.penalty = float(penalty)
        self.mix = float(mix)
        self.prior_total = float(prior_total)
        self.cap = float(cap)
        if prior_weights is None:
            pw = np.ones(self.k, dtype=np.float64)
        else:
            pw = np.asarray(prior_weights, dtype=np.float64)
        self.prior_shares = pw / pw.sum()
        if channel_masks is None:
            self.active_mask = np.ones((4, self.k), dtype=np.float64)
        else:
            self.active_mask = np.asarray(channel_masks, dtype=np.float64)
        self.var_prior_shares = np.zeros((4, self.k), dtype=np.float64)
        for v in range(4):
            masked = pw * self.active_mask[v]
            self.var_prior_shares[v] = masked / max(masked.sum(), 1e-12)
        self.gram = np.zeros((4, 4, self.k, self.k), dtype=np.float64)
        self.cross = np.zeros((4, 4, self.k), dtype=np.float64)
        self.hist_cross = np.zeros(4, dtype=np.float64)
        self.hist_energy = np.zeros(4, dtype=np.float64)

    def _prior(self):
        total = np.divide(
            self.hist_cross,
            self.hist_energy,
            out=np.full(4, self.prior_total),
            where=self.hist_energy > 0,
        )
        total = 0.07 + 0.8 * np.clip(total, 0.0, 1.0)
        return total[:, None] * self.var_prior_shares

    def coefficients(self, band):
        prior = self._prior()
        best = solve_simplex_qp(self.gram[band], self.cross[band], prior, penalty_scale=self.penalty, cap=self.cap)
        w = self.mix * best + (1.0 - self.mix) * prior
        return w * self.active_mask

    def predict(self, base, experts, stamps):
        result = base.copy().astype(np.float64)
        deltas = [split_bands(exp - base, stamps) for exp in experts]
        for band in range(4):
            weights = self.coefficients(band)  # (4, K)
            for j in range(self.k):
                result += weights[:, j] * deltas[j][band]
        return result

    def observe(self, base, experts, truth, stamps):
        stacked = np.stack(experts, axis=0)  # (K, N, H, W, 4)
        mean_exp = np.einsum("vk,knhwv->nhwv", self.var_prior_shares, stacked)
        d0 = mean_exp - base
        self.hist_cross += np.sum(d0 * (truth - base), axis=(0, 1, 2), dtype=np.float64)
        self.hist_energy += np.sum(d0 * d0, axis=(0, 1, 2), dtype=np.float64)
        exp_bands = [split_bands(exp - base, stamps) for exp in experts]
        y_bands = split_bands(truth - base, stamps)
        for band in range(4):
            # (N*H*W, 4, K) -> (4, N*H*W, K)
            x = np.stack([eb[band].reshape(-1, 4) for eb in exp_bands], axis=-1).transpose(1, 0, 2)
            xt = x.transpose(0, 2, 1)
            y = y_bands[band].reshape(-1, 4).T  # (4, N*H*W)
            self.gram[band] += xt @ x
            self.cross[band] += (xt @ y[..., None])[..., 0]


def project_unit_simplex(v):
    """Euclidean projection onto the unit simplex {w >= 0, sum(w) == 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(u) + 1)
    rho = ind[u - cssv / ind > 0][-1]
    theta = cssv[rho - 1] / float(rho)
    return np.maximum(v - theta, 0.0)


def solve_unit_simplex_qp(gram, cross, prior, active_mask, penalty_scale=0.75, steps=250):
    """Solve min_{w>=0, sum(w)=1, w_inactive=0} w^T (G + p I) w - 2 (c + p*prior)^T w per variable."""
    n_vars, k = cross.shape
    out = np.zeros((n_vars, k), dtype=np.float64)
    for v in range(n_vars):
        act = active_mask[v] > 0
        if not np.any(act):
            continue
        ga = gram[v][np.ix_(act, act)]
        ca = cross[v][act]
        pa = prior[v][act]
        pa = pa / max(pa.sum(), 1e-12)
        if not np.any(ga):
            out[v, act] = pa
            continue
        tr = float(np.trace(ga))
        pen = penalty_scale * tr + 1e-8
        q = ga + pen * np.eye(len(pa), dtype=np.float64)
        b = ca + pen * pa
        lip = float(np.linalg.eigvalsh(q)[-1])
        step = 1.0 / max(lip, 1e-12)
        w = pa.copy()
        y = w.copy()
        t = 1.0
        for _ in range(steps):
            w_next = project_unit_simplex(y - step * (q @ y - b))
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = w_next + ((t - 1.0) / t_next) * (w_next - w)
            if np.max(np.abs(w_next - w)) < 1e-10:
                w = w_next
                break
            w, t = w_next, t_next
        out[v, act] = w
    return out


class CenteredSimplexBlend:
    """Chronological symmetric unit-simplex blend centered on the prior ensemble (1-band or 4-band)."""

    def __init__(self, n_experts, *, penalty=0.75, prior_weights=None, channel_masks=None, use_bands=False):
        self.k = int(n_experts)
        self.penalty = float(penalty)
        self.use_bands = bool(use_bands)
        self.n_bands = 4 if self.use_bands else 1
        pw = np.ones(self.k, dtype=np.float64) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64)
        self.active_mask = np.ones((4, self.k), dtype=np.float64) if channel_masks is None else np.asarray(channel_masks, dtype=np.float64)
        self.prior = np.zeros((4, self.k), dtype=np.float64)
        for v in range(4):
            masked = pw * self.active_mask[v]
            self.prior[v] = masked / max(masked.sum(), 1e-12)
        self.gram = np.zeros((self.n_bands, 4, self.k, self.k), dtype=np.float64)
        self.cross = np.zeros((self.n_bands, 4, self.k), dtype=np.float64)

    def coefficients(self, band=0):
        return solve_unit_simplex_qp(
            self.gram[band], self.cross[band], self.prior, self.active_mask, penalty_scale=self.penalty
        )

    def _anchor(self, experts):
        stacked = np.stack(experts, axis=0)
        return np.einsum("vk,knhwv->nhwv", self.prior, stacked)

    def predict(self, base, experts, stamps):
        all_exps = [base, *experts]
        if not self.use_bands:
            w = self.coefficients(0)
            stacked = np.stack(all_exps, axis=0)
            return np.einsum("vk,knhwv->nhwv", w, stacked)
        anchor = self._anchor(all_exps)
        deltas = [split_bands(exp - anchor, stamps) for exp in all_exps]
        result = anchor.copy()
        for band in range(4):
            w = self.coefficients(band)
            for j in range(self.k):
                result += w[:, j] * deltas[j][band]
        return result

    def observe(self, base, experts, truth, stamps, weight=1.0):
        all_exps = [base, *experts]
        anchor = self._anchor(all_exps)
        yc = truth - anchor
        if not self.use_bands:
            x = np.stack([(exp - anchor).reshape(-1, 4) for exp in all_exps], axis=-1).transpose(1, 0, 2)
            xt = x.transpose(0, 2, 1)
            y = yc.reshape(-1, 4).T
            self.gram[0] += weight * (xt @ x)
            self.cross[0] += weight * (xt @ y[..., None])[..., 0]
            return
        exp_bands = [split_bands(exp - anchor, stamps) for exp in all_exps]
        y_bands = split_bands(yc, stamps)
        for band in range(4):
            x = np.stack([eb[band].reshape(-1, 4) for eb in exp_bands], axis=-1).transpose(1, 0, 2)
            xt = x.transpose(0, 2, 1)
            y = y_bands[band].reshape(-1, 4).T
            self.gram[band] += weight * (xt @ x)
            self.cross[band] += weight * (xt @ y[..., None])[..., 0]


class SimpleSimplexBlend:
    """Chronological N-expert convex blend without band splitting (e.g., for 00 UTC)."""

    def __init__(self, n_experts, *, penalty=0.35, mix=0.70, prior_total=0.10, cap=1.0):
        self.k = int(n_experts)
        self.penalty = float(penalty)
        self.mix = float(mix)
        self.prior_total = float(prior_total)
        self.cap = float(cap)
        self.gram = np.zeros((4, self.k, self.k), dtype=np.float64)
        self.cross = np.zeros((4, self.k), dtype=np.float64)

    def coefficients(self):
        prior = np.full((4, self.k), self.prior_total / self.k, dtype=np.float64)
        if not np.any(self.gram):
            return prior
        best = solve_simplex_qp(self.gram, self.cross, prior, penalty_scale=self.penalty, cap=self.cap)
        return self.mix * best + (1.0 - self.mix) * prior

    def predict(self, base, experts):
        result = base.copy().astype(np.float64)
        weights = self.coefficients()
        for j, exp in enumerate(experts):
            result += weights[:, j] * (exp - base)
        return result

    def observe(self, base, experts, truth):
        x = np.stack([(exp - base).reshape(-1, 4) for exp in experts], axis=-1).transpose(1, 0, 2)
        xt = x.transpose(0, 2, 1)
        y = (truth - base).reshape(-1, 4).T
        self.gram += xt @ x
        self.cross += (xt @ y[..., None])[..., 0]


def load_expert_map(source, start, stamps, active, shape, *, is_test=False):
    """Load an expert prediction for active (non-00 UTC) or full timestamps."""
    path = Path(source["test_path"] if (is_test and "test_path" in source) else source["path"])
    with np.load(path / f"{start}.npz") as archive:
        if not np.array_equal(archive["times"], stamps):
            raise ValueError(f"{path / f'{start}.npz'}: timestamps do not match query stamps.")
        key = source.get("key", "predictions")
        arr = archive[key].astype(np.float64)
    if arr.shape[0] == len(stamps):
        return arr[active], arr[~active]
    if arr.shape[0] == int(active.sum()):
        return arr, None
    raise ValueError(f"{path / f'{start}.npz'}: unexpected shape {arr.shape} for {len(stamps)} stamps.")


def evaluate_ensemble(
    data_dir,
    base_dir,
    expert_specs,
    *,
    zero_specs=None,
    penalty=0.15,
    mix=0.75,
    prior_weights=None,
    cap=1.0,
    zero_penalty=0.35,
    zero_mix=0.70,
    zero_prior=0.10,
    strict_channel_mask=False,
    blend_mode="multiscale",
    base_prior_weight=1.5,
    official_test=False,
    run_dir=None,
    csv_name="submission_meta.csv",
    verbose=True,
):
    """Run strictly chronological 439h evaluation (and optional official-test CSV export)."""
    data_dir = Path(data_dir)
    base_dir = Path(base_dir)
    times, _, truth, test_period = forecast_series(data_dir, include_test=official_test)
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if test_period:
        periods.append(test_period)

    channel_masks = None
    if strict_channel_mask or blend_mode != "multiscale":
        channel_masks = np.ones((4, len(expert_specs)), dtype=np.float64)
        for j, spec in enumerate(expert_specs):
            if "channels" in spec:
                channel_masks[:, j] = 0.0
                channel_masks[spec["channels"], j] = 1.0

    if blend_mode == "multiscale":
        blender = MultiScaleBlend(
            len(expert_specs), penalty=penalty, mix=mix, prior_weights=prior_weights, cap=cap, channel_masks=channel_masks
        )
    elif blend_mode in ("centered_simplex", "centered_band4"):
        pw_exp = np.ones(len(expert_specs), dtype=np.float64) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64)
        pw_full = np.concatenate([[float(base_prior_weight)], pw_exp])
        cm_full = np.concatenate([np.ones((4, 1), dtype=np.float64), channel_masks], axis=1)
        blender = CenteredSimplexBlend(
            len(expert_specs) + 1,
            penalty=penalty,
            prior_weights=pw_full,
            channel_masks=cm_full,
            use_bands=(blend_mode == "centered_band4"),
        )
    else:
        raise ValueError(f"Unsupported blend_mode: {blend_mode}")
    zero_blender = (
        SimpleSimplexBlend(len(zero_specs), penalty=zero_penalty, mix=zero_mix, prior_total=zero_prior)
        if zero_specs
        else None
    )

    errors, hours = [], []
    report = {"blocks": {}, "experts": [s["name"] for s in expert_specs]}
    if zero_specs:
        report["zero_experts"] = [s["name"] for s in zero_specs]

    for i, (start, end) in enumerate(periods):
        _, query = split_rows(times, start, end)
        stamps = times[query]
        active = utc_hours(stamps) != 0
        is_test = (start, end) == test_period
        if is_test:
            folder = base_dir / "e232-kaggle" / "e232"
        else:
            folder = base_dir / ("e232-aligned" if i else "e186-aligned")
        base = load_fold_predictions(folder / f"{start}.npz", stamps, (len(stamps), 70, 35, 4)).astype(np.float64)

        active_experts = []
        for spec in expert_specs:
            if "combine" in spec:
                parts = [load_expert_map(sub, start, stamps, active, base.shape, is_test=is_test)[0] for sub in spec["combine"]]
                w = spec.get("weights")
                if w is None:
                    arr = np.mean(parts, axis=0)
                else:
                    w = np.asarray(w, dtype=np.float64)
                    w = w / w.sum()
                    arr = sum(wi * pi for wi, pi in zip(w, parts))
            else:
                arr = load_expert_map(spec, start, stamps, active, base.shape, is_test=is_test)[0]
            if "channels" in spec:
                masked = base[active].copy()
                masked[..., spec["channels"]] = arr[..., spec["channels"]]
                arr = masked
            active_experts.append(arr)

        forecast = base.copy()
        forecast[active] = blender.predict(base[active], active_experts, stamps[active])

        zero_experts = []
        if zero_specs and np.any(~active):
            for spec in zero_specs:
                if "combine" in spec:
                    parts = [load_expert_map(sub, start, stamps, active, base.shape, is_test=is_test)[1] for sub in spec["combine"]]
                    zero_experts.append(np.mean(parts, axis=0))
                else:
                    _, z_arr = load_expert_map(spec, start, stamps, active, base.shape, is_test=is_test)
                    if z_arr is None:
                        raise ValueError(f"Zero-UTC expert {spec['name']} missing 00 UTC predictions.")
                    zero_experts.append(z_arr)
            forecast[~active] = zero_blender.predict(base[~active], zero_experts)

        np.clip(forecast[..., 0], 0.0, 100.0, out=forecast[..., 0])

        if is_test:
            if run_dir is None:
                raise ValueError("run_dir is required with official_test=True")
            from train.predict_e203 import save_fold, write_validated_csv
            from train.run_v5_reference import file_sha256

            run_dir = Path(run_dir)
            run_dir.mkdir(parents=True, exist_ok=False)
            save_fold(run_dir / "predictions" / f"{start}.npz", stamps, forecast)
            csv_path, rows = write_validated_csv(forecast, times[len(truth):], data_dir, run_dir, csv_name)
            report.update(csv=str(csv_path), csv_rows=int(rows), csv_sha256=file_sha256(csv_path))
            report["final_band_weights"] = [
                blender.coefficients(b).tolist() for b in range(getattr(blender, "n_bands", 4))
            ]
            if zero_blender is not None:
                report["final_zero_weights"] = zero_blender.coefficients().tolist()
            break

        actual = truth[np.flatnonzero(query)].astype(np.float64)
        if i:
            err = ((forecast - actual) ** 2).mean(axis=(1, 2))
            errors.append(err)
            hours.append(utc_hours(stamps))
            report["blocks"][start] = metrics(err)
            if verbose:
                print(f"  {start}: skill={report['blocks'][start]['skill']:.6f} rmse={np.round(report['blocks'][start]['rmse_rh_t_u_v'], 4)}", flush=True)

        blender.observe(base[active], active_experts, actual[active], stamps[active])
        if zero_blender is not None and np.any(~active):
            zero_blender.observe(base[~active], zero_experts, actual[~active])

    error = np.concatenate(errors)
    utc = np.concatenate(hours)
    report["pooled"] = metrics(error)
    report["delta_vs_e250"] = float(report["pooled"]["skill"] - E250_SKILL)
    report["utc"] = {str(h): round(metrics(error[utc == h])["skill"], 5) for h in np.unique(utc)}
    if verbose:
        print(f"POOLED 439h: {report['pooled']['skill']:.6f} (delta vs E250: {report['delta_vs_e250']:+.6f}) RMSE={np.round(report['pooled']['rmse_rh_t_u_v'], 5)}", flush=True)
        print("UTC:", report["utc"], flush=True)
    return report
