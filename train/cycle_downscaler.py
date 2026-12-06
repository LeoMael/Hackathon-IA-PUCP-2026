"""Train a local and regional downscaler anchored to each UTC day's GFS state."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from train.calibracion_gfs import (
    KAGGLE_CLIMATOLOGY_RMSE, ROLLING_BOUNDARIES, interpolate_gfs, split_rows, utc_hours,
)


class CycleDownscaler(nn.Module):
    def __init__(self, channels):
        super().__init__()
        width = 24
        self.stem = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.GroupNorm(6, width), nn.GELU())
        self.local = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(6, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, dilation=2, padding=2),
        )
        self.regional = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GroupNorm(6, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
        )
        self.head = nn.Sequential(nn.GELU(), nn.Conv2d(width, 4, 1))

    def forward(self, fields):
        stem = self.stem(fields)
        regional = F.interpolate(self.regional(stem), size=stem.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(stem + self.local(stem) + regional)


def cycle_features(times, values):
    """Construct causal GFS features and mark rows with an exact same-day anchor."""
    timestamps = [datetime.strptime(stamp, "%Y%m%d%H") for stamp in times]
    if not timestamps or len(timestamps) != len(values) or any(
        previous >= current for previous, current in zip(timestamps, timestamps[1:])
    ):
        raise ValueError("GFS rows require matching, strictly increasing UTC timestamps.")
    index = {timestamp: row for row, timestamp in enumerate(timestamps)}
    midnight = [timestamp.replace(hour=0) for timestamp in timestamps]
    initial = np.array([index.get(start, row) for row, start in enumerate(midnight)])
    anchored = np.array([start in index for start in midnight])
    features = [values, values - values[initial]]
    for lag in (3, 6):
        earlier = [timestamp - timedelta(hours=lag) for timestamp in timestamps]
        previous = [index.get(old, row) if old >= midnight[row] else row for row, old in enumerate(earlier)]
        features.append(values - values[previous])
    running = np.empty_like(values)
    total = np.zeros_like(values[0])
    day = None
    count = 0
    for row, start in enumerate(midnight):
        if start != day:
            day = start
            total.fill(0)
            count = 0
        total += values[row]
        count += 1
        running[row] = total / count
    features.append(running - values[initial])
    return np.concatenate(features, axis=-1), initial, anchored


def train_stage(fields, initial, terrain, hours, truth, fit, query, device, *, epochs, choose_epoch):
    # Re-estimate all normalization and anchoring statistics within this training stage.
    climate_change = np.zeros((24, *truth.shape[1:]), dtype=np.float32)
    for hour in range(1, 24):
        rows = fit & (hours == hour)
        if not rows.any():
            raise ValueError(f"No fitting data at {hour:02d} UTC.")
        climate_change[hour] = (truth[rows] - initial[rows]).mean(axis=0)
    inputs = fields[fit]
    mean = inputs.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    scale = inputs.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32).clip(min=1e-6)
    del inputs

    def tensors(rows):
        weather = (fields[rows] - mean) / scale
        angle = hours[rows, None, None] * (np.pi / 12)
        phase = np.stack(np.broadcast_arrays(np.sin(angle), np.cos(angle)), axis=-1).astype(np.float32)
        features = np.concatenate(
            (weather, np.broadcast_to(terrain, (*weather.shape[:-1], terrain.shape[-1])),
             np.broadcast_to(phase, (*weather.shape[:-1], 2))),
            axis=-1,
        )
        anchor = initial[rows] + climate_change[hours[rows]]
        return torch.from_numpy(np.moveaxis(features, -1, 1)).contiguous().to(device), anchor

    training, anchor = tensors(fit)
    query_inputs, query_anchor = tensors(query)
    denoms = KAGGLE_CLIMATOLOGY_RMSE.astype(np.float32)
    target = (truth[fit] - anchor) / denoms
    target = torch.from_numpy(np.moveaxis(target, -1, 1)).contiguous().to(device)
    torch.manual_seed(42)
    shuffle = np.random.default_rng(42)
    model = CycleDownscaler(training.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    batches = 32

    def forecast():
        model.eval()
        with torch.no_grad():
            residual = torch.cat([model(batch).cpu() for batch in query_inputs.split(batches)]).numpy()
        predicted = query_anchor + np.moveaxis(residual, 1, -1) * denoms
        np.clip(predicted[..., 0], 0, 100, out=predicted[..., 0])
        return predicted

    best_error = np.inf
    best_epoch = 1
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in np.array_split(shuffle.permutation(len(training)), (len(training) + batches - 1) // batches):
            optimizer.zero_grad(set_to_none=True)
            squared = (model(training[batch]) - target[batch]).square().mean(dim=(0, 2, 3))
            loss = (squared + 1e-8).sqrt().mean()
            loss.backward()
            optimizer.step()
        if choose_epoch:
            rmse = np.sqrt(np.mean((forecast() - truth[query]) ** 2, axis=(0, 1, 2), dtype=np.float64))
            error = (rmse / denoms).mean()
            if not np.isfinite(error):
                raise ValueError(f"Nonfinite inner validation error at epoch {epoch}.")
            print(f"  inner epoch {epoch:02d}: {1 - error:.6f}", flush=True)
            if error < best_error:
                best_error, best_epoch = error, epoch
            if epoch - best_epoch >= 4:
                break
        else:
            print(f"  refit epoch {epoch:02d}/{epochs:02d}", flush=True)
    return best_epoch if choose_epoch else forecast()


def run(data_dir, output_dir, starts):
    with np.load(data_dir / "train.npz") as dataset, np.load(data_dir / "static.npz") as grid:
        times, raw, truth = dataset["times"], dataset["X"], dataset["Y"]
        cycle, initial_index, anchored = cycle_features(times, raw)
        fields = interpolate_gfs(cycle, grid)
        elevation = grid["dem"].astype(np.float32)
        north, east = np.gradient(elevation)
        terrain = (np.stack((elevation / 3000, north / 500, east / 500), axis=-1)).astype(np.float32)
    initial = fields[initial_index, ..., :4]
    hours = utc_hours(times)
    eligible = anchored & (hours != 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    for start in starts:
        boundary = ROLLING_BOUNDARIES.index(start)
        fit, validation = split_rows(times, start, ROLLING_BOUNDARIES[boundary + 1])
        query = validation & eligible
        fit &= eligible
        cutoff = datetime.strptime(start, "%Y%m%d%H")
        inner_cutoff = (cutoff - timedelta(days=10)).strftime("%Y%m%d%H")
        gap_start = (cutoff - timedelta(days=11)).strftime("%Y%m%d%H")
        inner_fit = fit & (times < gap_start)
        inner_query = fit & (times >= inner_cutoff) & (hours % 3 == 0)
        if not inner_fit.any() or not inner_query.any() or not query.any():
            raise ValueError(f"No eligible chronological split for {start}.")
        print(f"{start} ({device}): {fit.sum()} training rows, {query.sum()} eligible holdout rows.", flush=True)
        epochs = train_stage(fields, initial, terrain, hours, truth, inner_fit, inner_query, device,
                             epochs=16, choose_epoch=True)
        prediction = train_stage(fields, initial, terrain, hours, truth, fit, query, device,
                                 epochs=epochs, choose_epoch=False)
        fallback = fields[validation, ..., :4].copy()
        np.clip(fallback[..., 0], 0, 100, out=fallback[..., 0])
        available = eligible[validation]
        fallback[available] = prediction
        np.savez_compressed(output_dir / f"{start}.npz", times=times[validation], predictions=fallback, available=available)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-start", nargs="+", choices=ROLLING_BOUNDARIES[:-1], required=True)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.block_start)


if __name__ == "__main__":
    main()
