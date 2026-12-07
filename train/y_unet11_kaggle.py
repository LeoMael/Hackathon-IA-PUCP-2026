# %% [markdown]
# # Y11 · U-Net residual con ventana GFS ampliada y peso a datos recientes (AlpaCoin)
#
# Entrena una U-Net que corrige el GFS interpolado hacia el WRF de 3 km, **una vez por bloque de
# validación** (solo con horas anteriores al bloque) y una vez con todo el train para el test oficial.
# Guarda las predicciones en el mismo formato que `outputs/e232-aligned/` para mezclarlas con E250 en
# local (`python -m train.y_blend`).
#
# **Este notebook no envía nada a Kaggle.** Solo deja `y_unet11_outputs.zip` en la pestaña *Output*.
#
# Uso en Kaggle: *Add Input* → la competencia `hackathon-ia-pucp-2026` · *Accelerator* → GPU T4 ·
# *Save Version → Save & Run All*. Con los valores por defecto tarda ~1 h 15 min.

# %%
import glob
import json
import os
import shutil
import time
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import RegularGridInterpolator

# ---- Configuración ----
SEEDS = [0, 1, 2, 3, 4]    # miembros del ensamble por bloque
EPOCHS = 50
RECENCY_DAYS = 45          # vida media del peso por antigüedad (None = sin peso)
BATCH = 32
LR = 2e-3
WIDTH = 48                  # canales del primer nivel de la U-Net
OFFSETS = [-24, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12]   # horas GFS alrededor de t
MEANS = [(-72, 0), (-24, 0), (0, 24)]   # promedios GFS en ventanas [t+a, t+b]
SMOKE = os.environ.get("Y_SMOKE") == "1"   # prueba rápida local
if SMOKE:
    SEEDS, EPOCHS = [0], 1

BOUNDARIES = ["2024042100", "2024050500", "2024051900", "2024060200", "2024061600", "2024070100"]
CLIM_RMSE = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)   # denominadores de Kaggle
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = "/kaggle/working/y_unet11" if os.path.isdir("/kaggle/working") else ("outputs/y-unet-smoke" if SMOKE else "outputs/y-unet11")
os.makedirs(OUT, exist_ok=True)
print("device:", DEVICE, "| out:", OUT)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(f"data/{name}")
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# %%
# ---- Datos ----
with np.load(find("train.npz")) as a:
    t_train, X_train, Y = a["times"], a["X"].astype(np.float32), a["Y"].astype(np.float32)
with np.load(find("test.npz")) as a:
    t_test, X_test = a["times"], a["X"].astype(np.float32)
with np.load(find("static.npz")) as a:
    dem, wrf_lats, wrf_lons = a["dem"], a["wrf_lats"], a["wrf_lons"]
    gfs_lats, gfs_lons = a["gfs_lats"], a["gfs_lons"]

times = np.concatenate([t_train, t_test])
X = np.concatenate([X_train, X_test])          # GFS (N, 17, 13, 4), fila 0 = norte
n_train = len(t_train)


def hours_since(ts):
    base = datetime(2024, 1, 1)
    return np.array([int((datetime.strptime(s, "%Y%m%d%H") - base).total_seconds() // 3600) for s in ts])


abs_h = hours_since(times)
utc = abs_h % 24
index = {h: i for i, h in enumerate(abs_h)}

# GFS -> malla WRF (fila 0 = sur), bilineal con las coordenadas oficiales.
order = np.argsort(gfs_lats)
lat_g, lon_g = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
pts = np.stack([lat_g.ravel(), lon_g.ravel()], -1)
H0, W0 = lat_g.shape
def to_wrf(arr):
    vals = arr[:, order].transpose(1, 2, 0, 3).reshape(len(gfs_lats), len(gfs_lons), -1)
    f = RegularGridInterpolator((gfs_lats[order], gfs_lons), vals, bounds_error=False, fill_value=None)
    return f(pts).reshape(H0, W0, len(arr), 4).transpose(2, 0, 1, 3).astype(np.float32)


G = to_wrf(X)
# Promedios móviles sobre las horas disponibles (en la malla GFS; interpolar es lineal y conmuta).
csum = np.concatenate([np.zeros((1, *X.shape[1:])), np.cumsum(X, 0, dtype=np.float64)])
M = []
for a, b in MEANS:
    lo, hi = np.searchsorted(abs_h, abs_h + a), np.searchsorted(abs_h, abs_h + b, side="right")
    M.append(to_wrf(((csum[hi] - csum[lo]) / (hi - lo)[:, None, None, None]).astype(np.float32)))
M = np.stack(M, 1)                                # (N, len(MEANS), H, W, 4)
print("GFS interpolado:", G.shape)


def neighbor(i, k):
    """Fila del GFS a t+k horas; si falta, la más cercana hacia t (nunca cruza un hueco)."""
    while k:
        j = index.get(abs_h[i] + k)
        if j is not None:
            return j
        k -= int(np.sign(k))
    return i


WIN = np.array([[neighbor(i, k) for k in OFFSETS] for i in range(len(times))])
H, W = dem.shape
PH, PW = 72, 40                                  # padding divisible por 8
static = np.stack([
    (dem - dem.mean()) / dem.std(),
    np.broadcast_to(((wrf_lats - wrf_lats.mean()) / wrf_lats.std())[:, None], (H, W)),
    np.broadcast_to(((wrf_lons - wrf_lons.mean()) / wrf_lons.std())[None, :], (H, W)),
]).astype(np.float32)


# %%
# ---- Modelo ----
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, w=WIDTH):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(cin, w), block(w, 2*w), block(2*w, 4*w), block(4*w, 8*w)
        self.u3, self.d3 = nn.ConvTranspose2d(8*w, 4*w, 2, 2), block(8*w, 4*w)
        self.u2, self.d2 = nn.ConvTranspose2d(4*w, 2*w, 2, 2), block(4*w, 2*w)
        self.u1, self.d1 = nn.ConvTranspose2d(2*w, w, 2, 2), block(2*w, w)
        self.head = nn.Conv2d(w, 4, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)


# %%
# ---- Entrenamiento por bloque ----
def make_inputs(rows, mu, sd, bias, bsd):
    g = (G[WIN[rows]] - mu) / sd                       # (n, 7, H, W, 4)
    g = g.transpose(0, 1, 4, 2, 3).reshape(len(rows), -1, H, W)
    b = (bias[utc[rows]] / bsd).transpose(0, 3, 1, 2)  # sesgo horario por celda (4 canales)
    m = ((M[rows] - mu) / sd).transpose(0, 1, 4, 2, 3).reshape(len(rows), -1, H, W)
    ang = 2 * np.pi * utc[rows] / 24
    hour = np.stack([np.sin(ang), np.cos(ang)], 1)[:, :, None, None] * np.ones((1, 1, H, W), np.float32)
    st = np.broadcast_to(static, (len(rows), *static.shape))
    x = np.concatenate([g, m, b, st, hour], 1).astype(np.float32)
    return np.pad(x, ((0, 0), (0, 0), (0, PH - H), (0, PW - W)), mode="edge")


def fit_predict(train_rows, query_rows, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = G[train_rows].mean((0, 1, 2))
    sd = G[train_rows].std((0, 1, 2)) + 1e-6
    res = Y[train_rows] - G[train_rows]                 # residual WRF - GFS interpolado
    # Ancla: sesgo medio por celda y hora UTC (solo con filas de entrenamiento).
    bias = np.stack([res[utc[train_rows] == h].mean(0) if np.any(utc[train_rows] == h) else res.mean(0)
                     for h in range(24)])
    bsd = bias.std((0, 1, 2)) + 1e-6
    res = res - bias[utc[train_rows]]
    rsd = res.std((0, 1, 2)) + 1e-6
    xs = torch.from_numpy(make_inputs(train_rows, mu, sd, bias, bsd))
    ys = torch.from_numpy((res / rsd).transpose(0, 3, 1, 2).copy())
    age = abs_h[train_rows] - abs_h[train_rows].max()
    sw = np.exp2(age / (24 * RECENCY_DAYS)) if RECENCY_DAYS else np.ones(len(train_rows))
    sw = torch.from_numpy((sw / sw.mean()).astype(np.float32))
    # Pérdida ≈ métrica: error en unidades físicas dividido por la RMSE de climatología.
    wvar = torch.tensor((rsd / CLIM_RMSE) ** 2, device=DEVICE).view(1, 4, 1, 1)
    model = UNet(xs.shape[1]).to(DEVICE)
    ema = UNet(xs.shape[1]).to(DEVICE)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(xs) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=.15)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xs))
        for b in range(0, len(xs), BATCH):
            idx = perm[b:b + BATCH]
            xb, yb, wb = xs[idx].to(DEVICE), ys[idx].to(DEVICE), sw[idx].to(DEVICE).view(-1, 1, 1, 1)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                out = model(xb)[..., :H, :W]
            loss = (((out.float() - yb) ** 2) * wvar * wb).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(.995).add_(pm.detach(), alpha=.005)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
    ema.eval()
    xq = torch.from_numpy(make_inputs(query_rows, mu, sd, bias, bsd))
    with torch.no_grad():
        out = torch.cat([ema(xq[b:b + 64].to(DEVICE))[..., :H, :W].float().cpu()
                         for b in range(0, len(xq), 64)]).numpy()
    pred = G[query_rows] + bias[utc[query_rows]] + out.transpose(0, 2, 3, 1) * rsd
    pred[..., 0] = pred[..., 0].clip(0, 100)
    return pred


def skill(pred, truth):
    rmse = np.sqrt(((pred - truth) ** 2).mean((0, 1, 2)))
    return 1 - np.mean(rmse / CLIM_RMSE), rmse


# %%
periods = list(zip(BOUNDARIES, BOUNDARIES[1:])) + [("2024070200", None)]
report = {}
errors = []
for start, end in periods:
    t0 = time.time()
    train_rows = np.flatnonzero(times[:n_train] < start)
    if end is None:   # test oficial: todo el train, horas de Kaggle del test
        query = np.flatnonzero((np.arange(len(times)) >= n_train) & (utc % 3 == 0))
    else:
        query = np.flatnonzero((times[:n_train] >= start) & (times[:n_train] < end) & (utc[:n_train] % 3 == 0))
    if SMOKE:
        train_rows = train_rows[-300:]
    pred = np.mean([fit_predict(train_rows, query, s) for s in SEEDS], axis=0).astype(np.float32)
    np.savez(f"{OUT}/{start}.npz", times=times[query], predictions=pred)
    msg = f"{start}: {len(query)} filas, {time.time() - t0:.0f} s"
    if end is not None:
        sk, rmse = skill(pred, Y[query])
        report[start] = {"skill": float(sk), "rmse": rmse.tolist()}
        if start != BOUNDARIES[0]:
            errors.append(((pred - Y[query]) ** 2).mean((1, 2)))
        msg += f" | skill {sk:.5f} | RMSE {np.round(rmse, 4)}"
    print(msg, flush=True)

pooled = np.concatenate(errors)
sk = 1 - np.mean(np.sqrt(pooled.mean(0)) / CLIM_RMSE)
report["pooled_439h"] = float(sk)
print(f"\nU-Net sola en las 439 horas de desarrollo: {sk:.5f}  (E250 = 0.51207)")
json.dump({"config": dict(SEEDS=SEEDS, EPOCHS=EPOCHS, WIDTH=WIDTH, RECENCY_DAYS=RECENCY_DAYS, OFFSETS=OFFSETS, MEANS=MEANS, LR=LR), **report},
          open(f"{OUT}/report.json", "w"), indent=2)

# %%
shutil.make_archive(OUT + "_outputs", "zip", OUT)
print("Listo: descarga y_unet11_outputs.zip desde la pestaña Output.")
