"""U-Net residual (receta Y11) para entrenar en una GPU local pequeña.

Misma receta que `train/y_unet11_kaggle.py`, pero arma los lotes en la GPU a partir del GFS
interpolado (sin materializar todas las entradas en RAM), acepta variantes por línea de comandos
y guarda los pesos del ajuste del test oficial (`state_dict` + normalización) para la app.

Salida en `outputs/<nombre>/`: un `.npz` por periodo (`times`, `predictions`), igual que
`outputs/y-unet11/`, para mezclar con `python -m train.y_blend --variant nnmix --set nn_dir=...`.

Ejemplos:
    python -m train.y_unet_local --name y-unet-l0 --seeds 0 --epochs 50          # control
    python -m train.y_unet_local --name y-unet-l1 --init00 --seeds 0             # variante
    python -m train.y_unet_local --name y-unet-l0 --periods 2024061600           # un solo bloque
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import RegularGridInterpolator

BOUNDARIES = ["2024042100", "2024050500", "2024051900", "2024060200", "2024061600", "2024070100"]
TEST_START = "2024070200"
CLIM_RMSE = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--recency", type=float, default=45., help="vida media en días (0 = sin peso)")
    p.add_argument("--offsets", type=int, nargs="+", default=[-24, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12])
    p.add_argument("--means", default="-72:0,-24:0,0:24")
    p.add_argument("--init00", action="store_true", help="agrega GFS de las 00 UTC del día y horas desde 00 UTC")
    p.add_argument("--wind-weight", type=float, default=1., help="multiplica la pérdida de U,V")
    p.add_argument("--dropout", type=float, default=0.)
    p.add_argument("--periods", nargs="*", help="inicios de periodo a correr (por defecto todos + test)")
    p.add_argument("--no-test", action="store_true")
    p.add_argument("--terrain", action="store_true",
                   help="relieve dependiente del flujo: pendiente, orientación, TPI y viento de ladera GFS")
    p.add_argument("--tsmooth", action="store_true",
                   help="predice también t-1 y t+1 y guarda una versión suavizada en outputs/<nombre>-tsm/")
    return p.parse_args()


def hours_since(ts):
    base = datetime(2024, 1, 1)
    return np.array([int((datetime.strptime(str(s), "%Y%m%d%H") - base).total_seconds() // 3600) for s in ts])


def block(cin, cout, drop=0.):
    layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU(),
              nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU()]
    if drop:
        layers.append(nn.Dropout2d(drop))
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, cin, w=48, drop=0.):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.e4 = block(4 * w, 8 * w, drop)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), block(8 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), block(2 * w, w)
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


class Data:
    def __init__(self, args):
        d = args.data_dir
        with np.load(d / "train.npz") as a:
            t_train, X_train, self.Y = a["times"], a["X"].astype(np.float32), a["Y"].astype(np.float32)
        with np.load(d / "test.npz") as a:
            t_test, X_test = a["times"], a["X"].astype(np.float32)
        with np.load(d / "static.npz") as a:
            dem, wrf_lats, wrf_lons = a["dem"], a["wrf_lats"], a["wrf_lons"]
            gfs_lats, gfs_lons = a["gfs_lats"], a["gfs_lons"]
        self.times = np.concatenate([t_train, t_test])
        X = np.concatenate([X_train, X_test])
        self.n_train = len(t_train)
        self.abs_h = hours_since(self.times)
        self.utc = self.abs_h % 24
        index = {h: i for i, h in enumerate(self.abs_h)}

        order = np.argsort(gfs_lats)
        lat_g, lon_g = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
        pts = np.stack([lat_g.ravel(), lon_g.ravel()], -1)
        H, W = lat_g.shape
        self.H, self.W = H, W

        def to_wrf(arr):
            vals = arr[:, order].transpose(1, 2, 0, 3).reshape(len(gfs_lats), len(gfs_lons), -1)
            f = RegularGridInterpolator((gfs_lats[order], gfs_lons), vals, bounds_error=False, fill_value=None)
            return f(pts).reshape(H, W, len(arr), 4).transpose(2, 0, 1, 3).astype(np.float32)

        self.G = to_wrf(X)                                     # (N, H, W, 4)
        csum = np.concatenate([np.zeros((1, *X.shape[1:])), np.cumsum(X, 0, dtype=np.float64)])
        means = [tuple(int(v) for v in m.split(":")) for m in args.means.split(",")]
        M = []
        for a, b in means:
            lo = np.searchsorted(self.abs_h, self.abs_h + a)
            hi = np.searchsorted(self.abs_h, self.abs_h + b, side="right")
            M.append(to_wrf(((csum[hi] - csum[lo]) / (hi - lo)[:, None, None, None]).astype(np.float32)))
        self.M = np.stack(M, 1)                                # (N, nm, H, W, 4)

        def neighbor(i, k):
            while k:
                j = index.get(self.abs_h[i] + k)
                if j is not None:
                    return j
                k -= int(np.sign(k))
            return i

        offs = list(args.offsets)
        self.WIN = np.array([[neighbor(i, k) for k in offs] for i in range(len(self.times))])
        if args.init00:   # fila GFS de las 00 UTC del mismo día (o la más cercana hacia atrás)
            self.INIT = np.array([neighbor(i, -int(self.utc[i])) for i in range(len(self.times))])
        self.init00 = args.init00
        self.static = np.stack([
            (dem - dem.mean()) / dem.std(),
            np.broadcast_to(((wrf_lats - wrf_lats.mean()) / wrf_lats.std())[:, None], (H, W)),
            np.broadcast_to(((wrf_lons - wrf_lons.mean()) / wrf_lons.std())[None, :], (H, W)),
        ]).astype(np.float32)
        self.terrain = args.terrain
        if args.terrain:
            from scipy.ndimage import gaussian_filter
            z = dem.astype(np.float64)
            feats, self.slopes = [], []
            for sigma in (0, 3):                      # celda (3 km) y ~9 km
                zs = gaussian_filter(z, sigma) if sigma else z
                dzdy, dzdx = np.gradient(zs, 3000.)   # fila 0 = sur: eje 0 apunta al norte
                self.slopes.append(np.stack([dzdx, dzdy]).astype(np.float32))
            dzdx, dzdy = self.slopes[0]
            mag = np.hypot(dzdx, dzdy)
            asp = np.arctan2(dzdy, dzdx)
            tpi = [z - gaussian_filter(z, s) for s in (1, 4)]
            for f in (mag, np.sin(asp) * (mag > 0), np.cos(asp) * (mag > 0), *tpi):
                feats.append((f - f.mean()) / (f.std() + 1e-9))
            self.static = np.concatenate([self.static, np.stack(feats).astype(np.float32)])


class Batcher:
    """Arma las entradas normalizadas en la GPU para un conjunto de filas."""
    PH, PW = 72, 40

    def __init__(self, D, train_rows):
        self.D = D
        G = D.G
        self.mu = G[train_rows].mean((0, 1, 2))
        self.sd = G[train_rows].std((0, 1, 2)) + 1e-6
        res = D.Y[train_rows] - G[train_rows]
        tu = D.utc[train_rows]
        self.bias = np.stack([res[tu == h].mean(0) if np.any(tu == h) else res.mean(0) for h in range(24)])
        self.bsd = self.bias.std((0, 1, 2)) + 1e-6
        self.res = res - self.bias[tu]
        self.rsd = self.res.std((0, 1, 2)) + 1e-6
        dev = DEVICE
        mu, sd = torch.tensor(self.mu, device=dev), torch.tensor(self.sd, device=dev)
        self.Gn = ((torch.from_numpy(G).to(dev) - mu) / sd).permute(0, 3, 1, 2).contiguous()       # (N,4,H,W)
        self.Mn = ((torch.from_numpy(D.M).to(dev) - mu) / sd).permute(0, 1, 4, 2, 3).flatten(1, 2).contiguous()
        self.Bn = (torch.from_numpy(self.bias / self.bsd).to(dev)).permute(0, 3, 1, 2).contiguous()  # (24,4,H,W)
        self.St = torch.from_numpy(D.static).to(dev)
        self.WIN = torch.from_numpy(D.WIN).to(dev)
        self.utc = torch.from_numpy(D.utc).to(dev)
        self.INIT = torch.from_numpy(D.INIT).to(dev) if D.init00 else None
        self.UP = None
        if D.terrain:   # viento de ladera u·dz/dx + v·dz/dy con el GFS de cada hora, a dos escalas
            uv = torch.from_numpy(G[..., 2:4]).to(dev).permute(0, 3, 1, 2)          # (N,2,H,W) m/s
            ups = [(uv * torch.from_numpy(s).to(dev)).sum(1) for s in D.slopes]       # (N,H,W)
            ups = torch.stack(ups, 1)
            tr = torch.as_tensor(train_rows, device=dev)
            self.UP = (ups / (ups[tr].std(dim=(0, 2, 3), keepdim=True) + 1e-9)).contiguous()
            del uv, ups

    def inputs(self, rows):
        rows = torch.as_tensor(rows, device=DEVICE)
        n, H, W = len(rows), self.D.H, self.D.W
        g = self.Gn[self.WIN[rows]].flatten(1, 2)                  # (n, k*4, H, W)
        m = self.Mn[rows]
        b = self.Bn[self.utc[rows]]
        st = self.St.expand(n, -1, -1, -1)
        ang = 2 * np.pi * self.utc[rows].float() / 24
        parts = [g, m, b, st, torch.sin(ang).view(-1, 1, 1, 1).expand(n, 1, H, W),
                 torch.cos(ang).view(-1, 1, 1, 1).expand(n, 1, H, W)]
        if self.INIT is not None:
            lead = (self.utc[rows].float() / 23).view(-1, 1, 1, 1).expand(n, 1, H, W)
            parts += [self.Gn[self.INIT[rows]], lead]
        if self.UP is not None:
            parts.append(self.UP[rows])
        x = torch.cat(parts, 1)
        return F.pad(x, (0, self.PW - W, 0, self.PH - H), mode="replicate")


def fit_predict(D, args, train_rows, query_rows, seed, save_to=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    B = Batcher(D, train_rows)
    H, W = D.H, D.W
    ys = torch.from_numpy((B.res / B.rsd).transpose(0, 3, 1, 2).copy()).to(DEVICE)
    age = D.abs_h[train_rows] - D.abs_h[train_rows].max()
    sw = np.exp2(age / (24 * args.recency)) if args.recency else np.ones(len(train_rows))
    sw = torch.from_numpy((sw / sw.mean()).astype(np.float32)).to(DEVICE)
    wv = (B.rsd / CLIM_RMSE) ** 2
    wv[2:] *= args.wind_weight
    wvar = torch.tensor(wv, device=DEVICE).view(1, 4, 1, 1)
    cin = B.inputs(train_rows[:1]).shape[1]
    model = UNet(cin, args.width, args.dropout).to(DEVICE)
    ema = UNet(cin, args.width, args.dropout).to(DEVICE)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(train_rows) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=.15)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    tr = torch.from_numpy(train_rows).to(DEVICE)
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr), device=DEVICE)
        for b in range(0, len(tr), args.batch):
            idx = perm[b:b + args.batch]
            xb = B.inputs(tr[idx])
            yb, wb = ys[idx], sw[idx].view(-1, 1, 1, 1)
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
    with torch.no_grad():
        out = torch.cat([ema(B.inputs(query_rows[b:b + 64]))[..., :H, :W].float().cpu()
                         for b in range(0, len(query_rows), 64)]).numpy()
    pred = D.G[query_rows] + B.bias[D.utc[query_rows]] + out.transpose(0, 2, 3, 1) * B.rsd
    pred[..., 0] = pred[..., 0].clip(0, 100)
    if save_to is not None:
        save_to.mkdir(parents=True, exist_ok=True)
        torch.save(ema.state_dict(), save_to / f"unet_seed{seed}.pt")
        np.savez(save_to / "normalizacion.npz", mu=B.mu, sd=B.sd, bias=B.bias, bsd=B.bsd, rsd=B.rsd)
    del B, ys
    torch.cuda.empty_cache()
    return pred.astype(np.float32)


def skill(pred, truth):
    rmse = np.sqrt(((pred - truth) ** 2).mean((0, 1, 2)))
    return 1 - np.mean(rmse / CLIM_RMSE), rmse


def main():
    args = parse()
    out = Path("outputs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    D = Data(args)
    periods = list(zip(BOUNDARIES, BOUNDARIES[1:]))
    if not args.no_test:
        periods.append((TEST_START, None))
    if args.periods:
        periods = [p for p in periods if p[0] in args.periods]
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["config"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    print("device:", DEVICE, "| out:", out, flush=True)
    for start, end in periods:
        t0 = time.time()
        train_rows = np.flatnonzero(D.times[:D.n_train] < start)
        if end is None:
            query = np.flatnonzero((np.arange(len(D.times)) >= D.n_train) & (D.utc % 3 == 0))
        else:
            query = np.flatnonzero((D.times[:D.n_train] >= start) & (D.times[:D.n_train] < end) & (D.utc[:D.n_train] % 3 == 0))
        if args.tsmooth:   # filas vecinas t-1, t, t+1 (la misma fila si falta la hora)
            index = {h: i for i, h in enumerate(D.abs_h)}
            nb = np.array([[index.get(D.abs_h[i] + k, i) for k in (-1, 0, 1)] for i in query])
            allq = np.unique(nb)
            pos = np.searchsorted(allq, nb)
        else:
            allq = query
        preds = [fit_predict(D, args, train_rows, allq, s, out / "modelo" if end is None else None)
                 for s in args.seeds]
        full = np.mean(preds, axis=0).astype(np.float32)
        if args.tsmooth:
            pred = full[pos[:, 1]]
            sm = (.25 * full[pos[:, 0]] + .5 * full[pos[:, 1]] + .25 * full[pos[:, 2]]).astype(np.float32)
            (Path("outputs") / f"{args.name}-tsm").mkdir(parents=True, exist_ok=True)
            np.savez(Path("outputs") / f"{args.name}-tsm" / f"{start}.npz", times=D.times[query], predictions=sm)
            if end is not None:
                print(f"  suavizado: skill {skill(sm, D.Y[query])[0]:.5f}", flush=True)
        else:
            pred = full
        np.savez(out / f"{start}.npz", times=D.times[query], predictions=pred)
        msg = f"{start}: {len(query)} filas, {time.time() - t0:.0f} s"
        if end is not None:
            sk, rmse = skill(pred, D.Y[query])
            report[start] = {"skill": float(sk), "rmse": rmse.tolist()}
            msg += f" | skill {sk:.5f} | RMSE {np.round(rmse, 4)}"
        print(msg, flush=True)
        report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
