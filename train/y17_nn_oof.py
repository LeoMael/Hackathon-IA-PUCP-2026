"""Experimento 3 (no mejoró a Y17). Predicciones U-Net fuera de muestra (OOF) para todas las horas de entrenamiento anteriores a cada corte.
Para el corte s: las filas con time < s se parten en K tramos contiguos por día; cada tramo se predice con una
U-Net entrenada con el resto de filas < s (nunca con datos >= s). Salida outputs/nn-oof/<s>.npz (times, pred f16)."""
import sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.argv = [sys.argv[0], "--name", "oof", "--wind-weight", "0.55", "--dropout", "0.2", "--epochs", "30"]
import train.y_unet_local as U  # noqa

K, SEED = 4, 0
args = U.parse()
args.data_dir = REPO / "data"
D = U.Data(args)
out = REPO / "outputs" / "nn-oof"
out.mkdir(parents=True, exist_ok=True)
for s in U.BOUNDARIES[:-1] + [U.TEST_START]:
    path = out / f"{s}.npz"
    if path.exists():
        continue
    t0 = time.time()
    before = np.flatnonzero(D.times[:D.n_train] < s)
    day = D.abs_h[before] // 24
    ud = np.unique(day)
    chunks = np.array_split(ud, K)
    pred = np.empty((len(before), D.H, D.W, 4), np.float16)
    for ch in chunks:
        q = np.isin(day, ch)
        pred[q] = U.fit_predict(D, args, before[~q], before[q], SEED).astype(np.float16)
    np.savez(path, times=D.times[before], pred=pred)
    sk = U.skill(pred.astype(np.float32)[D.utc[before] % 3 == 0], D.Y[before][D.utc[before] % 3 == 0])[0]
    print(s, len(before), "filas", f"OOF skill {sk:.4f}", f"{time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
