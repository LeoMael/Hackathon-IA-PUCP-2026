"""Experimento (no mejoró a Y17): ScaleBlend generalizado a K entradas: pesos no negativos (suma <= 1) por banda de escala y variable,
ridge hacia el prior histórico repartido en partes iguales y el mismo encogimiento 0.75/0.25 de E250."""
import os
import numpy as np
from scipy.optimize import nnls
from train.scale_blend import split_bands
from train.daily_transfer import HistoricalBlend

PEN = float(os.environ.get("KPEN", .15))
SHR = float(os.environ.get("KSHR", .25))


class KBlend:
    def __init__(self, k):
        self.k = k
        self.gram = np.zeros((4, 4, k, k))
        self.cross = np.zeros((4, 4, k))
        self.history = HistoricalBlend()

    def coefficients(self, band):
        prior = np.repeat((self.history.weights() / self.k)[:, None], self.k, axis=1)   # (4 var, k)
        out = np.empty((4, self.k))
        for v in range(4):
            g, c = self.gram[band, v], self.cross[band, v]
            lam = PEN * np.trace(g) * 2 / self.k + 1e-8
            # min w'Gw - 2c'w + lam|w - prior|^2, w >= 0  ->  NNLS con matriz aumentada
            A = np.linalg.cholesky(g + lam * np.eye(self.k) + 1e-9 * np.eye(self.k)).T
            b = np.linalg.solve(A.T, c + lam * prior[v])
            w, _ = nnls(A, b)
            if w.sum() > 1:
                w = w / w.sum()
            out[v] = w
        return (1 - SHR) * out + SHR * prior

    def predict(self, base, xs, stamps):
        result = base.copy()
        bands = [split_bands(x - base, stamps) for x in xs]
        for band in range(4):
            w = self.coefficients(band)
            for i in range(self.k):
                result += w[:, i] * bands[i][band]
        return result

    def observe(self, base, xs, truth, stamps):
        self.history.observe(base, np.mean(xs, 0), truth)
        bands = [split_bands(f - base, stamps) for f in (*xs, truth)]
        for band in range(4):
            x = np.stack([bands[i][band].reshape(-1, 4) for i in range(self.k)], -1).transpose(1, 0, 2)  # (4,N,k)
            y = bands[self.k][band].reshape(-1, 4).T                                                     # (4,N)
            self.gram[band] += x.transpose(0, 2, 1) @ x
            self.cross[band] += (x.transpose(0, 2, 1) @ y[..., None])[..., 0]
