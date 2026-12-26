"""Constants and small helpers shared by the alignment steps."""
import json
import time
from pathlib import Path

import numpy as np

STEP = 2.0  # frame pixels per map row
CELL_Q, CELL_R = 16, 24  # cell size of the static maps (the C kernel uses the same numbers)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def cheb(x, y, dx, dy):
    X = np.polynomial.chebyshev.chebvander(x, dx)
    Y = np.polynomial.chebyshev.chebvander(y, dy)
    return (X[..., :, None] * Y[..., None, :]).reshape(x.shape + (-1,))


def robust_fit(A, y, w, it=8):
    ww = w.copy()
    for _ in range(it):
        p = np.linalg.lstsq(A * ww[:, None] ** .5, y * ww ** .5, rcond=1e-8)[0]
        r = y - A @ p
        s = 1.5 * np.sqrt(np.average(r ** 2, weights=ww)) + 1e-9
        ww = w / (1 + (r / s) ** 2) ** 2
    return p, r


def peak2(r):
    """Sub-pixel maximum and its contrast."""
    i, j = np.unravel_index(r.argmax(), r.shape)
    ii, jj = np.clip(i, 1, r.shape[0] - 2), np.clip(j, 1, r.shape[1] - 2)
    a, b, c = r[ii - 1:ii + 2, jj]
    d, e, f = r[ii, jj - 1:jj + 2]
    di = 0.5 * (a - c) / min(a - 2 * b + c, -1e-12)
    dj = 0.5 * (d - f) / min(d - 2 * e + f, -1e-12)
    return ii + np.clip(di, -1, 1), jj + np.clip(dj, -1, 1), r.max() / (r.std() + 1e-12)


class Rec:
    def __init__(self, path):
        self.path = Path(path)
        m = self.meta = json.loads((self.path / "meta.json").read_text())
        self.n, self.h, self.w = m["n"], m["h"], m["w"]
        self.im = np.memmap(self.path / "frames.raw", np.uint8, "r", shape=(self.n, self.h, self.w))
