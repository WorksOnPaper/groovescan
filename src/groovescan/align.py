"""Aligns the frames of a rotating record from any video, without a ready calibration.

Model. Camera and light stand still, the record turns. Mosaic coordinates:
  m   - angle in rows (N rows per turn), rho - radius in pixels of the centre row of the frame.
In frame j the mosaic point (m, rho) is seen at pixel
  y = FY[q, rho],  x = FX[q, rho] + dx_j,   q = m - t_j - dt_j
where FX, FY are the static geometry (groove curvature, perspective, distortion), and t_j with the
small linear corrections dx_j, dt_j is the motion of each frame.
"""
import threading

import numpy as np

from .common import Rec, log
from .initial import initial
from .refine import refine


def align(work):
    """work/frames.raw -> align.npz, mosaic.npy, weight.npy. Returns the mosaics and weights of both video halves."""
    R = Rec(work)
    log(f"{R.n} frames {R.w}x{R.h}, {R.n / R.meta['fps']:.1f} s")
    s = initial(R)
    M, D = refine(R, s)
    np.savez(R.path / "align.npz", **s)

    def save(name, q):
        f = np.lib.format.open_memmap(R.path / f"{name}.npy", "w+", np.float32, (2, *q[0].shape))
        for h in (0, 1):
            f[h] = q[h]

    # ordinary threads: the sound can be computed without waiting, and the program does not exit until everything is saved
    for a in (("mosaic", M), ("weight", D)):
        threading.Thread(target=save, args=a).start()
    log("saved align.npz; writing mosaic.npy and weight.npy")
    return M, D
