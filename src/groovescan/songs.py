"""Finds the pauses between songs, so that every song in the frame becomes a file of its own."""
import numpy as np
from scipy import ndimage as ndi, signal

SECTORS = 72  # the pause is looked for in every sector of the turn separately: the record sways
WIDE = 1.5  # a pause is at least this many groove distances wide
MIN_TURNS = 10  # shorter pieces are not songs but the edge of the picture


def spacing(p):
    """Distance between the ridges on both sides of every column (the larger of bright and dark ones)."""
    p = ndi.gaussian_filter1d(p, 1)
    w = np.zeros(len(p))
    for s in (p, -p):
        k = signal.find_peaks(s, prominence=.3 * p.std())[0]
        for a, b in zip(k, k[1:]):
            w[a:b] = np.maximum(w[a:b], b - a)
    return w


def find_pauses(M):
    """Returns a list of curves: the column of the pause in every row of the mosaic M (rows x columns)."""
    N, C = M.shape
    rows = (np.arange(SECTORS) + .5) * N / SECTORS
    P = np.array([M[int(r) - 50:int(r) + 50].mean(0) for r in rows])
    P -= ndi.gaussian_filter1d(P, 15, axis=1)
    P /= np.sqrt(ndi.gaussian_filter1d(P * P, 60, axis=1)) + 1e-6
    w = np.array([spacing(p) for p in P])
    pitch = ndi.median_filter(np.median(w, 0), 201)
    w /= np.maximum(pitch, 3)
    regular = abs(w - 1) < .35
    out = []
    score = np.minimum(w, 3)
    while True:
        # the best path round the turn; between sectors it may move by a few columns
        D, B = score[0].copy(), []
        for s in score[1:]:
            nb = np.stack([np.roll(D, d) - .05 * abs(d) for d in range(-6, 7)])
            B.append(nb.argmax(0) - 6)
            D = nb.max(0) + s
        c = [int(D[40:C - 40].argmax()) + 40]
        for b in B[::-1]:
            c.append(int(np.clip(c[-1] - b[c[-1]], 0, C - 1)))
        c = np.array(c[::-1])
        width = w[np.arange(SECTORS), c]
        if np.median(width) < WIDE or (width >= WIDE).mean() < .8:
            return sorted(out, key=lambda q: q.mean())
        # real grooves on both sides, otherwise it is the blurred edge or the end of the light
        p = pitch[int(np.median(c))]
        sides = [np.mean([regular[k, np.clip((x + s * p * np.arange(2, 2 + MIN_TURNS)).astype(int), 0, C - 1)]
                          for k, x in enumerate(c)]) for s in (-1, 1)]
        if min(sides) > .6:
            mid = []  # middle of the wide place in every sector
            for k, x in enumerate(c):
                a = b = x
                while a > 0 and w[k, a - 1] == w[k, x]:
                    a -= 1
                while b < C - 1 and w[k, b + 1] == w[k, x]:
                    b += 1
                mid.append((a + b) / 2)
            out.append(np.interp(np.arange(N), rows, ndi.median_filter(np.array(mid), 5)))
        for k, x in enumerate(c):
            score[k, max(0, x - int(3 * p)):x + int(3 * p)] = 0


def split(N, C, pauses):
    """Pieces between pauses: (first column, end column, left curve or None, right curve or None)."""
    edges = [None, *pauses, None]
    return [(0 if a is None else int(a.min()), C if b is None else int(b.max()) + 1, a, b) for a, b in zip(edges, edges[1:])]
