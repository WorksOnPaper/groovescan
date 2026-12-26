"""Refinement: alternates between building the mosaic and moving frames and geometry to match it."""
import numpy as np
from scipy import ndimage as ndi, signal

from . import native
from .common import CELL_Q, CELL_R, cheb, log, peak2, robust_fit
from .native import chunks, pmap


def up(m, L, C):
    """Cell map -> full resolution (linear along each axis)."""
    def w(n, cell, k):
        q = np.clip((np.arange(n) - cell / 2 + .5) / cell, 0, k - 1)
        return np.maximum(1 - abs(q[:, None] - np.arange(k)), 0)
    return (w(L, CELL_Q, m.shape[0]) @ m @ w(C, CELL_R, m.shape[1]).T).astype("f")


def static_mean(R, s, good):
    """Stationary illumination B(q, rho) in strip coordinates."""
    idx = np.flatnonzero(good)
    return native.strip_sum(R, idx[np.linspace(0, len(idx) - 1, min(len(idx), 640)).astype(int)], s["FY"], s["FX"])


def build(R, s, P6, idx, g):
    """Mosaic of frames idx: mean and weight."""
    num, den = native.deposit(R, idx, s["t"], P6, g, s["N"])
    some = den[::5, ::3]
    reg = 0.02 * np.median(some[some > 0]) + 1e-9  # weak regularisation where data is scarce

    def one(ab):
        q = slice(*ab)
        num[q] /= den[q] + np.float32(reg)
    pmap(one, chunks(len(num), 256))
    return num, den


def merge(MD):
    """Weighted mosaic of both halves."""
    out = np.empty_like(MD[0][0])

    def one(ab):
        q = slice(*ab)
        out[q] = sum(m[q] * d[q] for m, d in MD) / (sum(d[q] for _, d in MD) + np.float32(1e-9))
    pmap(one, chunks(len(out), 256))
    return out


def turning(z, good, u, K=3):
    """What repeats every turn: the groove centre is off the spindle, so frames sway with K harmonics."""
    j = np.linspace(-1, 1, len(z))
    A = np.stack([np.ones_like(j), j, j * j, j ** 3] + [f(k * u) * p for k in range(1, K + 1) for f in (np.cos, np.sin) for p in (1, j)], 1)
    c = robust_fit(A[good], z[good], np.ones(good.sum()))[0]
    return A @ c


def inertia(t, P6, good, fps, stiff=False, N=None, rough=0):
    """The disc cannot jerk between frames: smooths the measured motion with a local polynomial.
    Lost frames go where the sway of the turn puts them, not onto a straight line between neighbours."""
    n, i = len(t), np.arange(len(t))
    V = np.polyfit(i, t, 1)
    odd = lambda sec: max(5, int(sec * fps) // 2 * 2 + 1)

    u = 2 * np.pi * t / N

    def sm(z, sec):
        m = turning(z, good, u, 2 if rough else 3)
        z = np.interp(i, i[good], (z - m)[good])
        if rough:  # rough = frames per turn: keep only changes slower than a turn
            return ndi.gaussian_filter1d(ndi.uniform_filter1d(z, rough, mode="nearest"), rough / 4, mode="nearest") + m
        return signal.savgol_filter(z, min(odd(sec), n // 2 * 2 - 1), 3) + m

    # stiff: while the mosaic is forming motion must be very smooth, otherwise steps freeze into it
    t = sm(t - np.polyval(V, i), .35 if stiff else .18) + np.polyval(V, i)
    P6 = P6.copy()
    for k, sec in ((1, .5), (2, .5), (3, .5 if stiff else .12), (4, .5), (5, .5)):
        P6[:, k] = sm(P6[:, k], sec)
    return t, P6


def refind(R, s, P6, lost, B, G, M):
    """Frames that slipped: finds them again by a wide search against the mosaic. Returns t, x shift and confidence."""
    L, C, N = s["L"], R.w, s["N"]
    H = 48
    z = native.strip_hp(R, lost, s["FY"], s["FX"], B, (G[..., 0] * np.sqrt(G[..., 1])).astype("f"))
    wt = (G[..., 0] ** 2 * np.sqrt(G[..., 1])).astype("f")
    win = np.hanning(L).astype("f")

    def one(k):
        fl = int(np.floor(s["t"][lost[k]]))
        a = M[(fl - L // 2 + np.arange(L)) % N][:, 8:8 + C] * wt
        r = native.paircorr(np.ascontiguousarray(a), z[k], win, np.ones(C, "f"), h2=H, sr=16)
        i, j, q = peak2(ndi.gaussian_filter(r, .6))
        return fl + i - H, -(j - 16), q
    return np.array(pmap(one, range(len(lost)))).T


def relock(R, s, P6, good, g_, M):
    """Geometry cells stuck on the wrong groove: tests neighbouring positions in whole steps.

    Small Lucas-Kanade steps only see the nearest peak. Here every cell of the frame is correlated with
    the mosaic at shifts of up to +-4 px across and +-2 rows along. Returns corrections (rows, px)."""
    i = np.flatnonzero(good)
    i = i[np.linspace(0, len(i) - 1, min(len(i), 40)).astype(int)]
    sh = [(q, x) for x in range(-4, 5) for q in (-2, 0, 2)]
    rho = []
    for q, x in sh:
        P = P6.copy()
        P[:, 3] += x
        S = native.lk(R, i, s["t"] + q, P, g_, M, good, 0)[3]
        S = np.stack([ndi.gaussian_filter(S[..., k], .7) for k in (1, 2, 3)])
        rho.append(S[1] / np.sqrt(S[0] * S[2] + 1e-9))
    rho = np.array(rho).reshape(9, 3, *rho[0].shape)  # x, q, cells
    now, on = rho[4, 1], rho[:, 1]  # across the groove first
    kx = on.argmax(0)
    move = (on.max(0) > 1.15 * now + .03) & (on.max(0) > .15)
    kx = np.where(move, kx, 4)
    along = np.take_along_axis(rho, kx[None, None], 0)[0]
    kq = along.argmax(0)  # along the groove only for a clear reason: in quiet passages this shift is hardly visible
    kq = np.where(along.max(0) > 1.1 * along[1] + .05, kq, 1)
    d = (kq - 1.) * 2, kx - 4.
    return (*d, int(((d[0] != 0) | (d[1] != 0)).sum()))


def refine(R, s, iters=12):
    n, L, C, N = R.n, s["L"], R.w, s["N"]
    P6 = np.zeros((n, 6))
    P6[:, 3] = s["c"]
    good = np.ones(n, bool)
    half = np.arange(n) >= n // 2
    G = np.ones((L, C, 2), "f")
    B = static_mean(R, s, good)
    var = ndi.gaussian_filter(native.strip_sum(R, np.linspace(0, n - 1, 96).astype(int), s["FY"], s["FX"], B)[1], 8)
    G[..., 1] = 1 / (var + 1)
    ok = (s["FX"] > 1) & (s["FX"] < C - 4) & (s["FY"] > 1) & (s["FY"] < R.h - 2)
    G[..., 1] *= ok
    # Neighbouring frames matched poorly: trust the steady sway of the turn first, not them
    rough = s["noise"] > .4
    if rough:
        log(f"noisy start ({s['noise']:.2f} rows): motion restricted to harmonics of the turn at first")
        s["t"], P6 = inertia(s["t"], P6, good, R.meta["fps"], True, N, s["P"])
    # How many consecutive frames see the same spot. Only frames beyond the first are spare: without overlap
    # neighbouring frames are no longer tied to each other and slow drifts of the motion are never corrected.
    spare = max(1, int(L / abs(np.polyfit(np.arange(n), s["t"], 1)[0])))
    it = -1
    while (it := it + 1) < iters:
        idx = [np.flatnonzero(good & (half == h)) for h in (False, True)]
        sig = max(0.5, 1.6 - .4 * it)  # coarse to fine
        joint = it < iters - 4  # first a shared mosaic and full steps, at the end two independent halves
        g_ = native.geo(R, s["FY"], s["FX"], B, G)
        # until the last pass a subset of pixels is enough; it changes every time, so nothing is left out
        part = it if it < iters - 1 and n > 10 * s["P"] else -1
        few = min(4 if joint else 2, spare)
        MD = [build(R, s, P6, i[part % few::few] if part >= 0 else i, g_) for i in idx]
        if joint:
            Ms = [native.smooth(merge(MD), sig, sig * .5)] * 2
        else:
            Ms = [native.smooth(m, sig, sig * .5) for m, _ in MD]
        dP = np.zeros((n, 6))
        cor = np.zeros(n)
        S = 0
        for h in (0, 1):  # frames of one half are compared with the mosaic of the other
            q = np.flatnonzero(half == bool(h))
            A, y, cc, Sk = native.lk(R, q, s["t"], P6, g_, Ms[1 - h], good, part % 4 if part >= 0 else -1, 3)
            d = np.einsum("kii->ki", A)
            A = A + np.eye(6)[None] * (d * np.array([.001, .05, .05, .001, .05, .05]))[:, None] + 1e-9 * np.eye(6)
            dP[q] = np.linalg.solve(A, y[..., None])[..., 0]
            cor[q] = cc[:, 0] / np.sqrt(cc[:, 1] * cc[:, 2] + 1e-9)
            S = S + Sk
        s0, P0 = dict(s), P6.copy()  # the positions the mosaic was built with
        # e = g*(Mq*dt - Mr*dx): the true t is larger by dt, the true dx smaller by the solution
        step = np.clip(dP, -4, 4) * (1 if joint else .5)  # the halves move towards each other instead of swapping places
        s["t"] = s["t"] + step[:, 0]
        P6[:, 1:3] += step[:, 1:3]
        P6[:, 3:] -= step[:, 3:]
        lo = np.median(cor) - 6 * 1.48 * np.median(abs(cor - np.median(cor))) - .02
        # Dropping frames while the mosaic forms is dangerous: if one place is lost on every turn,
        # the mosaic tears there. So at first only frames that really slipped are dropped.
        early = it < iters - 5
        good = cor > (.5 * np.median(cor) if early else max(lo, .3 * np.median(cor)))
        if it >= 2 or rough:
            s["t"], P6 = inertia(s["t"], P6, good, R.meta["fps"], early, N, s["P"] if rough and it < 2 else 0)
        lost, back = np.flatnonzero(cor < .6 * np.median(cor)), 0
        if it >= 2 and joint and 0 < len(lost) < n / 2:
            tn, xn, q = refind(R, s, P6, lost, B, G, Ms[0])
            sure = (q > 10) & (np.hypot(tn - s["t"][lost], xn - P6[lost, 3]) > 1.5)  # an ordinary step will fix the close ones
            s["t"][lost[sure]], P6[lost[sure], 3], back = tn[sure], xn[sure], int(sure.sum())

        # static maps: contrast g, noise, geometry corrections
        S = np.stack([ndi.gaussian_filter(S[..., i], .8) for i in range(9)], -1) + 1e-9
        cnt = np.maximum(S[..., 0], 1)
        g = S[..., 2] / S[..., 3]
        rho2 = S[..., 2] ** 2 / (S[..., 1] * S[..., 3])
        nv = np.maximum(S[..., 1] - g * S[..., 2], 0) / cnt + .3
        keep = np.clip((np.sqrt(rho2) - .05) / .1, 0, 1)
        gu, vu, ku = up(g, L, C), up(1 / nv, L, C), up(keep, L, C)
        gu /= np.percentile(abs(g[keep > .5]), 90) if (keep > .5).any() else 1
        G = np.stack([gu * ku, vu], -1).astype("f")
        G[..., 1] *= ok
        # cell shifts from a 2x2 system
        a, b, c = g * g * S[..., 6], g * g * S[..., 8], g * g * S[..., 7]
        det = a * c - b * b + 1e-9
        yq, yr = g * S[..., 4], g * S[..., 5]
        dq, dr = (c * yq - b * yr) / det, (a * yr - b * yq) / det
        we = keep * rho2 * cnt
        sm = lambda z: ndi.gaussian_filter(np.clip(z, -2, 2) * we, 1) / (ndi.gaussian_filter(we, 1) + .02 * we.max())
        dq, dr = sm(dq), sm(dr)
        moved = 0
        if it in (iters - 8, iters - 6, iters - 4):
            eq, ex, moved = relock(R, s0, P0, good, g_, Ms[0])
            if moved:  # here the neighbours' correction exceeds a small step, so it replaces it
                m = ndi.gaussian_filter((ex != 0) | (eq != 0), .5, output=float)
                dq, dr = dq * (1 - m) + ndi.gaussian_filter(eq, .5), dr * (1 - m) - ndi.gaussian_filter(ex, .5)
        if it < iters - 6:
            # Smooth corrections only at first: a lens does not bend abruptly, and a cell that settled on the
            # neighbouring groove would drag the mosaic along. The robust fit rejects such cells.
            wf = (we / (we.max() + 1e-9)).ravel() ** .5
            u, r = (np.linspace(-1, 1, k) for k in dq.shape)
            Ap = cheb(np.broadcast_to(r, dq.shape).ravel(), np.repeat(u, len(r)), 12, 9)
            dq, dr = (np.clip((Ap @ robust_fit(Ap, z.ravel(), wf + 1e-9)[0]).reshape(z.shape), -3, 3) for z in (dq, dr))
            far = ndi.gaussian_filter(wf.reshape(dq.shape), 2)  # do not invent anything where no groove is visible
            far = np.clip(far / (.05 * far.max()), 0, 1)
            dq, dr = dq * far, dr * far
        dqu, dru = up(dq, L, C), up(dr, L, C)
        s["FX"] = s["FX"] - dru
        s["FY"] = s["FY"] - dqu * np.gradient(s["FY"], axis=0)
        if it < 2:
            B = static_mean(R, s, good)
        log(f"pass {it + 1}/{iters}: frame-mosaic correlation {np.median(cor):.3f}, "
            f"step t {np.std(dP[good, 0]):.3f} rows, x {np.std(dP[good, 3]):.3f} px, "
            f"geometry {np.abs(dq).max():.2f}/{np.abs(dr).max():.2f}, rejected {n - good.sum()}" + (f", recovered {back}" if back else "") + (f", cells moved {moved}" if moved else ""))
        if it == 5 and np.std(dP[good, 0]) > .5:
            iters += 6
            log(f"motion has not settled yet: {iters} passes instead of {iters - 6}")
    idx = [np.flatnonzero(good & (half == h)) for h in (False, True)]
    g_ = native.geo(R, s["FY"], s["FX"], B, G)
    out = [build(R, s, P6, i, g_) for i in idx]
    s.update(P6=P6, good=good, B=B, G=G, cor=cor)
    return [o[0] for o in out], [o[1] for o in out]
