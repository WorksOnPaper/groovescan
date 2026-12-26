"""First estimate of the alignment: groove geometry, rotation speed, period and the path of every frame."""
import numpy as np
from scipy import fft, ndimage as ndi
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from . import native
from .common import STEP, cheb, log, peak2, robust_fit
from .native import chunks, pmap


def slope_field(R, idx):
    """Smooth field of groove slope dx/dy from the structure tensor."""
    A = R.im[idx].astype("f")
    mu = A.mean(0)
    s = 16

    def one(im):
        # true Gaussian derivatives: a central difference underestimates gx and biases the slope by a few percent
        gy = ndi.gaussian_filter(im - mu, 1.5, order=(1, 0))
        gx = ndi.gaussian_filter(im - mu, 1.5, order=(0, 1))
        return [ndi.uniform_filter(q, 48)[s::2 * s, s::2 * s] for q in (gx * gx, gx * gy, gy * gy)]

    J = np.sum(pmap(one, A), 0)
    coh = np.sqrt((J[0] - J[2]) ** 2 + 4 * J[1] ** 2) / (J.sum(0) - J[1] + 1e-9)
    ang = 0.5 * np.arctan2(2 * J[1], J[0] - J[2])
    y, x = np.mgrid[s:R.h:2 * s, s:R.w:2 * s][:, :J.shape[1], :J.shape[2]]
    w = np.sqrt(J[0] / J[0].max()) * np.clip((coh - .5) / .4, 0, 1) ** 2
    X, Y = x / R.w * 2 - 1, y / R.h * 2 - 1
    k = w.ravel() > 0.01
    p, r = robust_fit(cheb(X.ravel()[k], Y.ravel()[k], 4, 2), -np.tan(ang.ravel()[k]), w.ravel()[k])
    log(f"groove slope: residual {np.median(abs(r)):.4f}, usable cells {k.mean():.0%}")
    cols = np.flatnonzero((w > .05).sum(0) >= 2)
    return p, (x[0, cols[0]], x[0, cols[-1]])


def curve_map(R, p, L):
    """Integrates the slope outwards from the centre row: X(q, rho)."""
    rho = np.arange(R.w, dtype=float)
    X = np.empty((L, R.w))
    yc = (R.h - 1) / 2

    def f(x, y):
        x = np.clip(x, 0, R.w) / R.w * 2 - 1
        return cheb(x, np.full_like(x, y / R.h * 2 - 1), 4, 2) @ p

    for sgn in (1, -1):
        x = rho.copy()
        rng = range(L // 2, L) if sgn > 0 else range(L // 2, -1, -1)
        for i in rng:
            X[i] = x
            y = yc + (i - L // 2) * STEP
            x = x + sgn * STEP * f(x + sgn * STEP / 2 * f(x, y), y + sgn * STEP / 2)
    return X


def initial(R):
    rng = np.random.default_rng(0)
    L = int(R.h / STEP) // 2 * 2
    p, (r0, r1) = slope_field(R, np.sort(rng.choice(R.n, 48, False)))
    FX = curve_map(R, p, L).astype("f")
    yc = (R.h - 1) / 2
    FY = np.repeat((yc + (np.arange(L) - L // 2) * STEP)[:, None], R.w, 1).astype("f")
    log(f"grooves visible in columns {r0}..{r1}")

    def getter(FY, FX):
        """Strips without the stationary background: only the groove pattern, weighted by clarity."""
        some = np.linspace(0, R.n - 1, 160).astype(int)
        B, one = native.strip_sum(R, some, FY, FX), np.ones_like(FX)
        vs = (native.strip_hp(R, some[::4], FY, FX, B, one) ** 2).mean(0)
        vn = native.strip_hp(R, some[::4], FY, FX, B, one, mode=1).var(0)
        vs, vn = pmap(lambda q: ndi.gaussian_filter(q, 8), (vs, vn))  # signal and noise
        vn = vn * .08 + 1e-3  # noise after smoothing
        snr = np.maximum(vs / vn - 1, 0)
        wt = np.sqrt(snr / (snr + 3) / (vs + vn))
        # pixels outside the frame are stretched and would give a false stationary match
        ok = (FX > 2) & (FX < R.w - 5) & (FY > 2) & (FY < R.h - 3)
        ok = ndi.binary_erosion(ok, iterations=6, border_value=1)
        wt = wt * ok * ndi.gaussian_filter(ok.astype("f"), 3)
        return lambda idx, **kw: native.strip_hp(R, idx, FY, FX, B, wt, **kw)

    get = getter(FY, FX)
    c0, c1 = max(int(r0) - 20, 0), min(int(r1) + 20, R.w)

    # --- direction and step of rotation between neighbouring frames
    # A steady note repeats the pattern, so the correlation peak is not unique. Groove curvature bounds
    # the search: radius in pixels -> speed at the known rpm and frame rate.
    yy = (np.arange(L) - L // 2) * STEP
    ms = slice(L // 5, 4 * L // 5)
    cv = [np.polyfit(yy[ms], FX[ms, k], 2)[0] * 2 for k in np.linspace(r0 + 100, r1 - 100, 15).astype(int)]
    Rpx = 1 / max(abs(np.median(cv)), 1e-7)
    Vc = 2 * np.pi * Rpx * R.meta.get("rpm", 100 / 3) / 60 / R.meta["fps"] / STEP
    lo, hi = max(.6 * Vc, L // 14), min(1.6 * Vc, L - 40)
    if lo > .8 * hi:
        lo, hi = L // 14, L - 40  # implausible curvature: do not restrict
    j = np.sort(rng.choice(R.n - 1, min(96, R.n - 1), False))
    nf, lim = fft.next_fast_len(int(c1 - c0), True), 24
    lag = np.minimum(np.arange(2 * L), 2 * L - np.arange(2 * L))

    def corr(k):
        a, b = zab[0][k], zab[1][k]
        X = fft.rfft2(a, (2 * L, nf)) * fft.rfft2(b, (2 * L, nf)).conj()
        r = fft.irfft2(X, (2 * L, nf))
        r[:20] = r[-19:] = 0  # the same grooves in the same place, not motion
        X = fft.rfft2(r)
        return X / (abs(X) + abs(X).mean())

    acc = 0
    for part in (j[::3], j[1::3], j[2::3]):  # the remaining frames are used only while the peak is unclear
        zab = [get(part + d, c0=c0, c1=c1) for d in (0, 1)]
        for ch in chunks(len(part), 8):
            acc = acc + sum(pmap(corr, range(*ch)))
        r = fft.irfft2(acc, (2 * L, nf), workers=-1)
        r = np.concatenate([r[:, -lim:], r[:, :lim]], 1)
        r = r / np.sqrt(np.maximum(L - lag, L * .1))[:, None]
        r[(lag < lo) | (lag > hi)] = 0
        i, jx, q = peak2(r)
        if q > 15:
            break
    V = i if i < L else i - 2 * L
    log(f"radius from curvature {Rpx:.0f} px, allowed shift {lo:.0f}..{hi:.0f} rows")
    log(f"shift per frame: {V:.2f} rows ({abs(V) * STEP:.0f} px), peak contrast {q:.0f}")
    if q < 6:
        log("WARNING: weak peak, check focus and shutter speed")
    flip = V < 0
    if flip:  # rows must always grow with playing time
        FX, FY = FX[::-1].copy(), FY[::-1].copy()
        FX, FY = np.roll(FX, 1, 0), np.roll(FY, 1, 0)
        FX[0], FY[0] = FX[1], FY[1]
        V = -V
        get = getter(FY, FX)

    # --- speed as a function of radius, v(rho), and its change along the frame
    ov = int(L - V)  # overlap of neighbouring frames, rows
    j = np.sort(rng.choice(R.n - 1, min(R.n - 1, 144), False))
    BW, wr = 128, min(ov, 192) // 2 * 2
    if wr < 48:
        raise SystemExit("Neighbouring frames barely overlap: use a higher frame rate or a taller crop.")
    cols = np.arange(c0, c1 - BW + 1, 32)
    rows = np.linspace(0, ov - wr, 3).astype(int)
    Vi, wq, wc = int(round(V)), np.hanning(wr).astype("f"), np.hanning(BW).astype("f")
    acc = 0
    for part in np.array_split(j, max(len(j) // 48, 1)):
        za, zb = get(part), get(part + 1)

        def block(xy):  # correlation of one place in the frame, summed over all pairs
            y0, x0 = rows[xy[0]], cols[xy[1]]
            r = np.zeros((wr, 24), "f")
            for k in range(len(part)):
                native.paircorr(za[k, y0 + Vi:y0 + Vi + wr, x0:x0 + BW], zb[k, y0:y0 + wr, x0:x0 + BW], wq, wc, wr // 2, 12, r, .5)
            return r
        acc = acc + np.array(pmap(block, np.ndindex(len(rows), len(cols))))
    D = np.array([[i - wr // 2 + Vi, k - 12, q] for i, k, q in map(peak2, acc)]).reshape(len(rows), len(cols), 3)
    # d(rho, u) = v(rho) * (1 + b(rho) * u_mid)
    um = (rows + wr / 2 + V / 2 - L / 2)[:, None] / (L / 2) + 0 * cols[None]
    rr = (cols + BW / 2)[None] / R.w * 2 - 1 + 0 * um
    A = np.stack([rr ** i * um ** k for k in (0, 1) for i in range(4 if k == 0 else 2)], -1)
    ww = np.clip(D[..., 2] - 6, 0, 20)
    ww[abs(D[..., 0] - V) > .2 * V] = 0
    pv, res = robust_fit(A.reshape(-1, A.shape[-1]), D[..., 0].ravel(), ww.ravel() + 1e-9)
    log(f"speed by radius: {D[1, :, 0].round(1)[::4]}, residual {np.median(abs(res)):.2f} rows")

    rho = np.clip(np.arange(R.w), cols[0], cols[-1] + BW) / R.w * 2 - 1
    uu = (np.arange(L) - L // 2) / (L / 2)
    v = lambda u: sum(pv[i] * rho ** i for i in range(4)) + u * (pv[4] + pv[5] * rho)
    dT = V / np.stack([v(u) for u in uu])  # dq/du
    Tq = np.cumsum(dT, 0)
    Tq -= Tq[L // 2]
    qg = np.arange(L) - L // 2
    FY2, FX2 = np.empty_like(FY), np.empty_like(FX)
    for c in range(R.w):
        u = np.interp(qg, Tq[:, c], np.arange(L), left=-1, right=L)
        FY2[:, c] = np.interp(u, np.arange(L), FY[:, c], left=-9, right=-9)
        FX2[:, c] = np.interp(u, np.arange(L), FX[:, c], left=-9, right=-9)
    FX, FY = FX2, FY2
    get = getter(FY, FX)

    # --- rotation period and the motion of every frame
    P0 = 60 / R.meta.get("rpm", 100 / 3) * R.meta["fps"]
    if R.n < P0 * 1.3:
        raise SystemExit("The video is shorter than 1.3 turns: nothing to average and no way to close the turn.")
    hs, sr = 48, 10

    # all strips once: every second row, 8 bits
    Z = np.empty((R.n, L // 2, c1 - c0), np.int8)
    get(np.arange(R.n), mode=2, c0=c0, c1=c1, out=Z)
    log("strips ready")

    def pair_shift(ja, jb, off, full=False, hs=hs):
        """Shift (q, rho) between frames when b is displaced by off rows relative to a."""
        o, h2 = int(round(off / 2)), hs // 2
        n0 = L // 2 - abs(o)
        p = native.pow2(n0) // 2
        n0 = p if n0 < 1.06 * p else n0
        win = np.hanning(n0).astype("f")

        def one(jj):
            r = native.paircorr(Z[jj[0]][max(o, 0):][:n0], Z[jj[1]][max(-o, 0):][:n0], win, h2=h2, sr=sr)
            return r if full else peak2(ndi.gaussian_filter(r, (.5, .7)))

        res = pmap(one, zip(ja, jb))
        return sum(res) if full else np.array([(2 * (o + i - h2), k - sr, q) for i, k, q in res])

    best = []
    for P in range(int(P0 * .97), int(np.ceil(P0 * 1.03)) + 1):
        j = np.linspace(0, R.n - P - 1, min(64, R.n - P)).astype(int)
        if R.n - P < 16:
            break
        best.append((P, pair_shift(j, j + P, 0, True, int(V * .55))))
    # whatever all candidates share is the stationary pattern, not the record
    med = np.median([r for _, r in best], 0)
    tab = [(*peak2(r - med)[::-1][:1], P, 2 * (peak2(r - med)[0] - int(V * .55) // 2)) for P, r in best]
    log("candidates:", " ".join(f"{P}:{q:.0f}/{e:+.0f}" for q, P, e in tab))
    q, P, e = max(tab)
    log(f"period: {P} frames + {e:+.2f} rows, contrast {q:.0f}")
    if q < 7:
        log("WARNING: the turn does not close reliably, check rpm and fps")
    a = pair_shift(np.arange(R.n - 1), np.arange(1, R.n), Vi)
    log("neighbouring frames: median", np.median(a, 0).round(3), "spread", (np.percentile(a, 84, 0) - np.percentile(a, 16, 0)).round(3) / 2)
    b = pair_shift(np.arange(R.n - P), np.arange(P, R.n), int(round(e)))
    log("one turn apart: median", np.median(b, 0).round(3), "spread", (np.percentile(b, 84, 0) - np.percentile(b, 16, 0)).round(3) / 2)
    # a: a point at row q of frame j is seen at q - a in frame j+1, so t grows by a
    Vm = np.median(a[:, 0])
    Nf = P * Vm - np.median(b[:, 0])
    N = int(round(Nf))
    t = solve_path(R.n, P, a[:, 0], b[:, 0] + N, a[:, 2], b[:, 2], Vm)
    c = solve_path(R.n, P, a[:, 1] - np.median(a[:, 1]), b[:, 1], a[:, 2], b[:, 2], 0)
    c = -(c - c.mean())
    log(f"N = {N} rows per turn ({N / 60 * R.meta.get('rpm', 100 / 3):.0f} Hz), eccentricity ±{np.ptp(c) / 2:.1f} px")
    return dict(FX=FX, FY=FY, t=t, c=c, N=N, P=P, L=L, c0=c0, c1=c1, noise=1.05 * np.median(abs(np.diff(a[:, 0]))))


def solve_path(n, P, a, b, qa, qb, mean):
    """Weighted fusion of neighbour shifts and one-turn shifts into a single trajectory."""
    i = np.arange(n - 1)
    k = np.arange(n - P)
    rows = np.concatenate([i, i, n - 1 + k, n - 1 + k])
    cols = np.concatenate([i, i + 1, k, k + P])
    val = np.concatenate([-np.ones(n - 1), np.ones(n - 1), -np.ones(n - P), np.ones(n - P)])
    A = coo_matrix((val, (rows, cols)), (2 * n - 1 - P, n)).tocsr()
    y = np.concatenate([a, b])
    sg = np.concatenate([np.full(len(z), 1.05 * np.median(abs(np.diff(z))) + .05) for z in (a, b)])  # measurement noise
    q = np.concatenate([np.clip(z / np.median(z), .3, 1.4) ** 2 for z in (qa, qb)])
    w = q / sg ** 2
    log("measurement noise: neighbours {:.2f}, one turn apart {:.2f}".format(sg[0], sg[-1]))
    D2 = diags([1.0, -2.0, 1.0], [0, 1, 2], (n - 2, n)).tocsr()  # inertia of the disc
    x0 = mean * np.arange(n)
    ww = w.copy()
    for _ in range(25):
        K = A.T @ diags(ww) @ A + 10.0 * D2.T @ D2 + 1e-7 * diags([1.0], [0], (n, n))
        x = spsolve(K.tocsc(), A.T @ (ww * y) + 1e-7 * x0)
        r = (A @ x - y) / sg
        ww = w / (1 + (r / 3) ** 2) ** 2
    return x
