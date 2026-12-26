"""Finds the groove on the mosaic: one continuous spiral, and whether the groove is the dark or the bright band."""
import numba as nb
import numpy as np
from scipy import ndimage as ndi, signal

from . import native
from .native import gauss1


def contrast_norm(M, W):
    """Evens out brightness and contrast of the mosaic locally."""
    some = W[::7, ::3]
    ok = W > 0.02 * np.median(some[some > 0])
    m = np.where(ok, M, 0)
    return m - native.gauss2(m, 40, 12)


def pitch_of(prof):
    """Typical distance between grooves, columns."""
    f = np.abs(np.fft.rfft(prof * np.hanning(prof.shape[1]), 8 * prof.shape[1], axis=1)) ** 2
    p = f.mean(0)
    k = np.arange(len(p)) / (8 * prof.shape[1])
    s = (k > 1 / 40) & (k < 1 / 4)
    return 1 / k[s][ndi.gaussian_filter1d(p, 12)[s].argmax()]


def find_tracks(M, W, dark=True, step=16):
    """Centre line of the whole spiral in playing order. Returns the line x, its first row and the groove pitch."""
    N, C = M.shape
    z = M  # contrast already normalised
    if dark:
        z = -z
    nb_ = N // step
    # profile averaged along the groove
    g = native.gauss2(z, step * 1.0, .01)[(np.arange(nb_) * N) // nb_]
    pitch = pitch_of(g)
    g = ndi.gaussian_filter1d(g, pitch * .07, axis=1)
    amp = np.sqrt(ndi.gaussian_filter(g ** 2, (20, pitch * 2), mode=("wrap", "nearest")))
    gn = g / (amp + .05 * np.percentile(amp, 95))

    def track(x0, rows):
        """Leads a ridge along the rows: a small step towards the local maximum."""
        x = x0.astype(float).copy()
        v = np.zeros_like(x)
        out = np.empty((len(rows), len(x)))
        off = np.linspace(-.35, .35, 15) * pitch
        for n, i in enumerate(rows):
            px = x + v
            s = ndi.map_coordinates(gn[i], (px[:, None] + off).reshape(1, -1), order=1, mode="nearest").reshape(len(x), -1)
            s = s - 1.2 * (off / (.35 * pitch)) ** 2
            w = np.exp((s - s.max(1, keepdims=True)) * 6)
            d = (w * off).sum(1) / w.sum(1)
            x = px + .5 * d
            v = .9 * v + .06 * d
            out[n] = x
        return out

    # start at the row with the clearest ridges
    q = ndi.uniform_filter1d(g ** 2, 9, axis=0, mode="wrap").mean(1)
    i0 = int(q.argmax())
    pk = signal.find_peaks(gn[i0], distance=pitch * .55, prominence=.35)[0]
    fwd = track(pk, (i0 + np.arange(nb_ + 1)) % nb_)  # a full turn: its end is the next turn
    end = fwd[-1]
    # direction of the spiral: the end of turn k meets the start of turn k+s
    d = np.array([(end[max(0, -s):len(pk) - max(0, s)] - pk[max(0, s):len(pk) + min(0, s)]) for s in (-1, 1)], dtype=object)
    med = [np.median(abs(d[0].astype(float))), np.median(abs(d[1].astype(float)))]
    s = -1 if med[0] < med[1] else 1
    # chain the turns
    nxt = np.full(len(pk), -1)
    for k in range(len(pk)):
        j = abs(end[k] - pk).argmin()
        if abs(end[k] - pk[j]) < pitch * .4 and j != k:
            nxt[k] = j
    chains, used = [], set()
    for k in (range(len(pk)) if s > 0 else range(len(pk) - 1, -1, -1)):
        if k in used:
            continue
        c = [k]
        used.add(k)
        while nxt[c[-1]] >= 0 and nxt[c[-1]] not in used:
            c.append(nxt[c[-1]])
            used.add(c[-1])
        chains.append(c)
    chains.sort(key=len, reverse=True)
    print(f"groove pitch {pitch:.2f} px, ridges {len(pk)}, turn chains {[len(c) for c in chains][:8]}, "
          f"spiral {'+' if s > 0 else '-'}, seam error {min(med):.2f} px")
    if len(chains) == 0 or len(chains[0]) < 3:
        raise ValueError("no continuous groove here")
    knots, i1 = spiral(g, fwd, i0, pitch, chains[0])
    start = (i1 * N) // nb_
    T = len(knots) / nb_
    if T < 2:  # too short to compare neighbouring turns
        raise ValueError(f"the groove can be followed for only {T:.1f} turns")
    print(f"spiral: {T:.1f} turns, columns {knots[0]:.0f}..{knots[-1]:.0f}, mean pitch {(knots[-1] - knots[0]) / T:.2f} px")
    pos = np.arange(len(knots)) * (N / nb_)
    x = np.interp(np.arange(int(T * N)), pos, ndi.gaussian_filter1d(knots, 3))
    return x, start, pitch


@nb.njit(cache=True)
def follow(gn, PM, U0, U1, xc, x0, i0, sgn, pitch, steps, hold):
    """Follows one continuous spiral: U0 + U1*(x-xc) is the common motion of the disc per step.

    PM is the map of groove distances: quiet passages are cut twice as densely.
    hold says how much to trust the distance to the previous turn where the ridge is unclear."""
    nb_, C = gn.shape
    out = np.full(steps, np.nan)
    qual = np.zeros(steps)
    x, v = x0, 0.0
    K = 17
    s = np.empty(K)
    gap = pitch
    qa = 1.4  # recent ridge clarity
    for n in range(steps):
        i = (i0 + sgn * n) % nb_
        if n == 0:
            u = 0.0
        elif sgn > 0:
            u = U0[(i - 1) % nb_] + U1[(i - 1) % nb_] * (x - xc)
        else:
            u = -(U0[i] + U1[i] * (x - xc))
        px = x + u + v
        has = n >= nb_
        nbh = out[n - nb_] if has else 0.0
        loc = PM[i, min(max(int(px), 0), C - 1)]
        blur = min(max(1.35 - qa, 0.0), 1.0)
        best = -1e9
        for k in range(K):
            o = (k / (K - 1) - .5) * .7 * loc
            xx = px + o
            a = int(np.floor(xx))
            if a < 1 or a > C - 3:
                return out, qual
            f = xx - a
            s[k] = gn[i, a] * (1 - f) + gn[i, a + 1] * f - 1.2 * (o / (.35 * loc)) ** 2
            if has:
                g = abs(xx - nbh) / loc
                if g < .6:
                    s[k] -= 20 * (.6 - g)
                s[k] -= hold * blur * ((abs(xx - nbh) - gap) / (.2 * loc)) ** 2
            best = max(best, s[k])
        sw = 0.0
        sd = 0.0
        for k in range(K):
            w = np.exp(6 * (s[k] - best))
            sw += w
            sd += w * (k / (K - 1) - .5) * .7 * loc
        d = sd / sw
        x = px + .4 * d
        v = .85 * v + .04 * d
        out[n] = x
        a = int(x)
        qual[n] = gn[i, a] * (1 - x + a) + gn[i, a + 1] * (x - a)
        qa += (qual[n] - qa) / 150
        if has:
            gap += (min(max(abs(x - nbh), .35 * pitch), 1.5 * pitch) - gap) / (100 + 1500 * blur)
    return out, qual


def pitch_map(gn, pitch):
    """Distance between neighbouring grooves everywhere on the mosaic (autocorrelation across)."""
    nb_, C = gn.shape
    lags = np.arange(max(3, int(.35 * pitch)), int(1.5 * pitch) + 2)
    e = lambda q: ndi.gaussian_filter(q, (12, .5 * pitch), mode=("wrap", "nearest"))
    p0 = e(gn * gn) + 1e-6
    A = []
    for l in lags:
        a = np.zeros_like(gn)
        h = l // 2
        a[:, h:C - (l - h)] = gn[:, :C - l] * gn[:, l:]
        A.append(e(a) / p0)
    A = np.stack(A)
    out = np.full(gn.shape, pitch, "f")
    best = np.full(gn.shape, .25, "f")  # ignore weak peaks
    for k in range(1, len(lags) - 1):  # first clear peak: multiples are weaker
        pk = (A[k] >= A[k - 1]) & (A[k] >= A[k + 1]) & (A[k] > best * 1.15)
        out[pk] = lags[k]
        best[pk] = A[k][pk]
    out = ndi.median_filter(out[::4, ::2], (9, 5), mode="nearest")
    out = np.repeat(np.repeat(out, 4, 0)[:nb_], 2, 1)[:, :C]
    return ndi.gaussian_filter(np.clip(out, .4 * pitch, 1.1 * pitch), (6, 2), mode=("wrap", "nearest")).astype("f8")


def sound_turns(x, q, nb_, pitch):
    """How many steps from the start the path follows a groove, and how well.

    The sum (clarity - threshold) grows on grooves and falls on smooth bands and past the edge;
    the end is where it peaks. A short quiet gap only lowers it slightly."""
    n = int(np.argmax(np.isnan(x))) if np.isnan(x).any() else len(x)
    if n > nb_:
        far = abs(x[nb_:n] - x[:n - nb_]) > 2.2 * pitch
        if far.any():
            n = nb_ + int(far.argmax())
    s = np.minimum(q[:n], 1.3) - .7
    if n > nb_:  # skipped a groove: a clear ridge is no excuse
        s[nb_:] -= 2 * (abs(x[nb_:n] - x[:n - nb_]) > 1.5 * pitch)
    c = np.cumsum(s)
    k = int(c.argmax())
    return k + 1, c[k] / nb_


def steady_ridges(g, U0, U1, xc, i0, pitch, sm=8):
    """Ridges averaged along the grooves after straightening the common motion of the disc."""
    nb_, C = g.shape
    pad = 3 * sm
    P = np.empty((nb_ + 2 * pad, C))
    P[pad] = np.arange(C)
    for n in range(pad, nb_ + 2 * pad - 1):
        i = (i0 + n - pad) % nb_
        P[n + 1] = P[n] + U0[i] + U1[i] * (P[n] - xc)
    for n in range(pad, 0, -1):
        i = (i0 + n - 1 - pad) % nb_
        P[n - 1] = P[n] - U0[i] - U1[i] * (P[n] - xc)
    rows = (i0 + np.arange(len(P)) - pad) % nb_
    S = np.stack([np.interp(P[n], np.arange(C), g[rows[n]]) for n in range(len(P))])
    S = ndi.gaussian_filter1d(S, sm, axis=0)
    S = ndi.gaussian_filter1d(S, pitch * .05, axis=1) - ndi.gaussian_filter1d(S, pitch * .5, axis=1)
    a = np.sqrt(ndi.gaussian_filter(S ** 2, (20, pitch * .6)))  # locally: quiet dense turns next to loud ones
    S /= a + .01 * np.percentile(a, 90)
    out = np.empty_like(g)
    for n in range(pad, pad + nb_):
        out[rows[n]] = np.interp(np.arange(C), P[n], S[n])
    return out


def spiral(g, fwd, i0, pitch, c):
    """The whole spiral as one path, from the middle of the longest chain in both directions."""
    nb_ = len(g)
    T = fwd[:, c]
    dv = ndi.gaussian_filter1d(np.diff(T, axis=0), 6, axis=0)
    xc = T.mean()
    U0, U1 = np.zeros(nb_), np.zeros(nb_)
    for n in range(nb_):
        X, y = T[n] - xc, dv[n]
        k = abs(y - np.median(y)) < 3 * np.median(abs(y - np.median(y))) + .02
        b, a = np.polyfit(X[k], y[k], 1)
        U0[(i0 + n) % nb_], U1[(i0 + n) % nb_] = a, b
    gn = steady_ridges(g, U0, U1, xc, i0, pitch)
    x0 = T[0, len(c) // 2]
    PM = pitch_map(gn, pitch)
    paths = []
    for sgn in (1, -1):
        c = []
        for hold in (0.0, 1.0, 4.0):
            p, q = follow(gn, PM, U0, U1, xc, x0, i0, sgn, pitch, nb_ * 300, hold)
            c.append((*sound_turns(p, q, nb_, pitch), hold, p, q))
        n, _, hold, p, q = max(c, key=lambda t: t[1])
        print(f"  {'forward' if sgn > 0 else 'backward'}: reliable", ", ".join(f"{t[0] / nb_:.1f} turns (hold {t[2]:.0f}, score {t[1]:.1f})" for t in c))
        paths.append((p[:n], q[:n]))
    (f, qf), (b, qb) = paths
    x, q = np.r_[b[:0:-1], f], np.r_[qb[:0:-1], qf]
    first = i0 - (len(b) - 1)
    m = ndi.uniform_filter1d(q, nb_)
    print("ridge clarity by turn:", m[::max(len(m) // 12, 1)].round(2))
    return x, first % nb_


def local_pitch(x, N, pitch):
    """Distance to the neighbouring turns at every point of the spiral."""
    d = np.abs(x[N:] - x[:-N])
    a, b = np.r_[d, d[-N:]], np.r_[d[:N], d]
    p = gauss1(np.minimum(a, b), N / 40)
    return np.clip(p, .4 * pitch, 1.3 * pitch).astype("f")


@nb.njit(parallel=True, cache=True)
def edges(M, x, row, off, L, R):
    """Edge = centroid of the brightness step on each side of the dark band."""
    C, K, mid = M.shape[1], len(off), len(off) // 2
    for n in nb.prange(len(x)):
        s = np.zeros(4)
        last = 0.0
        for k in range(K):
            q = min(max(x[n] + off[k], 0.0), C - 1.001)
            i = int(q)
            v = M[row[n], i] * (1 - q + i) + M[row[n], i + 1] * (q - i)
            if k:
                g, o = v - last, (off[k] + off[k - 1]) / 2
                if k <= mid and g < 0:
                    s[0] += g * g * o
                    s[1] += g * g
                elif k > mid and g > 0:
                    s[2] += g * g * o
                    s[3] += g * g
            last = v
        L[n], R[n] = s[0] / (s[1] + 1e-9), s[2] / (s[3] + 1e-9)


def groove_is_dark(M, x, start, pitch, fs):
    """Is the groove dark or bright? It depends on the light, so the picture decides.

    The cutter cuts both walls of a groove at once, so they are parallel. The edges of the land between
    grooves belong to different turns: following it would mix the previous turn into the sound.
    x runs along the dark bands; the edge pairs of the dark and the bright band are compared."""
    N, C = M.shape
    n = len(x)
    k = np.arange(n)
    row = (start + k) % N
    p = float(np.median(pitch))
    off = np.linspace(-.6, .6, 49) * p
    L, R = np.empty(n, "f"), np.empty(n, "f")
    edges(M.astype("f"), x.astype("d"), row, off, L, R)
    so = signal.butter(3, (100, 1000), "bandpass", fs=fs, output="sos")
    L, R = signal.sosfiltfilt(so, L), signal.sosfiltfilt(so, R)
    w = int(fs)

    def par(a, b):  # median over one-second pieces: the frame edge does not decide
        return float(np.median([np.corrcoef(a[i:i + w], b[i:i + w])[0, 1] for i in range(0, len(a) - w, w)]))
    dark, light = par(L, R), par(R[:-N], L[N:])
    print(f"edge parallelism: dark band {dark:.2f}, bright {light:.2f} -> the groove is {'dark' if dark >= light else 'bright'}")
    return dark >= light
