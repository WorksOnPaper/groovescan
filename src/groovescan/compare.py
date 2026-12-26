"""Measures recordings against a reference file (or against each other).

The reference only measures: it defines the time grid but corrects nothing in the sound.
All signals get identical processing: the same filter, the same noise reduction, the same loudness."""
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy import fft, ndimage as ndi, signal
from scipy.interpolate import PchipInterpolator

from .sound import denoise

FS = 16000


def load_audio(p):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(FS), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, "f4").astype("d")


def resample(x, fs):
    x = signal.sosfiltfilt(signal.butter(8, .47 * min(FS, fs), fs=fs, output="sos"), x)
    k = 4  # x4 first, then cubic interpolation onto the FS grid
    u = signal.resample_poly(x, k, 1)
    n = int(len(x) * FS / fs)
    return ndi.map_coordinates(u, [np.arange(n) * fs / FS * k], order=3)


def bp(x, lo, hi, fs=FS):
    return signal.sosfiltfilt(signal.butter(4, (lo, hi), "bandpass", fs=fs, output="sos"), x)


@nb.njit(cache=True)
def viterbi(r, stiff):
    """Delay curve: maximum total correlation minus a penalty for abrupt changes (up to 6 samples per step)."""
    T, K = r.shape
    S = r[0].copy(); back = np.zeros((T, K), np.int32)
    for i in range(1, T):
        Q = np.empty(K)
        for k in range(K):
            best, arg = -1e9, k
            for o in range(max(0, k - 6), min(K, k + 7)):
                v = S[o] - stiff * (k - o) ** 2
                if v > best:
                    best, arg = v, o
            Q[k] = best + r[i, k]; back[i, k] = arg
        S = Q
    j = np.zeros(T, np.int64); j[-1] = S.argmax()
    for i in range(T - 1, 0, -1):
        j[i - 1] = back[i, j[i]]
    return j


def align_to(ref, x, rpm=100 / 3):
    """Time map x -> ref: coarse speed and offset, then smooth drift. Returns x on the grid of ref."""
    rb = bp(ref, 80, 1500)
    xb = bp(x, 80, 1500)
    # where every 4-second piece lies; speed ±3%
    D = 4
    rl, xl = bp(ref, 80, 1200)[::D], bp(x, 80, 1200)[::D]
    W = 4 * FS // D
    nf = fft.next_fast_len(len(rl) + W, True)
    FR = fft.rfft(rl.astype("f"), nf)
    cs = np.r_[0, np.cumsum(rl ** 2)]
    e = np.sqrt(np.maximum(cs[W:] - cs[:-W], 1e-3 * W * np.mean(rl ** 2)))
    P = np.arange(0, len(xl) - 1.05 * W, W).astype(int)

    def place(m, sps):
        o = []
        for sp in sps:
            s2 = np.interp(m + np.arange(W) * sp, np.arange(len(xl)), xl).astype("f")
            r = abs(fft.irfft(FR * fft.rfft(s2, nf).conj(), nf)[:len(e)]) / e / np.sqrt((s2 ** 2).sum() + 1e-12)
            k = int(r.argmax())
            o.append((r[k], k * D - m * D / sp, sp))
        return max(o)
    few = [place(m, np.arange(.97, 1.0301, .002)) for m in P[np.linspace(1, len(P) - 2, 9).astype(int)]]
    sp = float(np.median([c[2] for c in few if c[0] > np.median([d[0] for d in few])]))
    G = [place(m, (sp - .002, sp, sp + .002)) for m in P]
    pk = np.array([c[0] for c in G]); pos = np.array([c[1] + m * D / c[2] for c, m in zip(G, P)])
    # the line most pieces agree on (choruses repeat, so not every piece is in its place)
    top = (0, None)
    for i in range(len(P)):
        for j in range(i + 3, len(P)):
            v = (pos[j] - pos[i]) / ((P[j] - P[i]) * D)
            if .965 < v < 1.035:
                ok = abs(pos - pos[i] - v * (P - P[i]) * D) < .15 * FS
                if pk[ok].sum() > top[0]:
                    top = (pk[ok].sum(), ok)
    ok = top[1]
    print(f"  pieces on one line {ok.sum()} of {len(P)}")
    line = np.polyfit(P[ok] * D, pos[ok], 1)
    sp = 1 / line[0]
    res_ = ndi.median_filter(pos[ok] - np.polyval(line, P[ok] * D), 3)
    at = P[ok] * D
    where = lambda n: np.polyval(line, n) + np.interp(n, at, res_)
    # fine tracking
    knots_x, knots_r, q = [], [], []
    h = int(1.0 * FS)
    order = np.arange(h, len(x) - 3 * h, h // 2)
    for m in order:
        seg = np.interp(np.arange(0, 2 * h, sp), np.arange(2 * h), xb[m:m + 2 * h])
        c = where(m)
        srch = 500
        r0 = int(round(c)) - srch
        if r0 < 0 or r0 + len(seg) + 2 * srch > len(rb):
            continue
        r = signal.correlate(rb[r0:r0 + len(seg) + 2 * srch], seg, "valid")
        cs = np.r_[0, np.cumsum(rb[r0:r0 + len(seg) + 2 * srch] ** 2)]
        e = np.sqrt(np.maximum(cs[len(seg):] - cs[:-len(seg)], 0) * (seg ** 2).sum() + 1e-20)
        r = r / e
        k = int(abs(r).argmax())
        v = abs(r[k])
        if v > .25:
            p = np.sign(r[k]) * r[max(k - 1, 0):k + 2]
            d = .5 * (p[0] - p[2]) / (p[0] - 2 * p[1] + p[2] - 1e-12) if len(p) == 3 else 0
            cur = r0 + k + np.clip(d, -1, 1)
            knots_x.append(m + h)
            knots_r.append(cur + h / sp)
            q.append(np.sign(r[k]) * v)
    kx, kr, q = map(np.array, (knots_x, knots_r, q))
    if len(kx) < 8:
        raise SystemExit("Time alignment failed: the recordings do not match.")
    dev = kr - kx / sp
    ok = abs(dev - ndi.median_filter(dev, 9)) < 25
    kx, kr = kx[ok], ndi.gaussian_filter1d((kr - kx / sp)[ok], 1.0) + kx[ok] / sp
    keep = np.r_[True, np.diff(kr) > 0]
    kx, kr = kx[keep], kr[keep]
    # weak ends without their own anchors: extend along the coarse line
    for n in np.arange(kx[0] - h, 0, -h):
        kx, kr = np.r_[n, kx], np.r_[kr[0] - (where(kx[0]) - where(n)), kr]
    for n in np.arange(kx[-1] + h, len(x) - 1, h):
        kx, kr = np.r_[kx, n], np.r_[kr, kr[-1] + where(n) - where(kx[-1])]
    k = (kr > 0) & (kr < len(ref) - 1); kx, kr = kx[k], kr[k]
    k = np.r_[True, np.diff(kr) > 0]; kx, kr = kx[k], kr[k]
    f = PchipInterpolator(kr, kx)
    t = np.arange(int(kr[0]), int(kr[-1]))
    # A single short window cannot be trusted: on repetitive music it locks onto a neighbouring period.
    # So one continuous delay curve with the largest total correlation is sought (Viterbi).
    # Starting point: slow drift + a pattern repeating every turn.
    m = f(t)
    TURN, B = 60 / rpm * FS, 24  # a turn in recording samples
    c = np.arange(0, len(t), 160)
    dev = m[c] - np.polyval(line_ := np.polyfit(c, m[c], 1), c)
    slow = ndi.uniform_filter1d(ndi.median_filter(dev, 361, mode="nearest"), 361, mode="nearest")
    b_ = ((m[c] / TURN) % 1 * B).astype(int)
    fold = np.array([np.median((dev - slow)[b_ == j]) for j in range(B)])
    m = np.polyval(line_, np.arange(len(t))) + np.interp(np.arange(len(t)), c, slow) + np.interp((m / TURN) % 1 * B, np.arange(B) + .5, fold, period=B)
    # polarity is unknown: bass phases may be shifted, so both are tried and the better one kept
    tries = []
    m0 = m
    for sg in (1, -1):
        m = m0
        for win, srch, band, stiff in ((.4, 80, (100, 900), .02), (.3, 40, (150, 1500), .02), (.2, 16, (200, 3000), .03)):
            a, b = bp(ref, *band)[t[0]:t[0] + len(t)], ndi.map_coordinates(bp(x, *band), [m], order=1)
            w, hop = int(win * FS), int(.05 * FS)
            han = np.hanning(w)
            i = np.arange(srch, len(t) - w - srch, hop)
            r = np.array([signal.correlate(a[k - srch:k + w + srch], b[k:k + w] * han, "valid", method="fft")
                          / np.sqrt((b[k:k + w] ** 2 * han).sum() * (a[k:k + w] ** 2 * han).sum() + 1e-9) for k in i]) * sg
            j = viterbi(r, stiff)
            n, jj = np.arange(len(j)), np.clip(j, 1, 2 * srch - 1)
            dd = r[n, jj - 1] - 2 * r[n, jj] + r[n, jj + 1]
            d = j - srch + np.where(dd < 0, np.clip(.5 * (r[n, jj - 1] - r[n, jj + 1]) / np.where(dd < 0, dd, -1), -.5, .5), 0)
            d = ndi.gaussian_filter1d(d, 1.0)
            m = np.interp(t - np.interp(t - t[0], i + w / 2, d), t, m)
            score = float(r[n, j].mean())
        tries.append((score, sg, m))
    print('  match by polarity:', [(g, round(v, 3)) for v, g, _ in tries])
    _, sgn, m = max(tries, key=lambda v: v[0])
    y = ndi.map_coordinates(x, [m], order=3)
    drift = (np.gradient(kx) / np.gradient(kr) - 1) * 100
    print(f"  speed {sp:.3f}, drift ±{np.std(drift):.2f}%, polarity {int(sgn):+d}, mean correlation {np.mean(abs(q)):.2f}")
    return t[0], y * sgn, m, sgn


BANDS = [(60, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5500), (5500, 7500)]


def metrics(ref, x):
    """All measures against the reference."""
    f, c = signal.coherence(ref, x, FS, nperseg=1024, noverlap=768)
    kw = dict(fs=FS, nperseg=512, noverlap=384)
    A, B = abs(signal.stft(ref, **kw)[2]), abs(signal.stft(x, **kw)[2])
    ff = np.fft.rfftfreq(512, 1 / FS)
    rows = []
    for lo, hi in BANDS:
        s = (f >= lo) & (f < hi)
        g = (ff >= lo) & (ff < hi)
        c2 = c[s].mean()
        ea, eb = np.log10((A[g] ** 2).mean(0) + 1e-9), np.log10((B[g] ** 2).mean(0) + 1e-9)
        loud = ea > np.percentile(ea, 5)
        rows.append(dict(lo=lo, hi=hi, coh=float(np.sqrt(c2)), snr=float(10 * np.log10(c2 / (1 - c2 + 1e-9))),
                         env=float(np.corrcoef(ea[loud], eb[loud])[0, 1]),
                         lev=float(10 * np.log10((B[g] ** 2).mean() / (A[g] ** 2).mean()))))
    # spectrum match: mean level-shape difference, dB (60-5500 Hz), without overall loudness
    lev = np.array([r["lev"] for r in rows if r["hi"] <= 5500])
    spec = float(np.sqrt(np.mean((lev - lev.mean()) ** 2)))
    # threshold of chance coherence
    n = 2 * len(ref) / 1024
    thr = np.sqrt(1 - .001 ** (1 / (n - 1)))
    cs = np.sqrt(ndi.uniform_filter1d(c, 9))
    top = next((f[i] for i in range(4, len(f)) if (cs[i:i + 10] < max(2 * thr, .15)).all()), f[-1])
    # broadband SNR 100-4000 Hz: optimal linear scaling
    a, b = bp(ref, 100, 4000), bp(x, 100, 4000)
    r = np.corrcoef(a, b)[0, 1]
    # SNR with an arbitrary linear filter (does not punish a different frequency response)
    Pr = signal.welch(ref, FS, nperseg=1024)[1]
    s = (f >= 100) & (f <= 4000)
    lin = float(10 * np.log10((Pr[s] * c[s]).sum() / max((Pr[s] * (1 - c[s])).sum(), 1e-12 * Pr[s].sum())))
    return dict(bands=rows, spec=spec, top=float(top), corr=float(r), snr=float(10 * np.log10(r * r / max(1 - r * r, 1e-9))), snr_lin=lin)


def picture(ref, cut, names, path, t0):
    """The reference and all recordings side by side: top without noise reduction, bottom with the same one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(names) + 1
    fig, ax = plt.subplots(2, n, figsize=(6.2 * n, 10), sharex=True, sharey=True, layout="constrained")
    for i, (k, lab) in enumerate((("raw", "raw"), ("dn", "same noise reduction"))):
        for j, (nm, x) in enumerate([("Reference", ref)] + [(q, cut[q][k]) for q in names]):
            f, t, S = signal.stft(x, FS, nperseg=1024, noverlap=512)
            f = f[1:]
            # +3 dB/octave to make the top visible; the scale is shared
            D = 20 * np.log10(abs(S[1:]) + 1e-7) + 10 * np.log10(f / 1000)[:, None]
            im = ax[i, j].pcolormesh(t[::4] + t0, f, ndi.uniform_filter1d(D, 4, axis=1)[:, ::4], vmin=-75, vmax=-20, cmap="magma", rasterized=True)
            ax[i, j].set_title(nm if j == 0 else f"{nm}, {lab}")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_ylim(60, 8000)
    ax[0, 0].set_yticks([100, 200, 500, 1000, 2000, 4000, 8000], ["100", "200", "500", "1k", "2k", "4k", "8k"])
    for a in ax[:, 0]:
        a.set_ylabel("Frequency, Hz")
    for a in ax[1]:
        a.set_xlabel("Time in the reference, s")
    fig.colorbar(im, ax=ax, label="dB (loudness matched)")
    fig.savefig(path, dpi=70)


def one(job):
    """One recording: load, identical processing, time map onto the reference."""
    nm, p, refp, rpm = job
    ref = load_audio(refp)
    z = np.load(p)
    fs = float(z["fs"])
    lp = signal.butter(6, min(7000, .47 * fs), fs=fs, output="sos")  # the same top for everyone
    hp = signal.butter(2, 50, "highpass", fs=fs, output="sos")
    y, d = (signal.sosfiltfilt(hp, signal.sosfiltfilt(lp, z[k].astype("d"))) for k in ("y", "d"))
    raw, dn, dd = resample(y, fs), resample(denoise(y, d, fs), fs), resample(d, fs)
    t0, x, m, sg = align_to(ref, raw, rpm)
    # noise reduction does not change time, so the map is the same
    g = lambda q: ndi.map_coordinates(q, [m], order=3) * sg
    return nm, t0, dict(raw=x, dn=g(dn), d=g(dd)), m


def bands_of(f, c2):
    return [float(np.sqrt(c2[(f >= a) & (f < b)].mean())) for a, b in BANDS]


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def best_part(R, y, seconds=30):
    """The part of y closest to the reference R: first sample and mean waveform match at 250-3000 Hz."""
    hop, n = FS, min(seconds * FS, len(R))
    q = [np.mean(bands_of(*signal.coherence(R[i:i + n], y[i:i + n], FS, nperseg=1024, noverlap=512))[2:6]) for i in range(0, len(R) - n + 1, hop)]
    return int(np.argmax(q)) * hop, max(q)


def compare(inputs, ref_path, out="compare", rpm=100 / 3):
    """inputs: "name=file.npz" from render(). Writes table.md, metrics.json and spectrograms.png."""
    jobs = [(*q.split("=", 1), ref_path, rpm) for q in inputs]
    names = [j[0] for j in jobs]
    with ProcessPoolExecutor(min(len(jobs), 3)) as ex:
        al = {nm: (t, a, m) for nm, t, a, m in ex.map(one, jobs)}
    ref = load_audio(ref_path)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    print("\n| Recording | Part of the reference, s | Speed ratio | Wow, % | Largest time deviation, ms |\n|---|---|---|---|---|")
    speed = []
    for nm, (t, a, m) in al.items():
        k = np.arange(len(m)); p = np.polyfit(k, m, 1); dev = (m - np.polyval(p, k)) / FS * 1000
        # slow drift (> 1 s): shorter movements of the map are measurement error
        sl = np.gradient(ndi.gaussian_filter1d(m[::160], 50)[::10]) / 1600 / p[0] - 1
        speed.append(f"| {nm} | {t / FS:.1f}-{(t + len(m)) / FS:.1f} | {1 / p[0]:.4f} | {100 * sl[10:-10].std():.3f} | {abs(dev).max():.0f} |")
    print("\n".join(speed))
    lo = max(t for t, _, _ in al.values())
    hi = min(t + len(m) for t, _, m in al.values())
    print(f"common part {lo / FS:.1f}..{hi / FS:.1f} s ({(hi - lo) / FS:.1f} s)")
    R = ref[lo:hi]; R = R / R.std()
    cut = {}
    for nm, (t, a, m) in al.items():
        c = {k: v[lo - t:hi - t] for k, v in a.items()}
        s = c["raw"].std()
        cut[nm] = dict(raw=c["raw"] / s, d=c["d"] / s, dn=c["dn"] / c["dn"].std())
    res, only, prof = {}, {}, {}
    for nm in names:
        for k, lab in (("raw", "raw"), ("dn", "denoised")):
            res[f"{nm}, {lab}"] = metrics(R, cut[nm][k])
        # the limit set by noise alone: the halves are independent, and averaging halves the noise
        y, d = cut[nm]["raw"], cut[nm]["d"]
        f, h2 = signal.coherence(y + d, y - d, FS, nperseg=1024, noverlap=768)
        h = np.sqrt(h2); only[nm] = bands_of(f, 2 * h / (1 + h))
        w = 15 * FS
        prof[nm] = [bands_of(*signal.coherence(R[i:i + w], y[i:i + w], FS, nperseg=1024, noverlap=768)) for i in range(0, len(R) - w // 2, w)]
    chance = bands_of(*signal.coherence(R[FS * 3:], R[:-FS * 3], FS, nperseg=1024, noverlap=768))
    ks = list(res)
    L = ["| Measure | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
    row = lambda t, g: L.append(f"| {t} | " + " | ".join(g(res[k]) for k in ks) + " |")
    row("Waveform correlation, 100-4000 Hz", lambda r: f"{r['corr']:.3f}")
    row("Signal/noise, dB", lambda r: f"{r['snr']:.1f}")
    row("Signal/noise ignoring timbre, dB", lambda r: f"{r['snr_lin']:.1f}")
    row("Spectrum deviation, dB", lambda r: f"{r['spec']:.1f}")
    row("Match visible up to, Hz", lambda r: f"{r['top']:.0f}")
    for key, t, q in (("coh", "Waveform match", ".2f"), ("env", "Loudness-rhythm match", ".2f"), ("lev", "Level against the reference, dB", "+.1f")):
        for i, (a, b) in enumerate(BANDS):
            row(f"{t} {a}-{b} Hz", lambda r: format(r["bands"][i][key], q))
    L += ["", "Waveform match: measured / best possible with this noise", "", "| Hz | " + " | ".join(names) + " | chance level |", "|---|" + "---|" * (len(names) + 1)]
    for i, (a, b) in enumerate(BANDS):
        L.append(f"| {a}-{b} | " + " | ".join(f"{res[n + ', raw']['bands'][i]['coh']:.2f} / {only[n][i]:.2f}" for n in names) + f" | {chance[i]:.2f} |")
    L += ["", "Waveform match over time (250-500 / 500-1000 / 1000-2000 / 2000-3000 Hz)", "", "| s of the reference | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for i in range(len(prof[names[0]])):
        L.append(f"| {lo / FS + 15 * i:.0f} | " + " | ".join(" / ".join(f"{v:.2f}" for v in prof[n][i][2:6]) for n in names) + " |")
    L += ["", "Best 30 seconds", ""]
    for n in names:
        i, q = best_part(R, cut[n]["raw"])
        m = al[n][2][lo - al[n][0]:hi - al[n][0]] / FS
        L.append(f"- {n}: {clock(m[i])}-{clock(m[min(i + 30 * FS, len(m) - 1)])} in the file, {clock((lo + i) / FS)}-{clock((lo + i) / FS + 30)} in the song (match {q:.2f})")
    (out / "table.md").write_text("\n".join(speed + [""] + L), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))
    picture(R, cut, names, out / "spectrograms.png", lo / FS)
