"""Groove displacement -> sound: demodulation, stylus velocity, RIAA, even rotation, noise reduction."""
from fractions import Fraction

import numba as nb
import numpy as np
import soundfile as sf
from scipy import fft, ndimage as ndi, signal

from .common import STEP
from .native import gauss1, pmap


@nb.njit(fastmath=True, parallel=True, cache=True)
def demod(M, x, start, pitch, z):
    """Least squares: a + b*cos + c*sin with the local pitch, in a window of one period."""
    N, C = M.shape
    for n in nb.prange(len(x)):
        r = (start + n) % N
        p = pitch[n]
        hw = .55 * p
        A = np.zeros((3, 3))
        y = np.zeros(3)
        for k in range(max(int(np.ceil(x[n] - hw)), 0), min(int(np.floor(x[n] + hw)), C - 1) + 1):
            d = k - x[n]
            w = min(1.0, (hw - abs(d)) / (.1 * p) + 1e-3)
            a = 2 * np.pi * d / p
            v = (1.0, np.cos(a), np.sin(a))
            for i in range(3):
                y[i] += w * v[i] * M[r, k]
                for j in range(3):
                    A[i, j] += w * v[i] * v[j]
        e = 1e-3 * A[0, 0] + 1e-9
        a, b, c, d, f, g = A[0, 0] + e, A[0, 1], A[0, 2], A[1, 1] + e, A[1, 2], A[2, 2] + e
        # inverse of a symmetric 3x3: only the second and third roots are needed
        p1, p2, p3 = c * f - b * g, a * g - c * c, b * c - a * f
        q3, det = a * d - b * b, a * (d * g - f * f) - b * (b * g - c * f) + c * (b * f - c * d)
        z[n] = ((p1 * y[0] + p2 * y[1] + p3 * y[2]) + 1j * ((b * f - c * d) * y[0] + p3 * y[1] + q3 * y[2])) / det


def groove(M, x, start, lp, dark=True):
    z = np.zeros(len(x), "complex64")
    demod(M.astype("f"), x.astype("f"), start, lp, z)
    return -z if dark else z


def velocity(z, ref, noise, x, pitch):
    """Groove displacement -> stylus velocity, in pixels per row.

    Full displacement = reference line x + phase * pitch / 2pi, so jitter of the line itself
    does not reach the sound and loudness does not depend on the distance between turns.
    A clear groove uses the phase derivative; a weak one a linear estimate, which cannot jump by 2*pi."""
    amp = gauss1(abs(ref), 200)
    snr = amp / (noise + 1e-9)
    b = ndi.gaussian_filter1d(z, .8)
    sl = gauss1(ref, 400)
    b = b * np.exp(-1j * np.angle(sl))
    dp = np.angle(b[1:] * b[:-1].conj())
    ph = (np.r_[dp, 0] + np.r_[0, dp]) / 2
    li = np.gradient(b.imag / np.maximum(amp, 1e-3 * amp.max()))
    c = abs(b) / (amp + 1e-9)
    w = np.clip((c - .35) / .4, 0, 1) * np.clip((snr - 3) / 4, 0, 1)
    v = w * ph + (1 - w) * li
    s = np.sqrt(ndi.uniform_filter1d(np.clip(v, *np.percentile(v, [.5, 99.5])) ** 2, 20001))
    v = np.clip(v, -6 * s, 6 * s)
    # a weak groove sees only part of the motion of the line
    return v * pitch / (2 * np.pi) + np.gradient(x) * np.clip((snr - 1) / 4, 0, 1)


def riaa(v, fs):
    """Playback RIAA for stylus velocity and a rumble cut."""
    n = fft.next_fast_len(len(v) + 4096)
    f = fft.rfftfreq(n, 1 / fs)
    s = 2j * np.pi * f
    h = (1 + s * 318e-6) / (1 + s * 3180e-6) / (1 + s * 75e-6)
    h *= np.minimum(1, (f / 45) ** 3)
    return fft.irfft(fft.rfft(v, n) * h, n)[:len(v)]


def even_time(work, x, start, N, meta):
    """True recording time of every row of the spiral, in rows. From the video alone, without any reference audio.

    1. The disc is heavy and turns evenly, so the frame angle must grow evenly. A deviation that
       repeats every turn is an uneven mosaic, and it is subtracted.
    2. Grooves are not cut exactly around the spindle, so they wave on the mosaic. Where a groove is w further
       from the axis, the same disc angle passes (1 + w/R) times more recording."""
    s = np.load(work / "align.npz")
    t, g = s["t"].astype("d"), s["good"]
    j = np.arange(len(t))
    F = int(round(meta["fps"] * 60 / meta.get("rpm", 100 / 3)))  # frames per turn
    res = t - np.polyval(np.polyfit(j[g], t[g], 1), j)
    res -= ndi.uniform_filter1d(res, F, mode="nearest")
    ok = g & (j >= F // 2) & (j < len(t) - F // 2)
    basis = lambda a: np.stack([np.ones_like(a)] + [q(k * a) for k in range(1, 7) for q in (np.cos, np.sin)], 1)
    u = 2 * np.pi * t / N  # t is the mosaic row at the centre of the frame
    for _ in range(3):
        c = np.linalg.lstsq(basis(u[ok]), res[ok], rcond=None)[0]
        e = abs(res - basis(u) @ c)
        ok &= e < 4 * np.median(e[ok]) + 1e-6
    n = np.arange(len(x))
    fold = basis(2 * np.pi * np.arange(N) / N) @ (c * np.r_[0, np.ones(12)])
    disc = fold[(start + n) % N]
    R = N * STEP / (2 * np.pi)
    # radius in the frame = line on the mosaic + radial shift of the frame itself
    c0 = s["c"].astype("d")
    c0 = c0 - ndi.uniform_filter1d(c0, F, mode="nearest")
    side = (basis(2 * np.pi * np.arange(N) / N) @ (np.linalg.lstsq(basis(u[ok]), c0[ok], rcond=None)[0] * np.r_[0, np.ones(12)]))[(start + n) % N]
    # columns grow in playing direction, towards the axis: a larger column is a smaller radius
    w = -(x - ndi.uniform_filter1d(x.astype("d"), N, mode="nearest") + side) / R
    w[:N // 2] = w[N:N + N // 2] if len(x) > 2 * N else 0
    w[-(N // 2):] = w[-(N // 2) - N:-N] if len(x) > 2 * N else 0
    ecc = np.cumsum(w - w.mean())
    fs = N * meta.get("rpm", 100 / 3) / 60
    ms = lambda q: np.ptp(q) / fs * 1000
    print(f"rotation correction: disc {ms(fold):.2f} ms, eccentricity {ms(ecc[N:3 * N]):.2f} ms (peak to peak per turn)")
    return n - disc + ecc


def denoise(y, d, fs, amount=1.0, floor_db=-9):
    """Noise reduction from the difference of two independent halves of the video (y: mean, d: half-difference).

    A slow filter does most of the work: it changes over seconds, so it does not breathe.
    The fast part only slightly lowers the gaps between notes."""
    n = 1024
    h = n // 4
    kw = dict(nperseg=n, noverlap=n - h, fs=fs)
    f, t, Y = signal.stft(y, **kw)
    D = signal.stft(d, **kw)[2]
    py, pd = abs(Y) ** 2, abs(D) ** 2
    sec = fs / h
    slow = lambda q: ndi.gaussian_filter(q, (2.5, 1.5 * sec), mode="nearest")
    N_, sy, nz, py1 = pmap(lambda f: f(), (lambda: slow(pd), lambda: slow(py), lambda: ndi.gaussian_filter(pd, (3, 10)), lambda: ndi.gaussian_filter(py, (1, 1.5))))
    S_ = np.maximum(sy - amount * N_, 0)
    G = S_ / (S_ + amount * N_ + 1e-20)
    snr = np.maximum(py1 / (nz + 1e-20) - amount, 0)
    snr = ndi.gaussian_filter(snr, (1.2, 4))
    lo = 10 ** (floor_db / 20)
    g = lo + (1 - lo) * snr / (snr + amount)
    return signal.istft(Y * G * g, **kw)[1][:len(y)]


def write(y, fs, path, rate=24000):
    r = Fraction(rate / fs).limit_denominator(2000)
    x = signal.resample_poly(y.astype("d"), r.numerator, r.denominator)
    x *= .14 / np.sqrt(np.mean(x ** 2))
    x = np.where(abs(x) > .7, np.sign(x) * (.7 + .28 * np.tanh((abs(x) - .7) / .28)), x)
    sf.write(str(path), x, rate, subtype="PCM_24")
