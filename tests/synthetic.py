"""A synthetic record: frames a camera would see above a disc whose groove carries a known sound."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi, signal

FS = 16000


def make(work, turns=4.5, w=640, h=704, radius=5200.0, pitch=10.0, fps=60.0, rpm=100 / 3, seed=0):
    """Writes frames.raw and meta.json into work. Returns the groove displacement (pixels) sampled at FS."""
    rng = np.random.default_rng(seed)
    seconds = (w / pitch + turns + 4) * 60 / rpm
    s = signal.sosfiltfilt(signal.butter(2, (120, 1500), "bandpass", fs=FS, output="sos"), rng.standard_normal(int(seconds * FS)))
    s *= .9 / s.std()
    omega = 2 * np.pi * rpm / 60 / fps  # angle per frame
    grain = ndi.gaussian_filter(rng.standard_normal((4096, 1024)).astype("f"), .8, mode="wrap") * 22  # dust and scratches turn with the disc
    y, x = np.mgrid[:h, :w].astype("d")
    dx, dy = radius - w / 2 + x, y - h / 2  # the spindle is far to the left
    r, a = np.hypot(dx, dy), np.arctan2(dy, dx)
    outer = radius + w / 2 + 2 * pitch
    n = int(turns * 60 / rpm * fps)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    im = np.memmap(work / "frames.raw", np.uint8, "w+", shape=(n, h, w))

    def frame(j):
        th = omega * j - a + 1  # clockwise disc: playing time grows with j
        k = np.round((outer - r) / pitch - th / (2 * np.pi))
        full = th + 2 * np.pi * k  # total angle since the start of the groove
        t = full / (2 * np.pi) * 60 / rpm
        i = np.clip(t * FS, 0, len(s) - 2)
        i0 = i.astype(int)
        shift = s[i0] * (1 - i + i0) + s[i0 + 1] * (i - i0)
        d = r - (outer - pitch * full / (2 * np.pi) + shift)
        g = grain[((th % (2 * np.pi)) * radius / 2).astype(int) % 4096, r.astype(int) % 1024]
        noise = np.random.default_rng(j).standard_normal((h, w)) * 4
        im[j] = np.clip(120 - 70 * np.exp(-(d / (.22 * pitch)) ** 2) + g + noise, 0, 255)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(frame, range(n)))
    im.flush()
    (work / "meta.json").write_text(json.dumps(dict(n=n, h=h, w=w, fps=fps, rpm=rpm)))
    return s


def match(y, fs, s, lo=200, hi=1400, piece=4):
    """Median coherence between the recovered sound and the true groove velocity over pieces of a few seconds.

    Every piece finds its own delay: a constant speed error of a few ppm must not hide a correct waveform."""
    q = np.interp(np.arange(int(len(y) / fs * FS)) * fs / FS, np.arange(len(y)), y)
    v, n, out = np.gradient(s), piece * FS, []
    m = 1 << (len(v) + n).bit_length()
    V = np.fft.rfft(v, m)
    for a in range(n, len(q) - 2 * n, n):
        p = q[a:a + n]
        c = np.fft.irfft(V * np.fft.rfft(p, m).conj(), m)[:len(v) - n]
        k = int(abs(c).argmax())
        f, co = signal.coherence(v[k:k + n], p, FS, nperseg=512)
        out.append(np.sqrt(co[(f >= lo) & (f < hi)].mean()))
    return float(np.median(out)), len(q) / FS
