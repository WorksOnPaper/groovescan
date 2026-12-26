"""Mosaic -> grooves -> sound."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi, signal

from .native import gauss1, pmap
from .songs import find_pauses, split
from .sound import denoise, even_time, groove, riaa, velocity, write
from .tracks import contrast_norm, find_tracks, groove_is_dark, local_pitch


def render(work, out, cols=None, even=True, amount=1.0, mosaics=None):
    """Mosaic -> sound. Several songs in the frame are found by the pauses between them and saved separately,
    in playing order: <out>-1, <out>-2... Returns the names written.

    cols: "A:B", only these mosaic columns, without looking for pauses; even: correct uneven rotation;
    amount: strength of noise reduction; mosaics: the result of align(), to avoid reading it from disk.
    No numbers are tuned to a particular song: pitch, noise and limits come from the data."""
    work, out = Path(work), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    M, W = mosaics if mosaics else [np.load(work / f"{k}.npy") for k in ("mosaic", "weight")]
    if cols:
        a, b = map(int, cols.split(":"))
        parts = [(a, b, None, None)]
    else:
        parts = split(*M[0].shape, find_pauses((M[0] + M[1]) / 2))
    if len(parts) > 1:
        print(f"{len(parts)} songs in the frame")
    done = []
    for k, (a, b, left, right) in enumerate(parts):
        m, w = (np.stack([q[:, a:b] for q in z]) for z in (M, W))
        col = np.arange(a, b)[None]
        for edge, beyond in ((left, np.less), (right, np.greater)):  # the pause sways with the record
            if edge is not None:
                w *= ~beyond(col, edge[:, None])
        name = out if len(parts) == 1 else out.with_name(f"{out.name}-part{k}")
        if len(parts) > 1:
            print(f"\npiece {k + 1} of {len(parts)}, columns {a}..{b}")
        try:
            way, seconds, best = _render(work, name, m, w, even, amount, M[0].shape[1] / 2 - a)
            done.append((way * a, seconds, name, best))
        except Exception as e:  # a dim piece must not take the good one with it
            if len(parts) == 1:
                raise
            print(f"no sound from this piece: {e}")
    if len(parts) == 1:
        print(f"sounds best at {clock(done[0][3][0])}-{clock(done[0][3][1])}")
        return [out]
    if not done:
        raise SystemExit("no piece could be played")
    done.sort(key=lambda q: q[0])  # playing order
    names = []
    for k, (_, seconds, name, best) in enumerate(done, 1):
        new = out.with_name(f"{out.name}-{k}")
        for end in (".wav", "_raw.wav", ".npz"):
            (name.parent / (name.name + end)).replace(new.parent / (new.name + end))
        names.append(new)
        print(f"song {k}: {clock(seconds)} -> {new}.wav, sounds best at {clock(best[0])}-{clock(best[1])}")
    return names


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def best_part(x, middle, fs, seconds=30):
    """Where to listen first: the part played by the middle of the picture, where the lens is sharpest. Agreement of the
    two halves would mislead here: at the edges both halves can repeat the same mistake."""
    n = min(int(seconds * fs), len(x))
    far = np.cumsum(np.r_[0, abs(x - middle)])
    i = int((far[n:] - far[:-n]).argmin())
    return i / fs, (i + n) / fs


def _render(work, out, M, W, even, amount, middle):
    """One piece of the mosaic -> <out>.wav (with noise reduction), <out>_raw.wav (RIAA only), <out>.npz (for compare).
    Returns the playing direction (+1: towards larger columns), the length in seconds and the best part to listen to.
    middle: the column of the middle of the picture."""
    meta = json.loads((work / "meta.json").read_text())
    N = M.shape[1]
    fs = N * meta.get("rpm", 100 / 3) / 60
    lo = [contrast_norm(m, w) for m, w in zip(M, W)]
    Ws = W[0] + W[1]
    full = contrast_norm((M[0] * W[0] + M[1] * W[1]) / (Ws + np.float32(1e-9)), Ws)
    bg = ThreadPoolExecutor(3)  # separate from native.POOL: these jobs feed it themselves
    light = bg.submit(find_tracks, full, Ws, dark=False)  # in case the grooves are bright, so that nobody waits later
    x, start, pitch = find_tracks(full, Ws)
    dark = groove_is_dark((lo[0] + lo[1]) / 2, x, start, pitch, fs)
    if not dark:
        x, start, pitch = light.result()
    lp = local_pitch(x, N, pitch)
    zs = [groove(m, x, start, lp, dark) for m in lo]
    ref = (zs[0] + zs[1]) / 2
    noise = np.sqrt(gauss1(abs(zs[0] - zs[1]) ** 2, 400)) / 2
    v = pmap(lambda z: velocity(z, ref, noise, x, lp), zs)
    coh = bg.submit(lambda: signal.coherence(riaa(v[0], fs), riaa(v[1], fs), fs, nperseg=2048))
    y, d = riaa((v[0] + v[1]) / 2, fs), riaa((v[0] - v[1]) / 2, fs)
    if even:
        tm = even_time(work, x, start, N, meta)
        pos = np.interp(np.arange(len(y)), tm, np.arange(len(y)))
        y, d = (ndi.map_coordinates(q, [pos], order=3, mode="nearest") for q in (y, d))
    keep = bg.submit(np.savez, out.with_suffix(".npz"), y=y.astype("f"), d=d.astype("f"), fs=fs, x=x.astype("f"), start=start)
    pmap(lambda q: write(*q), ((y, fs, out.parent / (out.name + "_raw.wav")), (denoise(y, d, fs, amount), fs, out.parent / (out.name + ".wav"))))
    f, c = coh.result()
    keep.result()
    print("agreement of the two video halves by frequency:")
    for a, b in ((60, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4500), (4500, 7000)):
        print(f"  {a:5d}-{b:<5d} Hz  {np.sqrt(c[(f >= a) & (f < b)].mean()):.2f}")
    print(f"{len(y) / fs:.1f} s of sound, {fs:.0f} Hz" + ("" if "-part" in out.name else f" -> {out}.wav"))
    return np.sign(x[-1] - x[0]), len(y) / fs, best_part(x, middle, fs)
