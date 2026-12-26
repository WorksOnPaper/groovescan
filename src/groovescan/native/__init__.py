"""Wrapper around the C kernel: builds it once with the compiler from the ziglang package and splits work between cores."""
import ctypes as ct
import hashlib
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NT = os.cpu_count() or 8
POOL = ThreadPoolExecutor(NT)
FLAGS = ["-O3", "-mavx2", "-mfma", "-ffast-math", "-fno-sanitize=all", "-shared"]


def build(out, extra=()):
    """Compiles the kernel into the shared library out."""
    subprocess.run([sys.executable, "-m", "ziglang", "cc", *FLAGS, *extra, "-o", str(out),
                    str(HERE / "kernel.c"), str(HERE / "prores.c"), *([] if os.name == "nt" else ["-lm"])], check=True)


def _load():
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("groovescan needs an x86-64 processor with AVX2; ARM (Apple Silicon) is not supported yet.")
    cache = Path(os.environ.get("GROOVESCAN_CACHE") or Path.home() / ".cache" / "groovescan")
    key = b"".join((HERE / f).read_bytes() for f in ("kernel.c", "prores.c")) + " ".join(FLAGS).encode()
    ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = cache / f"kernel_{hashlib.sha1(key).hexdigest()[:10]}{ext}"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print("building the native kernel (once)...", flush=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}{ext}")
        build(tmp)
        os.replace(tmp, path)
    lib = ct.CDLL(str(path))
    lib.init()
    lib.prores_init()
    return lib


lib = _load()


class Geo(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("FY", "FX", "B", "G", "V")] + [(k, ct.c_int) for k in "LCHW"]


def ptr(a):
    return ct.c_void_p(a.ctypes.data)


def f4(a):
    return np.ascontiguousarray(a, np.float32)


def geo(R, FY, FX, B=None, G=None):
    """Static maps of the frame; the arrays are kept alive in the field keep."""
    z = np.zeros_like(FY, np.float32)
    keep = [f4(q) for q in (FY, FX, z if B is None else B, z if G is None else G[..., 0], z if G is None else G[..., 1])]
    g = Geo(*[q.ctypes.data for q in keep], *FY.shape, R.h, R.w)
    g.keep = keep
    return g


def pmap(f, *a):
    return list(POOL.map(f, *a))


def kernel(sigma, truncate=4.0):
    r = int(truncate * sigma + .5)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return f4((k / k.sum())[r:]), r


def chunks(n, k):
    return [(a, min(a + k, n)) for a in range(0, n, k)]


def strip_sum(R, idx, FY, FX, B=None):
    """Mean of rectified strips (and mean squared deviation from B if B is given)."""
    idx, g = np.asarray(idx, np.int64), geo(R, FY, FX, B)

    def one(j):
        o = np.zeros(FY.shape, "f")
        q = np.zeros(FY.shape, "f") if B is not None else None
        lib.strip_sum(ptr(R.im), ptr(j), len(j), ct.byref(g), ptr(o), ptr(q) if q is not None else None)
        return o, q
    r = pmap(one, [j for j in np.array_split(idx, NT) if len(j)])
    m = sum(o for o, _ in r) / len(idx)
    return m if B is None else (m, sum(q for _, q in r) / len(idx))


_KQ, _KR = kernel(1.5, 3), kernel(.7, 3)
_KQ4, _KR4 = kernel(1.5), kernel(.7)


def strip_hp(R, idx, FY, FX, B, wt, mode=0, c0=0, c1=None, out=None):
    c1 = c1 or FY.shape[1]
    L = FY.shape[0]
    g, wt = geo(R, FY, FX, B), f4(wt)
    if out is None:
        out = np.empty((len(idx), L, c1 - c0), "f")
    (kq, rq), (kr, rr) = (_KQ4, _KR4) if mode == 1 else (_KQ, _KR)

    def one(k):
        lib.strip_hp(ct.c_void_p(R.im.ctypes.data + int(idx[k]) * R.h * R.w), ct.byref(g), ptr(wt), ptr(kq), rq, ptr(kr), rr,
                     mode, int(c0), int(c1), ct.c_void_p(out.ctypes.data + k * out.strides[0]))
    pmap(one, range(len(idx)))
    return out


def deposit(R, idx, t, P6, g, N):
    """Mosaic of frames idx: weighted sum and weight, both float32 (N, C)."""
    N, C = int(N), g.C
    t, P6, idx = np.ascontiguousarray(t, float), np.ascontiguousarray(P6, float), np.asarray(idx, np.int64)
    acc = np.zeros((N, 2, C), np.int32)
    locks = np.zeros((N // 32 + 1) * 16, np.int32)
    most = np.bincount(np.floor(t[idx] % N / 64).astype(int)).max() * (g.L / 64 + 2)  # most frames at a single point
    G, V_ = g.keep[3], g.keep[4]
    sn, sd = 2 ** 30 / (most * 256 * float(abs(G * V_).max()) + 1e-9), 2 ** 30 / (most * float((G * G * V_).max()) + 1e-9)
    pmap(lambda ab: lib.deposit(ptr(R.im), ct.c_void_p(idx.ctypes.data + 8 * ab[0]), ab[1] - ab[0], ptr(t), ptr(P6), ct.byref(g), N,
                                ptr(acc), ptr(locks), ct.c_float(sn), ct.c_float(sd)), chunks(len(idx), 8))
    num, den = np.empty((N, C), "f"), np.empty((N, C), "f")

    def one(ab):
        q = slice(*ab)
        np.multiply(acc[q, 0], np.float32(1 / sn), out=num[q], casting="unsafe")
        np.multiply(acc[q, 1], np.float32(1 / sd), out=den[q], casting="unsafe")
    pmap(one, chunks(N, 256))
    return num, den


def lk(R, idx, t, P6, g, M, good, odd=-1, mask=1):
    """M is the smoothed, padded mosaic. Returns A (6x6), y, correlations and the cell sums over good frames."""
    t, P6 = np.ascontiguousarray(t, float), np.ascontiguousarray(P6, float)
    n, nq, nr = len(idx), g.L // 16 + 1, g.C // 24 + 1
    idx = np.asarray(idx, np.int64)
    O = np.zeros((n, 27))
    N = M.shape[0]

    def one(ab):
        a, b = ab
        S = np.zeros((b - a, nq, nr, 9))
        lib.lk(ptr(R.im), ct.c_void_p(idx.ctypes.data + 8 * a), b - a, ptr(t), ptr(P6), ct.byref(g), N, ptr(M), ct.c_void_p(O.ctypes.data + a * 27 * 8), ptr(S), int(odd), int(mask))
        return S[good[idx[a:b]]].sum(0)
    S = sum(pmap(one, chunks(n, 8)))
    A = np.zeros((n, 6, 6))
    mom = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    for (p, q), j in {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}.items():
        A[:, 3 * p:3 * p + 3, 3 * q:3 * q + 3] = O[:, 6 * j:6 * j + 6][:, mom]
    return A, O[:, 18:24], O[:, 24:], S


def smooth(M, sq, sr):
    N, C = M.shape
    out = np.empty((N, C + 16), "f")
    (kq, rq), (kr, rr) = kernel(sq), kernel(sr)
    pmap(lambda ab: lib.smooth(ptr(M), N, C, ptr(kq), rq, ptr(kr), rr, ptr(out), *ab), chunks(N, 256))
    return out


def pow2(n):
    return 1 << (int(n) - 1).bit_length()


def paircorr(a, b, wq, wr=None, h2=24, sr=10, out=None, band=.3):
    """Phase correlation of a and b (same size): window of shifts (2*h2, 2*sr), zero at [h2, sr]."""
    n0, w = a.shape
    n, m = max(pow2(n0), 2 * h2), pow2(w)
    out = np.zeros((2 * h2, 2 * sr), "f") if out is None else out
    by = a.dtype == np.int8
    lib.paircorr(int(by), ptr(a), ptr(b), a.strides[0] // a.itemsize, n0, w, n, m, int(band * m), ptr(wq), ptr(wr if wr is not None else wq), h2, sr, ptr(out))
    return out


def gauss2(M, sq, sr, wrap=True):
    """ndi.gaussian_filter(M, (sq, sr), mode=(wrap or nearest, nearest)) on all cores."""
    M = f4(M)
    out = np.empty_like(M)
    (kq, rq), (kr, rr) = kernel(sq), kernel(sr)
    pmap(lambda ab: lib.gauss2(ptr(M), *M.shape, ptr(kq), rq, ptr(kr), rr, int(wrap), ptr(out), *ab), chunks(len(M), max(len(M) // 64, 64)))
    return out


def gauss1(x, sigma):
    """ndi.gaussian_filter1d for long series: the same thing through Fourier."""
    from scipy import signal
    r = int(4 * sigma + .5)
    if sigma < 20 or len(x) <= 2 * r:
        from scipy import ndimage as ndi
        return ndi.gaussian_filter1d(x, sigma)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    d = np.complex128 if np.iscomplexobj(x) else float
    return signal.oaconvolve(np.pad(x.astype(d), r, mode="symmetric"), k / k.sum(), "valid").astype(x.dtype)
