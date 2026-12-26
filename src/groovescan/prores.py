"""Fast ProRes reading from .mov: where each frame lives and the luma of the requested area (native/prores.c)."""
import ctypes as ct
import struct
import threading

import numpy as np

from . import native

# 10 bits (64..940) -> 8 bits, like ffmpeg format=gray
LUT = np.clip(np.floor((np.arange(1024) - 64) * 255 / 876 + .5), 0, 255).astype(np.uint8)


def atoms(f, a, b):
    while a + 8 <= b:
        f.seek(a)
        n, k = struct.unpack(">I4s", f.read(8))
        h = 8
        if n == 1:
            n, h = struct.unpack(">Q", f.read(8))[0], 16
        n = n or b - a
        if n < h:
            return
        yield k, a + h, a + n
        a += n


def index(path):
    """Offset, size and time (s) of every video frame; None if this is not ordinary ProRes 422."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        for k, a, b in atoms(f, 0, size):
            if k != b"moov":
                continue
            for k, a, b in atoms(f, a, b):
                if k != b"trak":
                    continue
                m = {k: (a, b) for k, a, b in atoms(f, *dict((k, (a, b)) for k, a, b in atoms(f, a, b))[b"mdia"])}
                f.seek(m[b"hdlr"][0] + 8)
                if f.read(4) != b"vide":
                    continue
                f.seek(m[b"mdhd"][0])
                v = f.read(24)
                scale = struct.unpack(">I", v[20:24] if v[0] else v[12:16])[0]
                st = dict((k, (a, b)) for k, a, b in atoms(f, *m[b"minf"]))[b"stbl"]

                def box(q):
                    f.seek(q[0])
                    return f.read(q[1] - q[0])
                st = {k: box((a, b)) for k, a, b in atoms(f, *st)}
                if st[b"stsd"][12:16] not in (b"apch", b"apcn", b"apcs", b"apco"):
                    return None
                u4 = lambda q, o=0, c=-1: np.frombuffer(q, ">u4", c, o).astype(np.int64)
                one, n = u4(st[b"stsz"], 4, 2)
                sz = np.full(n, one) if one else u4(st[b"stsz"], 12, n)
                co = u4(st[b"stco"], 8) if b"stco" in st else np.frombuffer(st[b"co64"], ">u8", -1, 8).astype(np.int64)
                sc = u4(st[b"stsc"], 8).reshape(-1, 3)
                per = np.repeat(sc[:, 1], np.diff(np.r_[sc[:, 0], len(co) + 1]))  # frames in each chunk
                first = np.repeat(np.cumsum(per) - per, per)
                before = np.cumsum(sz) - sz
                off = np.repeat(co, per)[:n] + before - before[first[:n]]
                tt = u4(st[b"stts"], 8).reshape(-1, 2)
                d = np.repeat(tt[:, 1], tt[:, 0])
                return off, sz, (np.cumsum(d) - d)[:n] / scale
    return None


class Reader:
    def __init__(self, path, w, h, rot=0):
        """w, h: frame size after the rotation rot (degrees, as in ffprobe: -90, 90, 180)."""
        self.path, self.ix, self.w, self.h, self.rot = path, index(path), w, h, int(rot) % 360
        self.tls = threading.local()

    def frame(self, k, crop, transpose, out):
        """Luma of the area crop = (w, h, x, y) of frame k into the buffer out."""
        if not hasattr(self.tls, "f"):
            self.tls.f, self.tls.b = open(self.path, "rb", buffering=0), bytearray()
        off, n = int(self.ix[0][k]), int(self.ix[1][k])
        if len(self.tls.b) < n:
            self.tls.b = bytearray(n * 5 // 4)
        self.tls.f.seek(off)
        got, mv = 0, memoryview(self.tls.b)
        while got < n:
            r = self.tls.f.readinto(mv[got:n])
            if not r:
                raise OSError(f"frame {k}: truncated file")
            got += r
        w, h, x, y = crop
        # memory steps along the axes of the rotated frame; transpose is a clockwise turn, like transpose=1 in ffmpeg
        sx, sy, base = (h, -1, h - 1) if transpose else (1, w, 0)
        x1, y1 = self.w - x - w, self.h - y - h
        # the area in the stored frame and the steps along its axes
        if self.rot == 0:
            z, a, b, o = (x, y, w, h), sx, sy, 0
        elif self.rot == 180:
            z, a, b, o = (x1, y1, w, h), -sx, -sy, (w - 1) * sx + (h - 1) * sy
        elif self.rot == 270:  # -90: displayed turned clockwise
            z, a, b, o = (y, x1, h, w), sy, -sx, (w - 1) * sx
        else:
            z, a, b, o = (y1, x, h, w), -sy, sx, (h - 1) * sy
        e = native.lib.prores_luma((ct.c_char * n).from_buffer(self.tls.b), ct.c_int64(n), *z, ct.c_int64(a), ct.c_int64(b), native.ptr(LUT), ct.c_void_p(out + base + o))
        if e:
            raise ValueError(f"frame {k}: ProRes, code {e}")
