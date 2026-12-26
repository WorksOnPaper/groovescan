"""Phone video -> frames.raw (8-bit grey, grooves vertical) + meta.json. The crop is found automatically."""
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import native, prores


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate,nb_frames,duration,codec_name,pix_fmt:format=duration:stream_side_data=rotation",
                        "-of", "json", str(p)], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    s = j["streams"][0]
    w, h = s["width"], s["height"]
    if any(abs(int(d.get("rotation", 0))) % 180 == 90 for d in s.get("side_data_list", [])):
        w, h = h, w  # ffmpeg itself rotates the frame by its metadata
    dur = float(s.get("duration") or j["format"]["duration"])
    return w, h, float(Fraction(s["avg_frame_rate"])), dur, f'{s["codec_name"]} {s["pix_fmt"]}'


def grab(p, w, h, t):
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(p), "-frames:v", "1",
                        "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, "u1").reshape(h, w).astype("f")


def rotation(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data=rotation",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip().strip(",")
    return int(float(r)) if r else 0


def reader(p, w, h):
    """Built-in ProRes decoder; None means another format, then ffmpeg does everything."""
    try:
        r = prores.Reader(p, w, h, rotation(p))
        if r.ix is None:
            return None
        o = np.empty((h, w), np.uint8)
        r.frame(0, (w, h, 0, 0), False, o.ctypes.data)
        return r
    except (ValueError, KeyError, OSError, IndexError) as e:
        print("fast reading unavailable, using ffmpeg:", e)
        return None


def analyse(fr):
    """Energy, direction and coherence of the groove pattern on a 32 px grid."""
    mu = np.mean(fr, 0)
    h, w = (v // 32 for v in mu.shape)

    def cells(q):  # mean in a 64 px window every 32 px
        b = q[:h * 32, :w * 32].reshape(h, 32, w, 32).mean((1, 3))
        return ndi.uniform_filter(b, 3, mode="nearest")

    def one(im):
        gy = ndi.gaussian_filter(im - mu, 1.5, order=(1, 0))
        gx = ndi.gaussian_filter(im - mu, 1.5, order=(0, 1))
        return np.stack([cells(q) for q in (gx * gx, gx * gy, gy * gy)])
    J = sum(native.pmap(one, fr))
    coh = np.sqrt((J[0] - J[2]) ** 2 + 4 * J[1] ** 2) / (J[0] + J[2] + 1e-9)
    ang = np.degrees(.5 * np.arctan2(2 * J[1], J[0] - J[2]))  # 0 = vertical grooves
    e = np.sqrt(np.maximum(J[0] + J[2], 0))
    return mu, e, coh, ang


def picture(f, crop, path):
    """The frame with the chosen area outlined, and its centre at full size."""
    from PIL import Image, ImageDraw
    cw, ch, cx, cy = crop
    a = Image.fromarray(f.astype(np.uint8)).convert("RGB")
    c = a.crop((cx + cw // 2 - 150, cy + ch // 2 - 100, cx + cw // 2 + 150, cy + ch // 2 + 100)).resize((900, 600), Image.NEAREST)
    ImageDraw.Draw(a).rectangle((cx, cy, cx + cw, cy + ch), outline="#e8590c", width=6)
    a.thumbnail((1100, 600))
    b = Image.new("RGB", (a.width + 920, 600), "white")
    b.paste(a, (0, 0))
    b.paste(c, (a.width + 20, 0))
    b.save(path)


def ingest(video, work, rpm=100 / 3, start=0.0, duration=None, crop=None, check=False):
    """Finds the area with sharp grooves and writes work/frames.raw (8-bit grey) and work/meta.json.

    crop: "W:H:X:Y" overrides the automatic area; check: only analyse and save check.png."""
    video, work = Path(video), Path(work)
    w, h, fps, dur, codec = probe(video)
    T = min(duration or dur, dur - start)
    print(f"{video.name}: {w}x{h}, {fps:.3f} fps, {dur:.1f} s, {codec}")
    turns = T * rpm / 60
    print(f"{turns:.1f} turns of the record, {60 / rpm * fps:.1f} frames per turn")
    if turns < 2.6:
        sys.exit("Too short: at least 3 turns are needed, 30 or more is better.")
    rd = reader(video, w, h)
    ts = [start + T * (i + .5) / 14 for i in range(14)]
    if rd:
        def take(t):
            a = np.empty((h, w), np.uint8)
            rd.frame(min(np.searchsorted(rd.ix[2], t), len(rd.ix[2]) - 1), (w, h, 0, 0), False, a.ctypes.data)
            return a.astype("f")
        fr = native.pmap(take, ts)
    else:
        fr = native.pmap(lambda t: grab(video, w, h, t), ts)
    mu, e, coh, ang = analyse(fr)
    good = (coh > .7) & (e > .06 * np.percentile(e[coh > .7], 98) if (coh > .7).any() else False)
    lab, n = ndi.label(ndi.binary_closing(good, iterations=2))
    if n == 0:
        sys.exit("No grooves visible: check focus, macro mode and light.")
    lab = lab == 1 + np.argmax(ndi.sum(good, lab, range(1, n + 1)))
    a = np.median(ang[lab & good])
    horiz = abs(a) > 45
    tilt = a - 90 * np.sign(a) if horiz else a
    print(f"grooves {'horizontal' if horiz else 'vertical'}, tilt {tilt:+.0f}°")
    if abs(tilt) > 25:
        sys.exit("Grooves run diagonally (over 25°): turn the phone so that they are parallel to a side of the frame.")
    ys, xs = np.where(lab)
    if crop:
        cw, ch, cx, cy = map(int, crop.split(":"))
    else:
        m = 48
        x0, x1 = max(xs.min() * 32 - m, 0), min(xs.max() * 32 + 32 + m, w)
        y0, y1 = max(ys.min() * 32 - m, 0), min(ys.max() * 32 + 32 + m, h)
        cx, cy, cw, ch = (int(v) // 2 * 2 for v in (x0, y0, x1 - x0, y1 - y0))
    n = int(T * fps)
    size = n * cw * ch
    print(f"crop {cw}:{ch}:{cx}:{cy}, {n} frames, {size / 1e9:.1f} GB")
    # groove distance across
    box = fr[0][cy:cy + ch, cx:cx + cw]
    box = (box - mu[cy:cy + ch, cx:cx + cw])
    box = box.T if horiz else box
    mid = box[box.shape[0] // 3:2 * box.shape[0] // 3]
    F = np.zeros(4096)
    for r in mid[::4]:
        F += abs(np.fft.rfft(r * np.hanning(len(r)), 8190)) ** 2
    k = np.arange(4096) / 8190
    s = (k > 1 / 40) & (k < 1 / 3)
    pitch = 1 / k[s][ndi.gaussian_filter1d(F, 10)[s].argmax()]
    along = ch if not horiz else cw
    print(f"groove distance ~{pitch:.1f} px" + ("  WARNING: under 7 px, move the phone closer" if pitch < 7 else ""))
    clip = np.mean([(f[cy:cy + ch, cx:cx + cw] > 250).mean() for f in fr])
    med = np.median([f[cy:cy + ch, cx:cx + cw] for f in fr[:3]])
    print(f"brightness: median {med:.0f}/255, clipped {clip:.1%}"
          + ("  WARNING: clipped, lower the light or ISO" if clip > .03 else "")
          + ("  WARNING: dark, add light (not exposure time)" if med < 35 else ""))
    print(f"frame length along the grooves {along} px")
    work.mkdir(parents=True, exist_ok=True)
    picture(fr[0], (cw, ch, cx, cy), work / "check.png")
    print("check by eye:", work / "check.png")
    if check:
        return
    free = shutil.disk_usage(work).free
    old = work / "frames.raw"
    free += old.stat().st_size if old.exists() else 0  # the old file will be overwritten
    if free < size * 1.1 + 2e9:
        sys.exit(f"Not enough disk space: {size * 1.1 / 1e9 + 2:.0f} GB needed, {free / 1e9:.0f} GB free. Take a shorter piece (--t).")
    vf = f"crop={cw}:{ch}:{cx}:{cy},format=gray" + (",transpose=1" if horiz else "")
    if horiz:
        cw, ch = ch, cw
    if rd:
        ks = np.flatnonzero((rd.ix[2] >= start - 1e-6) & (rd.ix[2] < start + T - 1e-6))
        raw = np.memmap(work / "frames.raw", np.uint8, "w+", shape=(len(ks), ch, cw))
        box = (ch, cw, cx, cy) if horiz else (cw, ch, cx, cy)
        native.pmap(lambda i: rd.frame(ks[i], box, horiz, raw.ctypes.data + i * cw * ch), range(len(ks)))
        del raw
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(video), "-t", str(T), "-vf", vf,
                        "-fps_mode", "passthrough", "-f", "rawvideo", str(work / "frames.raw")], check=True)
    n = (work / "frames.raw").stat().st_size // (cw * ch)
    (work / "meta.json").write_text(json.dumps(dict(n=n, h=ch, w=cw, fps=fps, rpm=rpm)))
    print(f"ready: {n} frames {cw}x{ch}")
