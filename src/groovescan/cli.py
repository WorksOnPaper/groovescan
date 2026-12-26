"""Command line: groovescan run | check | render | compare."""
import argparse
import sys
import threading
import time
from pathlib import Path


def run(o):
    """The whole way: video -> sound."""
    if sys.version_info >= (3, 14):
        print("note: tested on Python 3.12")
    t = [time.time()]
    threading.Thread(target=lambda: __import__("groovescan.render")).start()  # loads while the video is being read
    from .ingest import ingest
    out = o.out or Path(f"{o.video.stem}-sound")
    work = out / "work"
    print("== reading the video", flush=True)
    ingest(o.video, work, o.rpm, o.start, o.duration, o.crop)
    t.append(time.time())
    from .align import align
    print("\n== aligning frames", flush=True)
    mosaics = align(work)
    t.append(time.time())
    from .render import render
    print("\n== sound", flush=True)
    render(work, out / "sound", mosaics=mosaics)
    t.append(time.time())
    if not o.keep_frames:
        (work / "frames.raw").unlink()  # several GB; everything needed later is in the mosaic
    a, b, c = (y - x for x, y in zip(t, t[1:]))
    print(f"\nTime: reading {a:.0f} s, aligning {b:.0f} s, sound {c:.0f} s, total {t[-1] - t[0]:.0f} s")


def check(o):
    from .ingest import ingest
    ingest(o.video, o.out or Path(f"{o.video.stem}-check"), o.rpm, o.start, o.duration, o.crop, check=True)


def render(o):
    from .render import render
    render(o.work, o.out, o.cols, not o.uneven, o.denoise)


def compare(o):
    from .compare import compare
    compare(o.inputs, o.ref, o.out, o.rpm)


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="groovescan", description="Plays a vinyl record from video of its grooves.")
    sub = ap.add_subparsers(required=True, metavar="command")
    for f, text in ((run, "video -> sound"), (check, "is the video good enough? a few seconds, saves check.png")):
        p = sub.add_parser(f.__name__, help=text, description=text)
        p.set_defaults(f=f)
        p.add_argument("video", type=Path)
        p.add_argument("-o", "--out", type=Path, help="output folder")
        p.add_argument("--rpm", type=float, default=100 / 3)
        p.add_argument("--start", type=float, default=0, help="skip this many seconds")
        p.add_argument("--duration", type=float, help="use only this many seconds")
        p.add_argument("--crop", help="W:H:X:Y instead of the automatic area")
        if f is run:
            p.add_argument("--keep-frames", action="store_true", help="keep work/frames.raw (several GB)")
    p = sub.add_parser("render", help="mosaic -> sound again, e.g. with other noise reduction")
    p.set_defaults(f=render)
    p.add_argument("work", type=Path, help="work folder of an earlier run")
    p.add_argument("out", type=Path, help="output name without extension")
    p.add_argument("--cols", help="A:B, use only these mosaic columns instead of finding the songs automatically")
    p.add_argument("--uneven", action="store_true", help="do not correct uneven rotation")
    p.add_argument("--denoise", type=float, default=1.0, help="strength of noise reduction")
    p = sub.add_parser("compare", help="measure results against a digital copy of the song")
    p.set_defaults(f=compare)
    p.add_argument("inputs", nargs="+", metavar="name=file.npz")
    p.add_argument("--ref", required=True, help="audio file with the original")
    p.add_argument("-o", "--out", default="compare")
    p.add_argument("--rpm", type=float, default=100 / 3)
    o = ap.parse_args()
    o.f(o)
