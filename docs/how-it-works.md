# How it works

The camera and the light stand still; the record turns. Each frame shows a few centimetres of about a hundred grooves, and each spot of the record passes in front of the camera once per turn. The program rebuilds one long, clean picture of the grooves and then plays it.

| Step | Module | What happens |
|---|---|---|
| 1. Read | `ingest.py`, `prores.py` | Finds the area with sharp grooves and stores it as 8-bit grey. ProRes is decoded directly: luma only, and only the slices that cover the crop. Everything else goes through ffmpeg. |
| 2. First guess | `initial.py` | Groove slope gives the geometry. Phase correlation of neighbouring frames gives the speed, and of frames one turn apart the period. A sparse solve joins both into one path. |
| 3. Refine | `refine.py` | Twelve passes, or eighteen if the motion is slow to settle. Each averages the frames into a mosaic (angle x radius), then moves every frame (Lucas-Kanade, six parameters) and the shared geometry map to match it. Frames that slipped are searched for again. In the last four passes the two halves of the video are kept apart. |
| 4. Split | `songs.py` | Finds the wide smooth band between two songs all the way round the turn and cuts along it, so every song becomes its own file. |
| 5. Track | `tracks.py` | Follows the spiral as one continuous line, and decides whether the groove is the dark or the bright band. |
| 6. Play | `sound.py`, `render.py` | Local phase at the groove pitch gives sideways displacement, its derivative the stylus velocity. Then playback RIAA, correction of uneven rotation, and noise reduction. |

The command line is in `cli.py`; `align.py` runs steps 2-3 and describes the coordinates; `compare.py` measures the result.

## Two halves

The first and the second half of the video are turned into sound independently. What they share is the record; what differs is noise. The difference drives the noise reduction.

## Everything comes from the picture

Pitch, noise, limits and polarity of the groove are measured in each video. `compare` uses the reference only to measure; nothing flows back into the sound.

## The C kernel

`native/kernel.c` holds the heavy loops (sampling, mosaic accumulation, Lucas-Kanade, FFT) with AVX2, eight pixels at a time. Threads are handled in Python. The `ziglang` package compiles it on first use and again whenever its text changes. The result is cached in `~/.cache/groovescan` (`GROOVESCAN_CACHE` overrides the folder). The mosaic is accumulated in integers, so the result does not depend on thread order.

## Experimenting

Places to start:

- `refine.py`: number of passes, smoothing of the motion (`inertia`), rules for rejecting frames. A pass may use a subset of frames only while neighbouring frames still overlap (`spare`).
- `tracks.py`: `follow` loses the groove first in quiet or badly lit places.
- `sound.py`: `velocity` mixes a phase and a linear estimate; `denoise` is deliberately gentle.

Shortcuts:

- `groovescan render my-sound/work new` repeats only the sound: enough for changes in `songs.py`, `tracks.py` and `sound.py`.
- `groovescan run --keep-frames my.mov` keeps `work/frames.raw`, so `groovescan.align.align("my-sound/work")` can be repeated without reading the video.

Checking a change:

- `pytest` films a synthetic record with a known sound and checks that the same sound comes back. It takes about half a minute; the first run is longer.
- Real video is harder than the synthetic one. Judge changes to alignment or tracking with `compare` on several recordings: what helps one can harm another.
