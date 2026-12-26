# Filming a record

These settings worked on an iPhone 17 Pro. Any camera that can focus this close at 4K60 with a very short exposure should do.

| Setting | Value |
|---|---|
| App | one with manual exposure (e.g. Blackmagic Camera); the stock Camera app cannot fix the shutter |
| Lens | 0.5x ultra-wide (macro), locked |
| Video | 4K, 60 fps, ProRes 422 HQ. HEVC at the highest bitrate also works, but reads more slowly and loses fine detail |
| Shutter | 1/8000 s |
| ISO | 100, or as low as possible |
| Focus, exposure, white balance | manual, locked; the picture should be grey, not blue |
| Stabilisation, HDR | off |

1. **Position.** Phone on a rigid stand, lens about 25 mm above the record and parallel to it. Stylus up, tonearm aside. The grooves should run parallel to a side of the frame, not diagonally. Put the music you want in the middle: the lens blurs the edges, and sound there is dull.
2. **Light.** A bright, flicker-free LED at an angle, so that its reflection lies along the grooves across as much of the sharp area as possible. You only hear what is lit. If it is dark, add light, not exposure time.
3. **Record.** Wipe off dust and lint; they shine brighter than the grooves. Let the platter spin for 10 seconds first.
4. **Take.** 40-70 seconds without touching anything. Every turn adds one more photograph of the same grooves, so longer means cleaner.
5. **Amount of music.** It depends on how many sharp grooves are in the frame, not on the length of the video: 100 grooves are 3 minutes at 33⅓ rpm.

Film 10 seconds first and run `groovescan check my.mov`. In `check.png` the box should cover the grooves, and the enlarged centre on the right should show crisp stripes. Aim for at least 7 px between grooves; 10-14 is good.

Phone videos often store the place where they were filmed. Remove that metadata before sharing a file.
