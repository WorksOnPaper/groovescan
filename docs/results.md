# Results

## Files

`groovescan run my.mov` creates the folder `my-sound`. With several songs in the frame the names are `sound-1`, `sound-2` and so on.

| File | What it is |
|---|---|
| `sound.wav` | the sound, with gentle noise reduction |
| `sound_raw.wav` | the same without noise reduction |
| `sound.npz` | data for `groovescan compare` |
| `work/check.png` | the area used, and its centre enlarged |
| `work/` (the rest) | the mosaic and the motion of the frames, for `groovescan render` |

`groovescan compare` creates the folder `compare`: `table.md` with all measures and the best 30 seconds, `metrics.json` with the same numbers, and `spectrograms.png`.

## What to expect

Waveform match shows how closely the sound follows a digital copy of the song: 1 is identical, about 0.02 is chance. Ranges over seven songs from five videos, without noise reduction:

| Hz | 125-250 | 250-500 | 500-1000 | 1000-2000 | 2000-3000 |
|---|---|---|---|---|---|
| Waveform match | 0.5-0.9 | 0.35-0.85 | 0.3-0.8 | 0.1-0.6 | 0.05-0.35 |

Light and sharpness matter most: a dark video gives the lowest numbers. General settings were chosen on the same videos, so new ones may score lower.

- **The middle of the frame sounds best**, because the lens is sharpest there. The suggested 30 seconds are the part played by the middle of the picture.
- **The amount of music** is the number of sharp grooves in the frame times 1.8 s (at 33⅓ rpm), not the length of the video.
- **"Agreement of the two video halves"**, printed at the end, means repeatable, not correct: both halves can repeat the same error. Only `compare` shows correctness.

## Limits

- Mono: only the sideways movement of the groove is read, which is the sum of the two channels.
- Above 3-4 kHz there is mostly noise.
- In dark parts of the frame the program may slip to a neighbouring groove.
- Only 33⅓ rpm has been tested. `--rpm 45` is available but untested.

## When something goes wrong

| What happened | Likely reason and what to do |
|---|---|
| groove distance under 7 px, or no stripes in `check.png` | out of focus or filmed from too far away |
| "Neighbouring frames barely overlap" | too few frames per second, or a crop too short along the grooves |
| "The video is shorter than 1.3 turns" | film longer, best 40-70 s |
| many frames "rejected" in the last passes | the phone or the platter was disturbed, or stabilisation was on |
| "motion has not settled yet" | normal for dark or fast-moving pictures: six more passes follow |
| "no continuous groove here" | that part of the frame is too dark or has no grooves; other songs are still saved |
| a song starts well and falls apart later | the line slipped to a neighbouring groove in a dark place; try a slightly different `--crop` |
| an echo of the music 1.8 s away | the line follows the land between grooves; see `groove_is_dark` in `tracks.py` |
| pitch sways once per turn | the correction of rotation failed; see `even_time` in `sound.py` |
| "the recordings do not match" (from `compare`) | another song or version, or the recording is too weak |
