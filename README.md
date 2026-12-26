# groovescan

Plays a vinyl record from video of its grooves. No needle: film the spinning record up close with a phone, and the program turns the picture of the grooves into sound.

![A video frame with grooves, the same grooves unrolled with one of them traced, and the sound wave recovered from it](docs/grooves.png)

Based on Matt Beton's idea and way of filming, described in [Vinyl reconstruction](https://mattbeton.com/blog/vinyl-reconstruction.html). This is an independent implementation that works out the geometry from each video and needs no calibration.

**Status: experimental.** The song is recognisable and the best passages are clear, but it is not hi-fi. See [what to expect](docs/results.md).

## Install

You need Python 3.11+, [ffmpeg](https://ffmpeg.org) (with `ffprobe`) on the PATH, and an x86-64 processor with AVX2 (most PCs since 2013). ARM, including Apple Silicon, is not supported.

```
git clone https://github.com/WorksOnPaper/groovescan.git
cd groovescan
python -m venv .venv
.venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -e ".[compare,dev]"
```

Tested on Windows 11 with Python 3.12. Linux should work but has not been tested. The first run is slower because it compiles the C kernel; no compiler has to be installed.

## Use

```
groovescan check my.mov         # a few seconds: is the video good enough?
groovescan run my.mov           # video -> my-sound/sound.wav
```

A video of up to a minute takes about 1-3 minutes. Processing needs up to 9 GB of free disk space per minute of video; the temporary file is removed at the end.

Several songs in the frame are separated automatically and numbered in playing order. The program also prints where each one is likely to sound best:

```
song 1: 2:44 -> my-sound/sound-1.wav, sounds best at 2:14-2:44
song 2: 3:27 -> my-sound/sound-2.wav, sounds best at 0:04-0:34
```

To measure the result against a digital copy of the song:

```
groovescan compare mine=my-sound/sound.npz --ref song.flac
```

`groovescan <command> --help` lists the options.

## Documentation

- [Filming a record](docs/filming.md): camera settings, light, position.
- [Results](docs/results.md): output files, what to expect, limits, what to do when something goes wrong.
- [How it works](docs/how-it-works.md): the method, the modules, where to experiment.
- [CLAUDE.md](CLAUDE.md): instructions for [Claude Code](https://claude.com/claude-code). Open this folder in it and ask for what you want in your own words.

## Before you share your results

Recovered music still belongs to its publisher, and phone videos may contain the place where they were filmed.

## License

[MIT](LICENSE). Thanks to Matt Beton for the idea, the write-up and the published recording.
