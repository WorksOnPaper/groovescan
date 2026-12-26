# groovescan

Turns close-up video of a spinning record into sound. People come here to hear their own video or to experiment with the method. Many are not programmers: do the steps for them and explain results in plain words.

Installation is in `README.md`. If the processor is not x86-64 with AVX2 (for example Apple Silicon), say that it is not supported instead of working around it.

## From video to sound

1. `groovescan check my.mov` takes seconds. Look at the `check.png` it names: the box should cover the grooves, and the enlarged centre should show crisp stripes. Read the printed groove distance (7 px or more; 10-14 is good) and the brightness warning.
2. If the picture is blurred or dark, say what to change using `docs/filming.md`. A long run will not rescue a bad video.
3. Check free disk space (up to 9 GB per minute of video). Never delete the user's files to make room.
4. `groovescan run my.mov` takes 1-3 minutes. Run it in the background if your shell has a time limit.
5. Tell the user which files to play and from where: the program prints the names and the best place of every song.
6. If the user has a digital copy of the song, offer `groovescan compare`.

Do not ask the user for groove counts, columns or crops. `--crop` and `--cols` are for repairing a wrong automatic choice; work the numbers out yourself from `check.png` or the mosaic.

`docs/results.md` explains the numbers, the limits and the messages.

## Rules

- `compare` only measures. Never feed the reference into the sound or tune constants to one song.
- Never modify the user's video or reference files.
- Do not commit or upload videos, recovered songs or originals: the music belongs to its publisher, and phone videos may contain the place of filming.

## Changing the code

Read `docs/how-it-works.md` first: it maps the method to modules and shows shortcuts for experiments. Run `pytest` after every change. Judge changes to alignment or tracking with `compare` on several real recordings. Keep the results of `native/kernel.c` independent of the number of threads.
