# Endless Zoom

An 11 second video that zooms forever. Something tries to pull Doom's mask off, it snaps back on, and you fall into his eye, across the desert, down the sandworm's throat, and back out at Doom. Everything is drawn with letters, in plain Python.

![Doom's mask, a dive through his eye into the desert, down the sandworm and back](docs/preview.gif)

## Run it

You need Python 3.9 or newer and [ffmpeg](https://ffmpeg.org).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python zoom.py --draft        # half size, about 15 seconds
python zoom.py                # full 1080x1920 video
python zoom.py --still 0 5    # pictures at those seconds
python sound.py zoom.mp4      # add the sound effects
```

## How it works

- Each world has a hole in it (an eye, a throat). The next world sits inside that hole, 40 times smaller.
- The camera gets closer by the same percentage every moment, so the zoom never runs out. After two worlds it is back where it started, and the video loops.
- Every surface is covered in letters at several sizes. As big ones fly past, smaller ones fade in.
- The sound effects are made in `sound.py` from math alone, no recordings, and take their timing from the animation.

Change the words, speed and colors at the top of `zoom.py`. To add a world, write a class like `Doom` or `Dune` with a surface, its colors and a hole.

Fan art, not affiliated with Marvel or the Dune films. The look comes from [Paper Crane](https://github.com/EricS01/paper-crane).
