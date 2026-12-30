"""Sound effects for the zoom, made from scratch and timed from zoom.py.

    python sound.py zoom.mp4      adds the sound to the video (the picture is not touched)

Every sound wraps around the end of the video, so it loops as cleanly as the picture does.
"""
import os, subprocess, sys, tempfile, wave
import numpy as np
from zoom import FPS, GLITCHES, HOLD, SNAP, T, Doom, travel, when

EYE, LIP, OUT = when(.51), when(1.21), when(1.725)      # through the eye, past the worm's lip, back out at Doom
PACE = (T - HOLD) / 10                 # faster zoom, shorter swells
HIT = np.ceil(SNAP * FPS) / FPS        # the frame where the mask is back on
SR = 48000
N = round(T * SR)
t = np.arange(N) / SR
HZ = np.fft.rfftfreq(N, 1 / SR)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
since = lambda at: (t - at + T / 2) % T - T / 2                       # seconds from a moment, around the loop


# ───────────── building blocks ─────────────
def noise(lo, hi, seed):
    """Hiss between two pitches, with no start or end."""
    r = np.random.default_rng(seed)
    edge = np.exp(-np.maximum(np.log2(np.maximum(lo / np.maximum(HZ, 1), HZ / hi)), 0) ** 2 * 6)
    x = np.fft.irfft(edge * (r.normal(size=len(HZ)) + 1j * r.normal(size=len(HZ))) / np.sqrt(np.maximum(HZ, 20)), N)
    return x / x.std()


def sweep(center, seed, width=.75):
    """Hiss whose pitch follows a curve."""
    mids = 110 * 2 ** np.arange(0, 6.6, .6)
    return sum(noise(f / 1.25, f * 1.25, seed + i) * np.exp(-.5 * (np.log2(f / center) / width) ** 2) for i, f in enumerate(mids))


def echo(x, ir):
    return np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir, N), N)


def metal(modes, ring, seed):
    """What a struck plate sounds like: a few clashing pitches, the high ones dying first."""
    r, s = np.random.default_rng(seed), np.arange(int(SR * 2.5)) / SR
    return sum(np.sin(2 * np.pi * f * s + r.random() * 6) * np.exp(-s / (ring * (modes[0] / f) ** .75)) * r.uniform(.5, 1) for f in modes)


def hump(at, before, after):
    d = since(at)
    return np.exp(-(d / np.where(d < 0, before, after)) ** 2)


def between(a, b, rise, fall):
    return smooth((t - a) / rise + .5) * (1 - smooth((t - b) / fall + .5))


def curve(f):
    at = np.arange(0, T, .001)
    return np.interp(t, at, [f(x) for x in at])


# ───────────── the sounds, each one left and right ─────────────
def pull():
    """Metal creaking and an energy hum that climbs as the mask comes away."""
    off = np.maximum(curve(lambda x: Doom.struggle(x)[1] if x < SNAP else 0.), 0)
    off = np.convolve(off, np.hanning(1200) / np.hanning(1200).sum(), "same") * (t < HIT)
    r = np.random.default_rng(3)
    slip = np.diff(np.floor(np.cumsum((13 + 75 * off) * (1 + .5 * noise(1, 14, 4))) / SR), prepend=0) > 0
    grip = slip * r.uniform(.3, 1, N) * off ** .7
    creak = echo(grip * (1 - .6 * off), metal([283, 431, 688, 1040, 1530], .05, 5)) + echo(grip * off, metal([520, 790, 1270, 1980, 2890, 4100], .045, 6))
    turn = 2 * np.pi * np.cumsum(78 * 2 ** (1.25 * off)) / SR
    hum = [sum(np.sin(k * turn * (1 + d) + k) / k ** .75 for k in range(1, 15)) for d in (-.0035, .0035)]
    buzz = off ** 1.4 * (.7 + .3 * np.sin(2 * np.pi * 31 * t))
    spit = np.maximum(noise(8, 45, 7) - 1.1, 0) * off
    quiet = smooth((HIT - .030 - t) / .012)                    # everything stops for a blink before the slam
    return [quiet * (.17 * creak + .050 * h * buzz + .035 * noise(1800, 7500, 8 + i) * spit) for i, h in enumerate(hum)]


def glitches():
    """A burst of broken digital noise on every picture glitch, changing on every frame."""
    r, out = np.random.default_rng(12), np.zeros((2, N))
    for a, d, k in GLITCHES:
        for n in range(int(np.ceil(a * FPS)), int(np.ceil((a + d) * FPS))):
            i, m = round(n / FPS * SR), int(SR / FPS * r.uniform(.45, .95))
            s = np.arange(m) / SR
            tone = np.sign(np.sin(2 * np.pi * r.choice([420, 730, 1180, 1900, 2700]) * s)) * (np.sin(2 * np.pi * r.choice([60, 90, 120]) * s) > 0)
            dirt = np.repeat(r.normal(size=m // 9 + 1), 9)[:m]
            out[:, i:i + m] += (.6 * tone + .4 * dirt) * np.minimum(1, np.minimum(s, s[::-1]) * 1200) * k * r.uniform(.5, 1, 2)[:, None]
    return .11 * out


def slam():
    """The mask landing: air sucked in, a heavy hit, ringing steel and two smaller rattles."""
    d = since(HIT)
    on, s = d >= 0, np.maximum(d, 0)
    thump = np.tanh(2.6 * np.sin(2 * np.pi * (46 * s + 165 * .04 * (1 - np.exp(-s / .04))))) * np.exp(-s / .24) * on
    knock = np.zeros(N)
    for wait, size in ((0, 1.), (.092, .22), (.185, .13)):
        knock[round((HIT + wait) * SR)] = size
    ring = echo(knock, metal([127, 211, 338, 474, 691, 918, 1290, 1760, 2380, 3290, 4700], .55, 21))
    clang = echo(knock, metal([397, 556, 823, 1171, 1618, 2210, 3105], .11, 27))         # the part a phone speaker can play
    suck = np.exp(np.minimum(d + .02, 0) / .06) * (d < -.02) * (d > -.5)
    return [.72 * thump + .15 * ring + .34 * clang + on * (.40 * noise(1000, 9000, 22 + i) * np.exp(-s / .016) + .42 * noise(260, 1800, 24 + i) * np.exp(-s / .075))
            + .06 * noise(500, 5000, 26 + i) * suck for i in range(2)]


def dives():
    """Air rushing past, loudest at the moment something goes by the camera."""
    speed = np.gradient(curve(travel), 1 / SR)
    speed = np.maximum(speed / speed.max(), 0)
    out = []
    for i in range(2):
        side = 1 + (.35 if i else -.35) * np.tanh(since(EYE) * 4 / PACE)                  # the eye goes by from left to right
        eye = sweep(260 + 2300 * hump(EYE, .42 * PACE, .26 * PACE), 40 + 20 * i) * hump(EYE, .48 * PACE, .27 * PACE) * side
        lip = sweep(170 + 900 * hump(LIP, .45 * PACE, .5 * PACE), 80 + 20 * i) * hump(LIP, .55 * PACE, .5 * PACE)
        back = sweep(300 + 1200 * hump(OUT, .4 * PACE, .35 * PACE), 120 + 20 * i) * hump(OUT, .5 * PACE, .45 * PACE)
        out.append(.115 * eye + .065 * lip + .060 * back + .022 * noise(150, 800, 160 + i) * speed ** 2)
    return out


def desert():
    """Wind in gusts, a thin whistle over the dunes, and sand."""
    gust = .62 + .38 * np.sin(2 * np.pi * 5 * t / T + 1) * np.sin(2 * np.pi * 2 * t / T)
    here = between(EYE + .1, LIP + .1, .7 * PACE, .9 * PACE)
    air = lambda seed: np.fft.irfft(np.fft.rfft(noise(.5, 9, seed)), N)
    turn = 2 * np.pi * np.cumsum(640 * 2 ** (.5 * (gust - .6))) / SR
    whistle = air(200) * np.cos(turn) + air(201) * np.sin(turn)
    return [here * (.075 * sweep(420 * 2 ** (1.3 * (gust - .6)), 210 + 20 * i) * gust + .032 * whistle * gust + .012 * noise(4500, 11000, 250 + i) * gust ** 2) for i in range(2)]


def worm():
    """A growl that swells as the mouth gets closer and fills everything inside the throat."""
    near = between(LIP - .7 * PACE, OUT - .1, 2.4 * PACE, .9 * PACE) * (.55 + .45 * hump(LIP + .35 * PACE, 1.1 * PACE, PACE))
    beat = np.cumsum(15 + 9 * hump(LIP + .3 * PACE, 1.2 * PACE, .9 * PACE)) / SR % 1
    throat = np.exp(-beat * 3.2) * np.minimum(beat * 9, 1) * 1.3 + .25
    return [near * np.tanh(1.5 * (.55 * noise(32, 80, 300) + .60 * sweep(170 + 260 * hump(LIP + .4 * PACE, PACE, .8 * PACE), 310 + 20 * i, .6) * throat)) * .29 for i in range(2)]


def lair():
    """The low hum around Doom. It carries the loop from the last frame into the first."""
    here = 1 - between(EYE, OUT, PACE, 1.2 * PACE)
    here = here * (1 - .75 * between(HIT + .15, HIT + 1.3, .3, 1.2))                # a near silence after the slam
    f = lambda hz: 2 * np.pi * round(hz * T) / T * t
    return [here * (.030 * np.sin(f(55)) + .026 * np.sin(f(110 + d)) + .016 * np.sin(f(165 - d)) + .016 * np.sin(f(262 + d)) + .012 * np.sin(f(392 - d)) + .012 * noise(250, 1100, 350 + i)) for i, d in enumerate((0, .6))]


# ───────────── the mix ─────────────
def hall(x, seed):
    s = np.arange(int(SR * 2)) / SR
    ir = np.random.default_rng(seed).normal(size=len(s)) * np.exp(-s / .38) * np.minimum(s * 80, 1)
    return echo(np.fft.irfft(np.fft.rfft(x) * np.exp(-(HZ / 3800) ** 2) * (1 - np.exp(-(HZ / 160) ** 2)), N), ir / np.sqrt((ir ** 2).sum()))


def mix(parts):
    wet = {"pull": .30, "glitches": .12, "slam": .30, "dives": .25, "desert": .05, "worm": .22, "lair": 0}
    out = np.array([sum(p[i] for p in parts.values()) + hall(sum(wet[k] * p[i] for k, p in parts.items()), 400 + i) for i in range(2)])
    out = np.fft.irfft(np.fft.rfft(out) * (1 - np.exp(-(HZ / 34) ** 4)), N)          # nothing below what speakers can play
    return np.tanh(out * 1.15) * .84


def make():
    return {f.__name__: np.array(f()) for f in (pull, glitches, slam, dives, desert, worm, lair)}


def save(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    video = sys.argv[1]
    with tempfile.TemporaryDirectory() as d:
        save(d + "/sound.wav", mix(make()))
        new = os.path.splitext(video)[0] + ".sound.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", d + "/sound.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", new], check=True)
    os.replace(new, video)
    print("Added sound to", video)


if __name__ == "__main__":
    main()
