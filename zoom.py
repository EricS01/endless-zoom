"""Endless zoom: into Doom's eye, across the desert, down the worm's throat, and back out at Doom.

    python zoom.py               full video
    python zoom.py --draft       half size, faster
    python zoom.py --still 0     one picture at that second

Each world sits inside a hole in the one before it, 40 times smaller, so the camera never stops.
"""
import argparse, inspect, os
from multiprocessing import Pool
import cv2
import numpy as np
import glow as g
from glow import FPS, H, W, keys, lerp, show, soft

# ───────────── words on screen ─────────────
HOOK = ("Doomsday or Dune?", "couldn't pick so I coded both")
CTA = ("comment DOOM or DUNE", "and I'll send you the code")
HANDLE = "@ericsamuel.dev"

# ───────────── the camera ─────────────
HOLD = 1.5                     # the zoom waits this long while something pulls at the mask
T = 6.5 + HOLD                 # seconds for one full loop through both worlds
GRAB, SNAP = .30, 1.52         # when the pull starts, and when the mask slams back on
TURN = .33                     # how far the pull twists the head, in radians (about 19 degrees)
RATIO = 40.0                   # how much smaller each world is than the one around it
U = np.log(RATIO)
FAR = 3.0                      # camera distance when a world fills the frame
MID = .365                     # height of the vanishing point on screen
LINGER = .62                   # 0 = constant speed, near 1 = almost stops at Doom's face
ASK = .55, 1.09, 1.77          # how many worlds deep the ask shows, hides for the dive down the throat, and returns
CELL, STEP, MARGIN = 11.0, .7, 1.8    # letter size, zoom between detail levels, how far they reach past the frame
TOOTH = 15                     # letters per tooth

rgb = lambda *c: np.float32(c)
ICE, STEEL, DARK = rgb(.86, 1, 1), rgb(.46, .66, .72), rgb(.05, .11, .13)
GREEN, MOSS, MINT = rgb(.05, .80, .34), rgb(0, .16, .07), rgb(.62, 1, .72)
GOLD, AMBER, CREAM = rgb(1, .70, .22), rgb(1, .42, .07), rgb(1, .88, .62)
RUST, NIGHT, BLUE = rgb(.34, .07, .02), rgb(.03, .05, .20), rgb(.25, .45, 1)
MOON, NEON, SPARK = rgb(.72, .86, 1), rgb(.16, 1.25, .04), rgb(.85, 1.9, .45)


def depth(v):
    """Camera distance inside a world: far away it is a flat picture, up close it is a real place."""
    return FAR * np.exp(-np.logaddexp(0, 4 * v) / 4)


def pan(i, v):
    """Where the camera points in world i, drifting from the middle to the way in."""
    this, before = WORLDS[i % 2], WORLDS[(i - 1) % 2]
    if v < 0:
        return (pan(i - 1, v + U) - before.target) * RATIO
    if v > U:
        return this.target + pan(i + 1, v - U) / RATIO
    return this.target * soft(v / U / .55)


# ───────────── helpers ─────────────
_grid = np.random.default_rng(3).random((256, 256)).astype(np.float32)


def noise(x, y):
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = soft(x - ix), soft(y - iy)
    at = lambda a, b: _grid[(iy + b) % 256, (ix + a) % 256]
    return lerp(lerp(at(0, 0), at(1, 0), fx), lerp(at(0, 1), at(1, 1), fx), fy)


def cloud(x, y, n=4):
    return sum(noise(x * 2 ** k + 17 * k, y * 2 ** k + 9 * k) * .5 ** (k + 1) for k in range(n))


def segment(x, y, a, b):
    """Distance from a point to a line between a and b."""
    a, b = np.array(a), np.array(b) - np.array(a)
    k = np.clip(((x - a[0]) * b[0] + (y - a[1]) * b[1]) / (b @ b), 0, 1)
    return np.hypot(x - a[0] - k * b[0], y - a[1] - k * b[1])


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def ramp(v, dark, main, light):
    v = np.clip(v, 0, 1.6)[:, None]
    return np.where(v < .6, lerp(dark, main, v / .6), lerp(main, light, np.clip((v - .6) / .75, 0, 1))) * (.22 + 1.05 * v)


def march(solid, c, d, m, X, Y, zs):
    """Follows each ray from the camera until it enters something solid."""
    at = lambda z, i: (c[0] + X[i] * (d - z) / (m * d), c[1] + Y[i] * (d - z) / (m * d), z)
    zs = zs[zs < d - .02]
    alive, hit = np.arange(len(X)), np.full(len(X), np.nan)
    before = zs[0]
    for z in zs:
        inside = solid(*at(np.full(len(alive), z), alive)) < 0
        if inside.any():
            i = alive[inside]
            hi, lo = np.full(len(i), before), np.full(len(i), z)
            for _ in range(9):
                mid = (hi + lo) / 2
                deep = solid(*at(mid, i)) < 0
                lo, hi = np.where(deep, mid, lo), np.where(deep, hi, mid)
            hit[i] = lo
            alive = alive[~inside]
        before = z
        if not len(alive):
            break
    return hit


# ───────────── world 1: the mask ─────────────
class Doom:
    name, text = "doom", "DOOMSDAY "
    target, gate = np.array([.172, .084]), .2         # the eye we fall into, and how deep it sits
    steps = np.arange(.62, -.36, -.006)
    RIVETS = [(.195, .205), (.225, -.055), (.292, -.075), (.245, -.335), (.105, -.50)]
    HEIGHTS = [-1.3, -.80, -.60, -.30, 0, .20, .33, .40]
    OPENING = [.52, .46, .43, .425, .385, .30, .17, .0]        # half width of the hood's opening at those heights

    @staticmethod
    def brow(a):
        return .058 + .118 * np.clip((a - .035) / .27, 0, 1) ** .62

    @classmethod
    def hole(cls, x, y):
        a = np.abs(x)
        return np.maximum.reduce([y - cls.brow(a) + .010, .020 + .20 * (a - .06) + 1.0 * np.clip(a - .215, 0, 1) - y, .060 + .30 * (.09 - y) - a, a - .285])

    @classmethod
    def mouth(cls, x, y):
        a, frown = np.abs(x), .020 * (np.abs(x) / .13) ** 3
        return np.maximum.reduce([y + .283 + frown, -.350 - .5 * frown - y, a - .128 - .25 * (y + .32)])

    @classmethod
    def relief(cls, x, y):
        a = np.abs(x)
        # faceplate: flat front, angled cheeks, square jaw
        edge = np.interp(y, [-.575, -.56, -.50, -.42, -.30, -.05, .12, .34, .46], [.150, .172, .215, .258, .285, .312, .325, .315, .27]) - a
        z = .36 - .62 * .022 * np.logaddexp(0, (a - .13) / .022) - .9 * np.clip(a - .25, 0, 1) - .30 * (y + .02) ** 2
        brow, eye = cls.brow(a), cls.hole(x, y)
        above = y - brow
        # two brow plates with rounded lips, split by a ridge that runs into the nose
        z += np.where(above > 0, .060 * soft(above / .022) * np.exp(-above / .22), -.020 * np.exp(above / .05))
        z += np.where(above > -.02, np.where(a < .032, .090 - .060 * soft(above / .022) * np.exp(-np.clip(above, 0, 9) / .22), 0) - .022 * np.exp(-((a - .038) / .005) ** 2), 0)
        # a rim under each eye
        z += .024 * ((eye > .003) & (eye < .020) & (above < 0))
        # nose: a wedge with a flat front
        n = np.clip((.075 - y) / .29, 0, 1)
        w, f = .034 + .056 * n, .018 + .026 * n
        z += np.where((y < .085) & (y > -.215 + 2.4 * a ** 2), (.082 + .045 * n) * np.clip((w - a) / (w - f), 0, 1), 0)
        # cheek plates overlap: one under the eye, one further back
        seam = np.interp(a, [.06, .09, .13, .20, .33], [.0, -.075, -.130, -.185, -.215])
        back = -.085 - .35 * (a - .19)
        z += np.where((y > seam) & (above < 0) & (a > .05), .020 + .014 * ((y < back) & (a > .19)), 0)
        z -= .020 * np.exp(-((y - seam) / .006) ** 2) * (a > .075) * (above < 0)
        # open mouth with a lip around it, and a heavy chin
        gap = cls.mouth(x, y)
        z += np.where(gap < 0, -.13, .026 * np.exp(-((gap - .012) / .011) ** 2))
        z += .030 * soft((-.395 - y) / .03) * soft((.150 - a) / .02)
        z -= .018 * np.exp(-(segment(a, y, (.150, -.335), (.172, -.56)) / .006) ** 2)
        for p in cls.RIVETS:
            z += np.sqrt(np.clip(.013 ** 2 - (a - p[0]) ** 2 - (y - p[1]) ** 2, 0, None)) * 1.2
        face = np.where((edge > 0) & (y > -.57) & (y < .45), z, -9)
        # hood: loose and pointed, hanging forward over the forehead
        gape = np.interp(y, cls.HEIGHTS, cls.OPENING)
        out = np.interp(y, [-1.3, -.80, -.50, -.20, .10, .30, .42, .50, .555, .585], [.95, .74, .655, .60, .525, .43, .335, .235, .12, 0])
        rim = np.where(y > .40, np.hypot(a, y - .40), a - gape)
        q = np.clip((a - gape) / (out - gape + 1e-6), 0, 1)
        fold = (.020 * np.sin(q * 11 + 2.2 * y + .5) + .010 * np.sin(q * 25 - 4 * y)) * np.clip((.42 - y) / .35, 0, 1) * soft(rim / .08)
        dome = np.sqrt(np.clip(1 - (a / (out + 1e-6)) ** 4, 0, 1)) * np.sqrt(np.clip(1 - np.clip((y - .36) / .225, 0, 1) ** 3, 0, 1))
        hood = np.where((a < out) & (y < .585), np.where(rim < 0, .02, .06 + .44 * soft(rim / .05) ** .6 * dome + fold), -9)
        # knit collar bunched under the chin, then the cloak over the shoulders
        sag = y - .62 * a ** 2
        collar = np.where((sag < -.545) & (a < .60), .20 - .25 * a ** 2 + .040 * np.sin(sag * 34 + 2 * np.sin(x * 4)) + .006 * np.sin(x * 150 + 40 * sag) * np.sin(sag * 190), -9)
        top = -.52 - .52 * np.clip(a - .46, 0, 3) ** 1.2
        cape = np.where((y < top) & (a > .16 + .62 * np.clip(y + 1.12, 0, 1)), .27 + .12 * np.clip((top - y) / .10, 0, 1) ** .5 - .12 * a ** 2
                        + .040 * np.sin(15 * x + 3 * np.sin(2.2 * y) + 2 * np.sign(x)) + .014 * np.sin(37 * x + 4 * y), -9)
        return np.where(eye < 0, -9, np.stack([face, hood, cape, collar]))

    @classmethod
    def solid(cls, x, y, z):
        return z - cls.relief(x, y).max(0)

    @classmethod
    def piece(cls, x, y, seen):
        """0 mask, 1 hood, 2 cloak, 3 collar, 4 the air behind"""
        return np.where(seen, cls.relief(x, y).argmax(0), 4)

    @classmethod
    def facing(cls, x, y):
        """How much each letter faces sideways, -1 to 1."""
        side = [cls.relief(x + e, y).max(0) for e in (-.004, .004)]
        slope = np.clip((side[0] - side[1]) / .008, -6, 6)
        return slope / np.sqrt(1 + slope ** 2)

    @classmethod
    def light(cls, p, kind, facing, t):
        """Extra light on the figure from the green energy, and on whatever has turned toward us."""
        turn, pull = cls.struggle(t)
        right = np.clip(facing, 0, 1)
        flicker = .8 + .2 * np.sin(t * 53)
        metal = NEON * (np.clip(pull, 0, 1) * flicker * (.42 * right + .75 * np.clip((p[:, 0] - .22) / .09, 0, 1)))[:, None] + STEEL * (.55 * np.clip(turn, 0, 1) * right)[:, None]
        cloth = NEON * (.60 * np.clip(pull, 0, 1) * flicker * np.exp(-((p[:, 0] - .40) / .11) ** 2) * np.clip((.45 - p[:, 1]) / .2, 0, 1) * np.clip((p[:, 1] + .75) / .3, 0, 1))[:, None]
        return np.where((kind == 0)[:, None], metal, np.where((kind == 1)[:, None], cloth, 0)).astype(np.float32)

    @staticmethod
    def struggle(t):
        """How far the head is turned and how far the mask is off, 0 to 1."""
        if not GRAB - .15 < t < SNAP + .8:
            return 0., 0.
        since = t - SNAP
        if since < 0:
            shake = .10 * np.sin(t * 67) + .08 * np.sin(t * 103 + 1)
            pull = keys(t, (GRAB, 0), (GRAB + .26, .10), (GRAB + .46, .50), (GRAB + .60, .22), (GRAB + .92, .80), (SNAP - .18, .58), (SNAP - .02, 1.1))
            return keys(t, (GRAB - .14, 0), (GRAB + .56, .85), (SNAP, 1.04)), pull * (1 + shake)
        ring = np.exp(-since * 9) * np.cos(since * 34)
        return .92 * np.exp(-since * 11) * np.cos(since * 9) + .05 * ring, -.16 * np.exp(-since * 13) * np.cos(since * 40)

    @classmethod
    def pose(cls, p, kind, t):
        """Moves every piece while the mask is being pulled. kind 5 is the head under the mask."""
        turn, pull = cls.struggle(t)
        if not turn and not pull:
            return p
        kind = np.broadcast_to(kind, len(p))
        x, y, z = p.T.copy()
        on = kind == 0
        roll = pull * (.035 + .02 * np.sin(t * 59))
        x, y = np.where(on, x - roll * (y + .5) - .060 * pull, x), np.where(on, y + roll * x + .018 * pull, y)
        z = np.where(on, z + .21 * pull + .10 * pull * (y + .1), z)
        z = np.where(kind == 1, z * (1 - .78 * np.clip(turn, 0, 1.1)), z)          # the hood falls back
        yaw = TURN * turn * np.array([1, .30, .10, .30, 0, 1])[kind]
        c, n = np.cos(yaw), np.sin(yaw)
        return np.stack([c * x - n * z, y, n * x + c * z], 1).astype(np.float32)

    @classmethod
    def energy(cls, t, r):
        """Green strands that will not let the mask go, and the sparks when it lands."""
        turn, pull = cls.struggle(t)
        since = t - SNAP
        out = []
        if pull > .02 and since < 0:
            n, m = 118, 26
            q = r[:n]
            side = np.where(np.arange(n) % 2, 1., -1.)
            y = -.55 + .98 * q[:, 0]
            a = np.interp(y, [-.575, -.50, -.42, -.30, -.05, .12, .34, .46], [.150, .215, .258, .285, .312, .325, .315, .27])
            under = np.arange(n) % 9 == 0                       # a few come from under the chin
            y, a = np.where(under, -.56, y), np.where(under, .15 * q[:, 1], a)
            edge = np.stack([side * a, y, .36 - .62 * np.clip(a - .13, 0, 1) - .9 * np.clip(a - .25, 0, 1) - .03], 1)
            skull = np.stack([side * a * (.80 + .42 * q[:, 1]), y * .95 + .26 * (q[:, 2] - .5), -.20 + .20 * q[:, 3]], 1)
            A, B = cls.pose(edge, 0, t), cls.pose(skull, 5, t)
            def at(u):
                wave = np.sin(np.pi * u)
                p = lerp(A[:, None], B[:, None], u[None, :, None]).copy()
                for k, f in ((1, 1.), (0, .5)):
                    p[..., k] += f * wave * (.030 * np.sin(u * 8 + t * 24 + q[:, 4:5] * 40) + .016 * np.sin(u * 21 - t * 41 + q[:, 5:6] * 40))
                return p.reshape(-1, 3)
            u = np.linspace(0, 1, m)
            hot = (.35 + .65 * np.sin(u * 7 - t * 19 + q[:, 4:5] * 30) ** 2) * (.6 + .4 * np.sin(t * 47 + q[:, 5:6] * 50))
            glow = min(1., pull * 1.4)
            out.append((at(u), at(u + .03), lerp(NEON * .55, SPARK, hot.reshape(-1, 1) ** 3) * glow * np.repeat(.45 + .9 * q[:, 1] ** 3, m)[:, None], np.repeat(6.5 + 6.5 * q[:, 1] ** 3, m)))
        if 0 <= since < .7:
            q = r[150:520]
            a = q[:, 0] * 2 * np.pi
            fly = 1 - np.exp(-since * 6)
            p = np.stack([np.cos(a) * (.30 + (.25 + .9 * q[:, 1]) * fly), -.06 + np.sin(a) * (.50 + (.25 + .8 * q[:, 1]) * fly) - .5 * since ** 2, .15 + .5 * q[:, 2] * fly], 1)
            out.append((p, p * 1.02, lerp(NEON * 1.3, SPARK * 1.2, q[:, 3:4]) * np.exp(-since * 5), 7 + 9 * q[:, 4]))
        return out

    @classmethod
    def paint(cls, x, y, z, seen):
        """Colors for every letter: seen marks the ones on the figure, the rest is the air behind it."""
        layers = cls.relief(x, y)
        kind, h, e = layers.argmax(0), layers.max(0), .0035
        slope = lambda dx, dy: np.clip(cls.relief(x + dx, y + dy).max(0), h - .05, h + .05)
        n = unit(np.stack([(slope(-e, 0) - slope(e, 0)) / (2 * e), (slope(0, -e) - slope(0, e)) / (2 * e), np.ones_like(x)], 1))
        lit = lambda *l: np.clip(n @ unit(np.array(l, float)), 0, 1)
        around = np.mean([slope(q * np.cos(k), q * np.sin(k)) for q in (.012, .026) for k in np.arange(6) * np.pi / 3], 0)
        nook = np.clip(1 - 26 * np.clip(around - h, 0, 1), .12, 1)           # grooves and corners stay dark
        eye = cls.hole(x, y)
        fire = np.exp(-np.clip(eye, 0, 9) / .014)[:, None]
        # the hood throws its shadow over the forehead and temples
        gape = np.interp(y, cls.HEIGHTS, cls.OPENING)
        shade = np.clip((.36 - y) / .20, .10, 1) * np.clip((gape - np.abs(x)) / .13, .12, 1)
        worn = .78 + .44 * noise(x * 34, y * 34) * noise(x * 90 + 7, y * 90) * 2
        steel = .05 + .20 * lit(-.1, .1, 1) ** 6 + .85 * lit(-.66, .52, .54) ** 3 + 1.3 * lit(-.36, .40, .84) ** 30 + .60 * lit(.95, .15, .28) ** 6
        steel = steel * worn * np.where(cls.mouth(x, y) < 0, .03, 1)
        cloth = .02 + .62 * lit(-.7, .55, .5) ** 2.4 + .55 * lit(.9, .25, .2) ** 2.6
        cloth = cloth * np.where(kind == 1, np.clip((h - .05) / .30, .0, 1), np.clip((-.42 - y) / .25, 0, 1))
        knit = (.02 + .50 * lit(-.5, .7, .5) ** 2) * np.clip((-.52 - y) / .16, 0, 1) * (.6 + .4 * np.sin(x * 150 + 40 * (y - .62 * x ** 2)))
        col = np.where((kind == 0)[:, None], ramp(steel * shade * nook, DARK, STEEL, ICE), ramp(cloth * nook ** .5, MOSS, GREEN, MINT))
        col = np.where((kind == 3)[:, None], ramp(knit * nook ** .5, DARK, lerp(STEEL, GREEN, .45), ICE), col)
        col += AMBER * fire * .55 * (kind == 0)[:, None]
        # the air: smoke, and a ring of old magic
        r, a = np.hypot(x, y - .05), np.arctan2(y - .05, x)
        ring = sum(w * np.exp(-((r - q) / .013) ** 2) for q, w in ((.92, .9), (1.02, .5), (1.62, .8), (1.78, .5), (2.6, .7), (3.4, .7), (4.6, .6)))
        rune = ((np.floor(a / np.pi * 48) % 2 == 0) & (np.abs(r - .97) < .022)) * .55 + ((np.floor(a / np.pi * 30) % 3 != 0) & (np.abs(r - 1.70) < .045)) * .40
        star = sum(np.exp(-(segment(x, y - .05, 1.62 * np.array([np.cos(q), np.sin(q)]), 1.62 * np.array([np.cos(q + 2.4), np.sin(q + 2.4)])) / .010) ** 2) for q in np.arange(9) * 2 * np.pi / 9 + .3)
        smoke = np.clip(cloud(x * 1.3 + 4, y * 1.3 + 2, 5) - .36, 0, 1) * 1.1
        air = ramp(np.clip(smoke + ring + rune + .5 * star, 0, 1.3), MOSS * .6, GREEN * .75, MINT) * .62
        return np.where(seen[:, None], col, air)

    @classmethod
    def behind(cls, x, y):
        return np.full(len(x), -.8)

    @staticmethod
    def drift(t, r):
        """Embers rising past the hood."""
        p = np.stack([(r[:, 0] - .5) * 5, (r[:, 1] + (.03 + .05 * r[:, 3]) * t) % 1 * 5 - 2.5, r[:, 2] * 2.6 - .9], 1)
        p[:, 0] += .05 * np.sin(t * 1.3 + r[:, 4] * 9)
        return p, lerp(GREEN, MINT, r[:, 5:6]) * np.sin(np.pi * ((p[:, 1:2] + 2.5) / 5)) * (.5 + .5 * np.sin(t * 3 + r[:, 4:5] * 40))


# ───────────── world 2: the desert ─────────────
def _worm():
    p = np.array([[-.16, .13, .90], [-.16, .24, -1.0], [1.75, .95, -2.0], [1.55, -1.3, -1.1]])
    s = np.linspace(0, 1, 30)[:, None]
    return ((1 - s) ** 3 * p[0] + 3 * s * (1 - s) ** 2 * p[1] + 3 * s ** 2 * (1 - s) * p[2] + s ** 3 * p[3]).astype(np.float32)


class Dune:
    name, text = "dune", "DUNE "
    target, gate = np.array([-.16, .13]), 0.
    steps = np.concatenate([np.arange(2.9, -2.6, -.02), -2.6 - np.cumsum(np.linspace(.03, .4, 65))])
    SKY = -16.
    LINE = _worm()

    @staticmethod
    def hole(x, y):
        return np.hypot(x + .16, y - .13) - .068

    @staticmethod
    def piece(x, y, seen):
        return np.zeros(len(x), int)

    @staticmethod
    def facing(x, y):
        return np.zeros(len(x))

    @staticmethod
    def throat(z):
        return .068 + .235 * np.clip(z / .9, 0, 1.1) ** 1.15 + .010 * np.sin(z * 55) * np.clip(z * 8, 0, 1)

    @staticmethod
    def sand(x, z):
        crest = lambda q: 1 - np.abs(np.sin(q)) ** .8
        far = np.clip((-z - 2) / 8, 0, 1)
        bend = 1.6 * noise(x * .5 + 40, z * .4 + 40)
        y = -.80 + .24 * crest(x * .95 + z * .55 + bend) + .13 * crest(x * .5 - z * 1.25 + 1.5 * bend + 1) + far * (.80 * crest(x * .28 + z * .18 + bend * 1.3 + .6) - .10)
        return y + .22 * np.exp(-((x - 1.5) ** 2 + (z + 1.15) ** 2) / .5)

    @classmethod
    def worm(cls, x, y, z):
        """Distance to the body, and how far along it we are."""
        best, along = np.full(len(x), 9., np.float32), np.zeros(len(x), np.float32)
        near = np.flatnonzero((z < .95) & (z > -2.6) & (x > -.75) & (x < 2.4) & (y < 1.3))
        if len(near):
            P = np.stack([x[near], y[near], z[near]], 1).astype(np.float32)
            b, s = np.full(len(near), 99., np.float32), np.zeros(len(near), np.float32)
            for i, (p, q) in enumerate(zip(cls.LINE, cls.LINE[1:])):
                d, w = q - p, P - p
                k = np.clip(w @ d / (d @ d), 0, 1)
                r = np.linalg.norm(w - k[:, None] * d, axis=1)
                closer = r < b
                b, s = np.where(closer, r, b), np.where(closer, i + k, s)
            best[near], along[near] = b, s / (len(cls.LINE) - 1)
        plate = (along * 17) % 1
        rock = noise(x * 7 + z * 5, y * 7 - z * 3) * .6 + noise(x * 17 - z * 9, y * 17 + z * 13) * .4
        return best - .335 * (1 + .24 * along) * (1 + .13 * plate ** 2 - .10 * np.exp(-(plate / .12) ** 2) + .13 * (rock - .5)), along

    @classmethod
    def solid(cls, x, y, z):
        a = np.arctan2(y - .13, x + .16)
        lip = .87 + .05 * np.cos(3 * a + .6) + .05 * noise(a * 4 + 20, a * 0) + .02 * np.sin(a * 23)
        body = np.maximum(cls.worm(x, y, z)[0], z - lip)
        body = np.maximum(body, np.where(z > -.4, cls.throat(z) - np.hypot(x + .16, y - .13), -9))
        return np.minimum(body, y - cls.sand(x, z))

    @classmethod
    def paint(cls, x, y, z, seen):
        e = .004 + .004 * np.abs(z)
        z0 = np.where(seen, z, 0)
        f = lambda dx, dy, dz: cls.solid(x + dx * e, y + dy * e, z0 + dz * e)
        n = unit(np.stack([f(1, 0, 0) - f(-1, 0, 0), f(0, 1, 0) - f(0, -1, 0), f(0, 0, 1) - f(0, 0, -1)], 1))
        bare = seen & (y - cls.sand(x, z0) < cls.worm(x, y, z0)[0])
        n = np.where(bare[:, None], unit(n * rgb(2.6, 1, 2.6)), n)          # steeper light than the real slopes, like a low sun
        lit = lambda *l: np.clip(n @ unit(np.array(l, float)), 0, 1)
        dist, along = cls.worm(x, y, z0)
        r = np.hypot(x + .16, y - .13)
        inside = (z0 > -.05) & (z0 < .93) & (r < cls.throat(z0) + .02)
        body = (dist < y - cls.sand(x, z0)) & ~inside
        far = np.clip(-z0 / 14, 0, 1)
        # sand: warm on one side of every crest, violet on the other
        ripple = .10 * np.sin((x * 2.2 + z0 * 5 + 2 * noise(x * 2, z0 * 2)) * 9) * np.exp(-np.abs(z0) * .35)
        v = .03 + 1.15 * lit(-.88, .34, -.10) ** 1.5 + ripple + .12 * noise(x * 9, z0 * 9)
        col = ramp(v * lerp(1, .8, far), RUST, AMBER, CREAM) + rgb(.10, .03, .30) * lit(.9, .3, .2)[:, None]
        # worm: dark hide, warm light from the left, moonlight along the top
        hide = .12 + 1.0 * lit(-.8, .25, .5) ** 1.6 * (.55 + .45 * np.clip(((along * 17) % 1) * 3, 0, 1)) * (.55 + .9 * noise(x * 15 + z0 * 9, y * 15)) + .10 * noise(along * 160, np.arctan2(y, x) * 9)
        skin = ramp(hide, rgb(.10, .03, .05), rgb(.80, .34, .16), CREAM) + MOON * (.95 * lit(.35, .92, .1) ** 3)[:, None]
        lip = np.clip((z0 - .80) / .08, 0, 1) * (r < .42)
        col = np.where(body[:, None], skin + CREAM * (.30 * lip)[:, None], col)
        # throat: red walls, then green light from whatever is down there
        deep = np.clip(z0 / .9, 0, 1)
        wall = ramp(.10 + .40 * deep * (.6 + .4 * np.sin(z0 * 55)) + .12 * noise(np.arctan2(y - .13, x + .16) * 7, z0 * 14), rgb(.12, .01, .02), rgb(.80, .16, .08), AMBER)
        col = np.where(inside[:, None], wall + GREEN * (.55 * np.exp(-deep / .16) * (.45 + .55 * np.sin(z0 * 110) ** 2))[:, None], col)
        # sky: two moons over a blue night
        k = 2.5 / (2.5 - cls.SKY)
        sx, sy = x * k, y * k
        air = .10 + .50 * np.exp(-np.clip(sy, 0, 9) / .30) + .55 * np.clip(cloud(sx * 2.2 + 3 + sy, sy * 3.4 + 7, 5) - .40, 0, 1)
        sky = ramp(air, NIGHT, BLUE * .8, MOON) * .55
        for mx, my, mr, w in ((-.56, .74, .17, 1.15), (-.20, .93, .075, .95)):
            q = np.hypot(sx - mx, sy - my) / mr
            face = np.sqrt(np.clip(1 - q ** 2, 0, 1))
            glare = np.clip((sx - mx) * -.7 + (sy - my) * .5, -1, 1) / mr
            sky = np.where((q < 1)[:, None], MOON * (w * np.clip(.35 + .55 * glare + .35 * face - .35 * cloud(sx * 14, sy * 14, 3), .06, 2))[:, None], sky + BLUE * (.45 * np.exp(-(q - 1) / .5))[:, None])
        return np.where(seen[:, None], col, sky)

    @classmethod
    def behind(cls, x, y):
        return np.full(len(x), cls.SKY)

    @staticmethod
    def drift(t, r):
        """Sand on the wind."""
        p = np.stack([(r[:, 0] + (.05 + .07 * r[:, 3]) * t) % 1 * 7 - 3.5, -.62 + 1.3 * r[:, 1] ** 2.2, r[:, 2] * 5 - 2.8], 1)
        p[:, 1] += .04 * np.sin(p[:, 0] * 3 + r[:, 4] * 9)
        glow = np.sin(np.pi * (p[:, 0] + 3.5) / 7) * .8
        age, k = (r[:, 0] + t * (.28 + .2 * r[:, 3])) % 1, np.arange(len(r))
        turn = np.pi * (1.08 + .84 * r[:, 1])
        fall = np.stack([-.16 + .335 * np.cos(turn), .13 + .335 * np.sin(turn) - 1.0 * age ** 2, .80 - .5 * r[:, 2] + .15 * age], 1)
        burst = np.stack([1.45 + (r[:, 1] - .5) * (.9 + 1.1 * age), -.62 + 1.5 * age * (1 - age) * r[:, 4], -.7 + .9 * (r[:, 2] - .5)], 1)
        p = np.where((k % 5 < 2)[:, None], fall, np.where((k % 5 == 2)[:, None], burst, p))
        glow = np.where(k % 5 < 3, np.sin(np.pi * age) * .9, glow)
        return p, lerp(AMBER, CREAM, r[:, 5:6]) * glow[:, None]

    @staticmethod
    def teeth(t):
        """Rings of long teeth, each one a strand of letters leaning into the throat."""
        P, Q, col = [], [], []
        for k, (z, count, reach) in enumerate(((.90, 52, .46), (.66, 40, .50), (.44, 30, .50), (.25, 22, .44))):
            a = (np.arange(count) + .5 * (k % 2)) * 2 * np.pi / count
            u = np.linspace(0, 1, TOOTH)
            A, V = np.meshgrid(a, u, indexing="ij")
            rim = Dune.throat(z) * (1 + .03 * np.sin(t * 1.9 - k * .8))
            def curve(V):
                R = rim * (1 - reach * V * (1 + .10 * np.sin(A * 5 + k)))
                bend = A + .10 * V ** 2 * np.sin(t * 1.5 + A * 3 + k)
                return np.stack([-.16 + R * np.cos(bend), .13 + R * np.sin(bend), z + .05 * np.sin(np.pi * V) - .16 * V ** 1.5 * (z / .9 + .2)], -1).reshape(-1, 3)
            P.append(curve(V)); Q.append(curve(V + .05))
            v = V.reshape(-1, 1)
            col.append(lerp(AMBER * .8, lerp(CREAM, ICE, .5) * 1.25, v ** .8) * lerp(.22, 1, z / .9) + GREEN * .25 * np.exp(-z / .22))
        return np.concatenate(P), np.concatenate(Q), np.concatenate(col)


WORLDS = [Doom, Dune]


# ───────────── turning worlds into letters ─────────────
LEVELS = np.arange(-1.75, 3.6, STEP)


def layer(job):
    """Letters stuck to every surface that is in view at one zoom level."""
    i, v = job
    w, half = WORLDS[i], W / 2
    d, m, c = depth(v), np.exp(v), pan(i, v)
    ch = CELL * (.8 if v < 0 else 1)
    cw = ch * .62
    nx, ny = int(MARGIN * half / cw), int(MARGIN * 720 / ch)
    col, row = (q.ravel() for q in np.meshgrid(np.arange(-nx, nx + 1), np.arange(-ny, ny + 1)))
    X, Y = col * cw / half, row * ch / half
    spot = lambda z: (c[0] + X * (d - z) / (m * d), c[1] + Y * (d - z) / (m * d))
    z = march(w.solid, c, d, m, X, Y, w.steps)
    seen = np.isfinite(z)
    through = np.zeros(len(X), bool)
    if d > w.gate:                                          # rays that fall through the hole belong to the next world
        hx, hy = spot(w.gate)
        through = (w.hole(hx, hy) < 0) & (np.nan_to_num(z, nan=-99) < w.gate)
    else:                                                   # already past it: nothing of this world is left ahead
        through[:] = True
    z = np.where(seen, z, w.behind(*spot(.12)))
    z = np.where(z > d - .03, np.nan, z)
    x, y = spot(z)
    ok = ~through & np.isfinite(z)
    paint = w.paint(x[ok], y[ok], z[ok], seen[ok])
    keep = paint.max(1) > .02
    return dict(p=np.stack([x[ok], y[ok], z[ok]], 1)[keep].astype(np.float32), c=paint[keep].astype(np.float32),
                t=((col - 7 * row) % len(w.text))[ok][keep].astype(np.int8), k=w.piece(x[ok], y[ok], seen[ok])[keep].astype(np.int8),
                n=w.facing(x[ok], y[ok])[keep].astype(np.float32), u=(ch * (d - z[ok][keep]) / (m * d)).astype(np.float32))


def build():
    """Both worlds at several zoom levels, so there is always finer detail to fall into. Kept in cache/."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "cache", "worlds.npz")
    if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(__file__):
        jobs = [(i, v) for i in range(2) for v in LEVELS]
        with Pool(min(8, os.cpu_count() or 2)) as pool:
            done = pool.map(layer, jobs, chunksize=1)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **{f"{k}{n}": a for n, one in enumerate(done) for k, a in one.items()})
    f = np.load(path)
    get = lambda n: {k: f[f"{k}{n}"] for k in "pctukn"}
    return [[get(i * len(LEVELS) + j) for j in range(len(LEVELS))] for i in range(2)]


class Scene:
    def __init__(self):
        self.layers = build()
        self.now, self.shake, self.front = 0., (0., 0.), None
        self.dust = np.random.default_rng(5).random((2, 1100, 6))

    def clock(self, i):
        return clock(i, self.now)

    def flare(self, outer):
        """The eyes blaze as the mask locks back in."""
        since = self.now - SNAP
        return 1 + 1.6 * np.exp(-since * 3.2) if outer is Doom and 0 <= since < 2 else 1.


def at_time(sc, t):
    """Shakes the camera when the mask lands."""
    since = t - SNAP
    k = .030 * np.exp(-since * 8) if 0 <= since < .8 else 0.
    if GRAB + .2 < t < SNAP:
        k = .0025
    sc.now, sc.shake = t, (k * np.sin(t * 83), k * np.cos(t * 97))


def camera(i, v, t):
    """Turns places in world i into screen positions, scale, and distance."""
    w = WORLDS[i % 2]
    d, m, c = depth(v), np.exp(v), pan(i, v)
    sway = .10 * np.sin(t * .9 + .5) * (1 - soft(v / 1.3)) * soft((v + 2.2) / 1.6)
    cs, sn = np.cos(sway), np.sin(sway)

    def project(p, kind=None, still=False):
        if still:
            x, y, z = p.T
        else:
            if kind is not None and w is Doom:
                p = w.pose(p, kind, t)
            x, y = p[:, 0] - w.target[0], p[:, 1]
            x, z = w.target[0] + cs * x + sn * p[:, 2], cs * p[:, 2] - sn * x
        k = m * d / np.maximum(d - z, 1e-3)
        return k * (x - c[0]), k * (y - c[1]), k, d - z
    return project


def world(img, sc, i, v, t, s):
    """Draws one world at zoom level v. 0 fills the frame, U puts the camera at the next world."""
    w, half, (h, wd) = WORLDS[i % 2], W / 2 * s, img.shape[:2]
    d = depth(v)
    fade = float(soft((v + U + 1.2) / .9))
    project = camera(i, v, t)
    outer = WORLDS[(i - 1) % 2]
    D, M, C = depth(v + U), np.exp(v + U), pan(i - 1, v + U)
    busy = w is Doom and any(w.struggle(t))
    cell = 9 * s                                            # a coarse map of what is in front, only needed while things turn
    gw, gh = int(wd / cell) + 3, int(h / cell) + 3
    spot = lambda x, y: np.clip((y / cell).astype(int) + 1, 0, gh - 1) * gw + np.clip((x / cell).astype(int) + 1, 0, gw - 1)
    if i == 0:
        sc.front = None

    # each eye carries its own small desert, and it has to follow the mask
    follow = {}
    if outer is Doom and v + U < 1.3:
        seen_by = camera(i - 1, v + U, sc.clock(i - 1))
        for side in (1, -1):
            e = np.array([side * outer.target[0], outer.target[1], outer.gate])
            pts = np.float32([e, e + [.05, 0, 0], e + [0, .05, 0]])
            X0, Y0, _, _ = seen_by(pts, still=True)
            X1, Y1, _, gap = seen_by(pts, kind=0)
            basis = np.array([[X0[1] - X0[0], Y0[1] - Y0[0]], [X0[2] - X0[0], Y0[2] - Y0[0]]])
            moved = np.array([[X1[1] - X1[0], Y1[1] - Y1[0]], [X1[2] - X1[0], Y1[2] - Y1[0]]])
            follow[side] = (np.array([X0[0], Y0[0]]), np.linalg.solve(basis, moved), np.array([X1[0], Y1[0]]), gap[0])

    def draw(p, col, size, chars, tip=None, twin=0., kind=None):
        X, Y, k, gap = project(p, kind)
        X = X - twin
        ok = (gap > .035) & (np.abs(X) < 1.12) & (Y < 1.45) & (Y > -1.3)
        a = np.clip((gap - .035) / .05, 0, 1) * fade
        px = size * k * s
        a = a * np.clip((120 * s - px) / (60 * s), 0, 1)
        if w.gate:
            a = np.where(p[:, 2] < w.gate, a * np.clip((d - w.gate) / .08, 0, 1), a)
        if D > outer.gate:                                  # only visible through the hole in the world around it
            q = (D - outer.gate) / (M * D)
            a = a * np.clip(-outer.hole(C[0] + X * q, C[1] + Y * q) / q / .02, 0, 1)
            if outer is Doom:                               # each eye shows its own copy
                a = a * ((C[0] + X * q > 0) == (twin == 0))
        if follow:
            was, turn, now, near = follow[-1 if twin else 1]
            X, Y = ((np.stack([X, Y], 1) - was) @ turn + now).T
            if sc.front is not None and twin:               # the far eye slips behind the nose
                a = a * (sc.front[spot(wd / 2 + X * half, MID * H * s - Y * half)] > near - .19)
        x, y = wd / 2 + (X + sc.shake[0]) * half, MID * H * s - (Y + sc.shake[1]) * half
        if busy and kind is not None and sc.front is not None:
            a = a * np.where(gap > sc.front[spot(x, y)] + .055, .04, 1.)
        a = a * np.clip((1335 - y / s) / 110, 0, 1)
        on = np.flatnonzero(ok & (a > .012))
        x, y, px, col = x[on], y[on], px[on], col[on] * a[on, None]
        tiny = px < 5.5
        if tiny.any():
            g.dots(img, x[tiny], y[tiny], (col[tiny] * (.30 * px[tiny] ** 2)[:, None]).astype(np.float32))
        big = np.flatnonzero(~tiny)
        if len(big):
            ang = np.zeros(len(big), int)
            if tip is not None:
                X2, Y2, _, _ = project(tip[on[big]])
                ang = np.round(np.degrees(np.arctan2(-(Y2 - Y[on[big]]), X2 - X[on[big]])) / 360 * g.ANGLES).astype(int) % g.ANGLES
            g.splat(img, x[big], y[big], np.round(px[big]).astype(int), ang, [w.text[q] for q in chars[on[big]]], col[big].astype(np.float32))

    L = sc.layers[i % 2]
    f = np.clip((v - LEVELS[0]) / STEP, 0, len(L) - 1)
    j = min(int(f), len(L) - 2)
    if busy:
        p, k = L[j]["p"], L[j]["k"]
        ex, ey = (q.ravel() for q in np.meshgrid(np.arange(-.29, .29, .008), np.arange(0, .19, .008)))
        eyes = w.hole(ex, ey) < .004                        # nothing behind the mask shows through the eyes
        p = np.concatenate([p, np.stack([ex, ey, ex * 0 + w.gate], 1)[eyes].astype(np.float32)])
        k = np.concatenate([k, np.zeros(eyes.sum(), np.int8)])
        X, Y, _, gap = project(p, k)
        front = np.full(gw * gh, 99., np.float32)
        use = k < 4
        np.minimum.at(front, spot(wd / 2 + (X[use] + sc.shake[0]) * half, MID * H * s - (Y[use] + sc.shake[1]) * half), gap[use].astype(np.float32))
        sc.front = cv2.erode(front.reshape(gh, gw), np.ones((3, 3), np.uint8)).ravel()
    pulse = lambda p: 1 + .55 * np.exp(-((np.hypot(p[:, 0] - w.target[0], p[:, 1] - w.target[1]) - (t + 1.4) * .75) / .13) ** 2)[:, None]
    if w is Doom:                                           # the shockwave when the mask lands
        pulse = lambda p: 1 + 1.7 * np.exp(-max(t - SNAP, 0) * 3) * (t > SNAP) * np.exp(-((np.hypot(p[:, 0], p[:, 1] + .05) - (t - SNAP) * 2.4) / .10) ** 2)[:, None]
    if v < -1.9:                                            # still far away: just a warm glow behind the eyes
        page, img = img, np.zeros_like(img)
    twins = (0., 2 * outer.target[0] * M) if outer is Doom and D > outer.gate and v < -1. else (0.,)
    for q, share in ((j, 1 - soft(f - j)), (j + 1, soft(f - j))):
        if share > .01:
            p = L[q]["p"]
            for twin in twins:
                chars = L[q]["t"]
                if busy and glitching(t):                   # letters on the mask scramble too
                    mix = np.random.default_rng(int(t * FPS)).random(len(chars))
                    chars = np.where((mix < .4 * glitching(t)) & (L[q]["k"] == 0), (mix * 1e4).astype(int) % len(w.text), chars)
                col = L[q]["c"] + w.light(p, L[q]["k"], L[q]["n"], t) if busy else L[q]["c"]
                size = L[q]["u"] * (1 + .45 * np.clip(L[q]["n"], 0, 1) * (L[q]["k"] == 0) * min(1., w.struggle(t)[0])) if busy else L[q]["u"]
                draw(p, col * share * pulse(p) * sc.flare(outer), size, chars, twin=twin, kind=L[q]["k"])
    if v > -2.6:
        r = sc.dust[i % 2]
        p, col = w.drift(t + 20, r)
        draw(p, col * .9 * float(soft((v + 2.6) / 1.5)), np.full(len(p), 11.), (r[:, 0] * 97).astype(int) % len(w.text))
        if w is Doom:
            for p, tip, col, size in w.energy(t, r):
                draw(p, col, size, np.arange(len(p)) % len(w.text), tip, kind=np.full(len(p), 4))
        if w is Dune:
            p, tip, col = w.teeth(t)
            along = np.arange(len(p)) % TOOTH
            draw(p, col, 13 - 7.5 * along / TOOTH, (along + np.arange(len(p)) // TOOTH) % 4, tip)
    if v < -1.9:
        near = float(soft((v + 2.6) / .7))
        tint = (AMBER * 1.5 + .12) if w is Dune else GREEN * .9 + .15
        soften = cv2.GaussianBlur(img, (0, 0), 3.2 * s + .4)
        page += lerp(soften.max(2, keepdims=True) * tint * 2.4, img, near).astype(np.float32)


def travel(t):
    """Total zoom at a moment: slow on Doom's face, then it never lets up until he is back."""
    wait = lambda x: HOLD * soft((x + .2) / 2.3)
    q = (t - wait(t) - wait(t - T) + wait(0)) / (T - HOLD) * 2
    return U * (q - LINGER / (2 * np.pi) * (np.sin(np.pi * q) + np.sin(2 * np.pi * q) / 2))


def when(worlds):
    """The moment the camera is this many worlds deep."""
    at = np.linspace(0, T, 2001)
    return float(np.interp(worlds * U, [travel(x) for x in at], at))


def clock(i, t):
    """Seconds since world i filled the frame."""
    return t - i // 2 * T - i % 2 * ((T - HOLD) / 2 + HOLD)


GLITCHES = ((GRAB + .22, .07, .45), (GRAB + .58, .10, .60), (GRAB + .92, .07, .55), (SNAP, .20, 1.), (SNAP + .34, .07, .40))


def glitching(t):
    return max([k * (1 - .6 * (t - a) / d) for a, d, k in GLITCHES if a <= t < a + d], default=0.)


def glitch(img, t, s):
    """Slides strips of the picture sideways and pulls the colors apart."""
    k = glitching(t)
    if not k:
        return
    rng = np.random.default_rng(int(t * FPS) + 11)
    end = int(1335 * s)
    for _ in range(int(4 + 12 * k)):
        y, tall = int(rng.random() * end), int((6 + 80 * rng.random() ** 2) * s) + 1
        y2 = min(y + tall, end)
        img[y:y2] = np.roll(img[y:y2], int(rng.normal() * 48 * k * s), 1) * (1 + .5 * k * rng.random())
    gap = int(round((4 + 11 * k) * s))
    img[:end, :, 0] = np.roll(img[:end, :, 0], gap, 1)
    img[:end, :, 2] = np.roll(img[:end, :, 2], -gap, 1)


def code():
    src = "while True:\n    pull(doom.mask, by=magneto)    # nope\n    zoom(into=doom.eye)\n    zoom(into=worm.mouth)\n\n\n"
    return src + inspect.getsource(travel) + "\n\n" + inspect.getsource(depth) + "\n\n" + inspect.cleandoc("\n" + inspect.getsource(Dune.throat)) + "\n"


def render(t, sc, s=1.):
    w, h = int(W * s) // 2 * 2, int(H * s) // 2 * 2
    img = np.zeros((h, w, 3), np.float32)
    u = travel(t)
    at_time(sc, t)
    for i in range(4):                                      # mask, desert, the mask inside it, the desert inside that
        v = u - i * U
        if -U - 1.2 < v < U + .35:
            world(img, sc, i, v, clock(i, t), s)

    glitch(img, t, s)

    # words, on a patch of shade so they stay readable
    a, b = float(np.clip((2.6 - t) / .3, 0, 1)), max(show(t, when(ASK[0]), when(ASK[1]), .2, .25), show(t, when(ASK[2]), T - .05, .2, .25))
    yy = (np.arange(h) / s - 316) / 118
    img *= (1 - .86 * max(a, b) * np.exp(-yy ** 4))[:, None, None].astype(np.float32)
    g.put(img, HOOK[0], 276, 70, ICE * 1.1, a, s)
    g.put(img, HOOK[1], 360, 46, AMBER * 1.5 + .1, a, s)
    g.put(img, CTA[0], 276, 66, MINT * 1.15, b, s)
    g.put(img, CTA[1], 360, 44, ICE * .95, b, s)
    g.put(img, HANDLE, 1352, 24, STEEL * 1.1, 1.2, s, bold=False)
    if not hasattr(sc, "code"):
        sc.code = g.code_strip(code(), ((150, 200, 205), (60, 95, 100), (255, 190, 110), (70, 235, 130)), s)
    g.code_panel(img, sc.code, t / T, s)
    flash = .65 * np.exp(-(t - SNAP) * 9) if t >= SNAP else 0.
    return g.finish(img, s, .80 + flash, int(t * 1000))


_job = {}


def _init(s):
    cv2.setNumThreads(1)
    _job.update(sc=Scene(), s=s)


def _work(n):
    return render(n / FPS, _job["sc"], _job["s"]).tobytes()


def _still(t):
    return render(t, _job["sc"], _job["s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true"); ap.add_argument("--still", type=float, nargs="+"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    s = .5 if a.draft else 1.
    build()                                                 # once, before the workers start
    if a.still is not None:
        out = a.out or "zoom.png"
        with Pool(min(8, len(a.still)), _init, (s,)) as pool:
            cv2.imwrite(out, np.concatenate(pool.map(_still, a.still, chunksize=1), 1)[..., ::-1])
        return print("Saved", out)
    g.write_video(a.out or "zoom.mp4", round(T * FPS), s, _init, _work)


if __name__ == "__main__":
    main()
