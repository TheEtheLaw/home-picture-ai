"""(1.10.0) The look ahead for a TV that can't do its own.

Home's ad watch looks at a channel ahead of the screen: the other TVs decode what their player has downloaded a second
time, off screen, and make small pictures of it (LookAhead in Home). A Samsung TV's app can't: its one decoder has the
channel on screen, and the picture there can't be copied. So its app hands the picture over as it comes in, still
packed, on a line of its own (GET /ahead, then both ways), and what the ad watch goes by is made here: a 320x180 picture
twice a second of the stream, the black moments and the cuts between them, the spot of the channel's logo in full size
when it asks. The sums are LookAhead's own, number for number, so the ad watch sees the same as on the other TVs.

Decoded by the Pi's own H.264 decoder when it takes the stream (it hardly uses the processor), else by the processor at
a low priority, leaving out the pictures no other one is made from when there are over 30 a second. Nothing is kept:
the last pictures stay in memory a while, so the AI can be asked about one by its number (POST /look?pic=N, POST
/read?pic=N) instead of it going to the TV and back.

A line's pieces, both ways: a letter, the length (4 bytes, big-endian), the piece.
    from the TV   F  {"codec", "w", "h", "fps", "extra" (base64), "bt601", "step", "black", "cut", "spike", "cuts",
                      "pic": [320, 180], "big": [1920, 1080]}
                  S  time (8 bytes, microseconds), key (1), one picture's data
                  U  time: nothing is told of what's up to there (a stream looked at from the middle)
                  C  the logo's spot, 4 numbers of 2 bytes (none: no more)      W  1 or 0: whole pictures to read
    from here     P  time, number (4), black moments (count 2, each from and to), cuts (count 1, each time, change
                      (float), its picture), the spot (1 or 0; its 4 numbers, its picture), the picture (RGB)
                  B  time, number, width, height: a whole picture is here to read (POST /read?pic=N)
                  I  {"by", ...}: what decodes it       X  {"why"}: it can't be done, and the line ends
"""
import base64
import collections
import json
import os
import socket
import struct
import threading
import time
from fractions import Fraction

import numpy as np

try:
    import av
    WHY_NOT = None
    try:
        av.logging.set_level(None)  # (a stream's slips aren't this app's log's)
    except Exception:
        pass
except Exception as e:  # (the app goes on without: only this can't)
    av = None
    WHY_NOT = 'the decoder is not here (%s)' % type(e).__name__

US = Fraction(1, 1_000_000)
MOST_PIECE = 12 << 20     # one piece of a line, at most
ROOM = 20 << 20           # what waits to be decoded; past it the TV waits (it holds the rest itself)
PICS = 240                # small pictures kept to be asked about (two minutes of them, 40 MB)
BIGS = 3                  # whole ones
FULL_STEP = 1_000_000     # a whole picture each second of the stream at most, while they're asked for
HARD = '/dev/video10'     # the Pi 4's own decoder
HARD_TRIES = 90           # this many pictures handed to it and none back: it doesn't do this one
HARD_AGAIN = 6 * 3600     # and it's tried with the like again after this long
CODECS = {'h264': 'h264', 'hevc': 'hevc', 'mpeg2': 'mpeg2video', 'mpeg4': 'mpeg4', 'vp9': 'vp9', 'av1': 'libdav1d'}

told = {'lines': 0, 'on': 0, 'by': '', 'note': '', 'pictures': 0, 'ms': 0.0, 'late': 0}
lock = threading.Lock()
numbers = 0
pics = collections.OrderedDict()   # number -> (RGB, the picture as a line gave it)
bigs = collections.OrderedDict()   # number -> (the planes, copied)
lines = []
hard_bad = {}                      # what the Pi's own decoder didn't take lately: "codec WxH" -> (why, when)


def ready():
    return av is not None


def view():
    """For GET /status."""
    if av is None:
        return {'ready': False, 'note': WHY_NOT}
    return {'ready': True, 'on': len(lines), 'lines': told['lines'], 'by': told['by'], 'note': told['note'],
            'pictures': told['pictures'], 'ms': round(told['ms'], 2), 'own': os.path.exists(HARD)}


def own(key):
    """Whether the Pi's own decoder is there, and hasn't lately been unable to do this kind."""
    b = hard_bad.get(key)
    return os.path.exists(HARD) and (b is None or time.time() - b[1] > HARD_AGAIN)


def number():
    global numbers
    with lock:
        numbers = numbers % 2_000_000_000 + 1
        return numbers


def keep(shelf, n, what, most):
    with lock:
        shelf[n] = what
        while len(shelf) > most:
            shelf.popitem(last=False)


def picture(n):
    """A small picture still here, by its number (RGB), or None."""
    with lock:
        return pics.get(n)


def whole(n):
    """A whole picture still here, by its number, as a PIL image, or None."""
    with lock:
        p = bigs.get(n)
    if p is None:
        return None
    from PIL import Image
    return Image.fromarray(rgb(*p))


def rgb(y, u, v, bt709):
    """4:2:0 planes (limited range) to RGB, whole."""
    h, w = y.shape
    c = (np.minimum(np.arange(h) >> 1, u.shape[0] - 1)[:, None], np.minimum(np.arange(w) >> 1, u.shape[1] - 1))
    return colours(y.astype(np.int32), u[c].astype(np.int32), v[c].astype(np.int32), bt709)


def colours(y, u, v, bt709):
    """As LookAhead.Yuv.argb: limited range, BT.709 (HD) or BT.601 (SD)."""
    c, d, e = 298 * (y - 16) + 128, u - 128, v - 128
    if bt709:
        r, g, b = c + 459 * e, c - 55 * d - 136 * e, c + 541 * d
    else:
        r, g, b = c + 409 * e, c - 100 * d - 208 * e, c + 516 * d
    return np.clip(np.stack((r, g, b), -1) >> 8, 0, 255).astype(np.uint8)


class Planes:
    """A decoded picture's planes, read in place (as LookAhead.Yuv)."""

    def __init__(self, f):
        name = f.format.name
        if name not in ('yuv420p', 'yuvj420p', 'nv12', 'yuv420p10le'):
            f = f.reformat(format='yuv420p')
            name = 'yuv420p'
        self.w, self.h, self.keep = f.width, f.height, f
        p = f.planes
        deep = name.endswith('10le')
        kind, size = (np.uint16, 2) if deep else (np.uint8, 1)
        self.shift = 2 if deep else 0
        plane = lambda q: np.frombuffer(q, kind).reshape(-1, q.line_size // size)
        self.y = plane(p[0])
        if name == 'nv12':
            c = plane(p[1])
            self.u, self.v = c[:, 0::2], c[:, 1::2]
        else:
            self.u, self.v = plane(p[1]), plane(p[2])

    def at(self, plane, rows, cols):
        a = plane[rows[:, None], cols]
        return (a >> self.shift).astype(np.int32) if self.shift else a.astype(np.int32)

    def grid(self):
        """Its brightness at 16 x 9 points, 0 to 255 as a screen copy's, and its mean."""
        a = self.at(self.y, (np.arange(9) * 2 + 1) * self.h // 18, (np.arange(16) * 2 + 1) * self.w // 32)
        m = int(a.sum()) // 144
        return np.clip((a - 16) * 255 // 219, 0, 255), max(0, min(255, (m - 16) * 255 // 219))

    def small(self, w, h, bt709):
        """The whole picture, w x h: each point the mean of four of the picture's, its colour at the middle."""
        r, c = np.arange(h), np.arange(w)
        ya, yb, ym = (r * 4 + 1) * self.h // (h * 4), (r * 4 + 3) * self.h // (h * 4), (r * 2 + 1) * self.h // (h * 2)
        xa, xb, xm = (c * 4 + 1) * self.w // (w * 4), (c * 4 + 3) * self.w // (w * 4), (c * 2 + 1) * self.w // (w * 2)
        y = (self.at(self.y, ya, xa) + self.at(self.y, ya, xb) + self.at(self.y, yb, xa) + self.at(self.y, yb, xb) + 2) >> 2
        return colours(y, self.at(self.u, ym >> 1, xm >> 1), self.at(self.v, ym >> 1, xm >> 1), bt709)

    def spot(self, box, bw, bh, bt709):
        """The spot [x, y, w, h] of a bw x bh picture, from this one's points."""
        x, y, w, h = box
        r = np.clip((y + np.arange(h)) * self.h // bh, 0, self.h - 1)
        c = np.clip((x + np.arange(w)) * self.w // bw, 0, self.w - 1)
        return colours(self.at(self.y, r, c), self.at(self.u, r >> 1, c >> 1), self.at(self.v, r >> 1, c >> 1), bt709)

    def whole(self):
        """Its planes copied out, 8 bits, for a read later (a 4K one at half its size: the reader takes no bigger)."""
        k = 2 if self.w * self.h > 1920 * 1088 else 1
        h, w = self.h // k & ~1, self.w // k & ~1
        cut = lambda p, a, b: ((p[::k, ::k][:a, :b] >> self.shift).astype(np.uint8) if self.shift else p[::k, ::k][:a, :b].copy())
        return cut(self.y, h, w), cut(self.u, h // 2, w // 2), cut(self.v, h // 2, w // 2)


class Decoder:
    """One stream's: the Pi's own, or the processor's."""

    def __init__(self, f):
        self.f = f
        self.w, self.h = int(f.get('w') or 0), int(f.get('h') or 0)
        self.fps = float(f.get('fps') or 0)
        self.codec = f.get('codec')
        self.extra = base64.b64decode(f.get('extra') or '')
        if self.codec not in CODECS:
            raise ValueError('it does not know %s' % str(self.codec)[:20])
        self.big = self.w * self.h > 1920 * 1088
        self.key = '%s %dx%d' % (self.codec, self.w, self.h)
        self.ctx, self.hard, self.fed, self.out, self.since = None, False, 0, 0, []
        if self.codec == 'h264' and not self.big and own(self.key):
            try:
                self.open(True)
                return
            except Exception as e:
                self.cannot('it did not start: %s' % type(e).__name__)
        self.open(False)

    def open(self, hard):
        self.hard, self.fed, self.out = hard, 0, 0
        c = av.CodecContext.create('h264_v4l2m2m' if hard else CODECS[self.codec], 'r')
        if self.extra:
            c.extradata = self.extra
        c.pkt_timebase = US
        if self.w > 0 and self.h > 0:
            c.width, c.height = self.w, self.h
        if hard:
            c.pix_fmt = 'yuv420p'
        else:
            c.thread_type = 'AUTO'
            c.thread_count = 3
            c.options = {'skip_loop_filter': 'noref'}
            # (Over 1080p, a second decoder can't keep up: only the pictures whole in themselves, one every second or so.)
            c.skip_frame = 'NONKEY' if self.big else 'NONREF' if self.fps == 0 or self.fps > 31 else 'DEFAULT'
        c.open()
        self.ctx = c

    def by(self):
        return "the Pi's own decoder" if self.hard else 'the processor (whole pictures only)' if self.big else 'the processor'

    def feed(self, us, key, data):
        """The pictures ready then."""
        if self.hard and self.out == 0:  # (kept till it has shown it can: the processor starts over with them if it can't)
            self.since.append((us, key, data))
        try:
            return self.go(us, key, data)
        except Exception as e:
            if not self.hard:
                raise
            return self.soft(type(e).__name__)

    def go(self, us, key, data):
        p = av.Packet(data)
        p.pts, p.dts, p.time_base, p.is_keyframe = us, None, US, key
        self.fed += 1
        l = self.ctx.decode(p)
        if l and self.out == 0:
            self.since = []
        self.out += len(l)
        if self.hard and self.out == 0 and self.fed >= HARD_TRIES:
            return self.soft('nothing came of %d pictures' % self.fed)
        return l

    def cannot(self, why):
        hard_bad[self.key] = (why, time.time())
        told['note'] = "the Pi's own decoder doesn't take %s (%s)" % (self.key, why)

    def soft(self, why):
        """The Pi's own decoder didn't do it: the processor, from where the stream began here."""
        self.cannot(why)
        old, self.since = self.since, []
        self.close()
        self.open(False)
        l = []
        for us, key, data in old:
            l += self.go(us, key, data)
        return l

    def close(self):
        self.ctx = None


class Line:
    """One TV's, for one stream after another."""

    def __init__(self, handler, say):
        self.h, self.say = handler, say
        self.who = handler.client_address[0]
        self.sock, self.r = handler.connection, handler.rfile
        self.q, self.waiting, self.cv = collections.deque(), 0, threading.Condition()
        self.over = False
        self.box, self.full, self.unseen = None, False, None
        self.w_lock = threading.Lock()

    # ---- What the TV sends (its request's own thread) ----

    def serve(self):
        self.sock.settimeout(600)  # (a channel paused sends nothing; a TV that's gone without a word is noticed by the rest)
        for name, v in (('SO_KEEPALIVE', 1), ('TCP_KEEPIDLE', 30), ('TCP_KEEPINTVL', 10), ('TCP_KEEPCNT', 3), ('TCP_NODELAY', 1)):
            try:
                self.sock.setsockopt(socket.SOL_SOCKET if name[0] == 'S' else socket.IPPROTO_TCP, getattr(socket, name), v)
            except (OSError, AttributeError):
                pass
        self.sock.sendall(b'HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: home-ahead\r\n\r\n')
        with lock:
            for l in [l for l in lines if l.who == self.who]:  # one a TV: the one before it is over
                l.stop()
            lines[:] = [l for l in lines if not l.over] + [self]
            told['lines'] += 1
        t = threading.Thread(target=self.work, daemon=True)
        t.start()
        try:
            while not self.over:
                kind, data = self.read()
                if kind == b'S':
                    self.put((kind, data), len(data))
                elif kind == b'F':
                    self.put((kind, json.loads(data)), 0)
                elif kind == b'U':
                    self.put((kind, struct.unpack('>q', data)[0]), 0)
                elif kind == b'C':
                    b = struct.unpack('>4h', data) if len(data) == 8 else None
                    self.box = b if b and b[2] > 0 and b[3] > 0 and b[2] * b[3] <= 1 << 20 else None
                elif kind == b'W':
                    self.full = data[:1] == b'\1'
        except (OSError, ValueError, struct.error):
            pass  # (gone, or not what it should be: the line ends)
        finally:
            self.stop()
            t.join(5)
            with lock:
                if self in lines:
                    lines.remove(self)

    def read(self):
        a = self.r.read(5)
        if len(a) < 5:
            raise OSError('gone')
        n = struct.unpack('>I', a[1:])[0]
        if n > MOST_PIECE:
            raise ValueError('too big')
        b = self.r.read(n) if n else b''
        if len(b) < n:
            raise OSError('gone')
        return a[:1], b

    def put(self, what, size):
        with self.cv:
            while self.waiting > ROOM and not self.over:
                self.cv.wait(1)
            self.q.append(what)
            self.waiting += size
            self.cv.notify_all()

    def stop(self):
        with self.cv:
            self.over = True
            self.cv.notify_all()
        try:
            self.sock.shutdown(2)
        except OSError:
            pass

    # ---- The decoder's own thread ----

    def give(self, kind, *parts):
        n = sum(len(p) for p in parts)
        with self.w_lock:
            self.sock.sendall(kind + struct.pack('>I', n) + b''.join(parts))

    def work(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)  # the picture AI and the rest come first
        except (OSError, AttributeError):
            pass
        why = None
        try:
            self.run()
        except OSError:
            pass
        except Exception as e:
            why = '%s: %s' % (type(e).__name__, str(e)[:120])
        if why and not self.over:
            told['note'] = why
            self.say('the look ahead for a TV ended (%s)' % why)
            try:
                self.give(b'X', json.dumps({'why': why}).encode())
            except OSError:
                pass
        self.stop()

    def run(self):
        d, fails = None, 0
        while True:
            with self.cv:
                while not self.q and not self.over:
                    self.cv.wait(5)
                if self.over:
                    return
                kind, a = self.q.popleft()
                if kind == b'S':
                    self.waiting -= len(a)
                    self.cv.notify_all()
            if kind == b'U':
                self.unseen = a
                continue
            if kind == b'F':
                if d:
                    d.close()
                d = Decoder(a)
                self.begin(a, d)
                continue
            if d is None or len(a) < 10:
                continue
            us, key = struct.unpack('>q', a[:8])[0], a[8] == 1
            if d.fed == 0 and not key:
                continue  # it starts at one whole in itself
            t0 = time.thread_time()
            was = d.hard
            try:
                l = d.feed(us, key, a[9:])
                fails = 0
            except av.error.FFmpegError:
                fails += 1  # (a slip in the stream: on with the next)
                if fails > 200:
                    raise
                continue
            for f in l:
                self.frame(f)
            if was != d.hard:
                self.begin_note(d)
            told['ms'] = told['ms'] * 0.99 + (time.thread_time() - t0) * 10
            told['late'] = self.waiting

    def begin(self, f, d):
        """A stream's beginning: nothing before it counts."""
        self.pic, self.bigw = [int(v) for v in f.get('pic') or (320, 180)], [int(v) for v in f.get('big') or (1920, 1080)]
        if not (16 <= self.pic[0] <= 640 and 9 <= self.pic[1] <= 360):
            raise ValueError('the size of the pictures')
        self.step, self.black = int(f.get('step') or 500_000), int(f.get('black') or 8)
        self.cut, self.spike, self.most = float(f.get('cut') or 28), float(f.get('spike') or 2), int(f.get('cuts') or 4)
        self.bt709 = not f.get('bt601')
        self.next = self.next_full = None
        self.before, self.change, self.cuts = None, 0.0, []
        self.black_from = self.black_to = None
        self.blacks = []
        self.begin_note(d)

    def begin_note(self, d):
        told['by'] = d.by()
        self.give(b'I', json.dumps({'by': d.by(), 'note': hard_bad.get(d.key, ('',))[0] if not d.hard else ''}).encode())

    def frame(self, f):
        """One decoded picture (LookAhead.frame): its brightness, whether it's a cut, and twice a second a picture."""
        t = f.pts
        if t is None or self.unseen is not None and t <= self.unseen:
            return
        told['pictures'] += 1
        p = Planes(f)
        grid, luma = p.grid()
        if self.before is not None:
            change = float(np.abs(grid - self.before).sum()) / 144
            if change >= self.cut and change >= self.change * self.spike:
                self.keep_cut(p, t, change)
            self.change = change
        self.before = grid
        if luma < self.black:
            if self.black_from is None:
                self.black_from = t
            self.black_to = t
        elif self.black_from is not None:
            self.blacks.append((self.black_from, self.black_to))
            self.black_from = None
        if self.next is not None and t < self.next:
            return
        w, h = self.pic
        a = p.small(w, h, self.bt709)
        n = number()
        keep(pics, n, a, PICS)
        out = [struct.pack('>qIH', t, n, len(self.blacks))]
        out += [struct.pack('>qq', *b) for b in self.blacks]
        out.append(struct.pack('>B', len(self.cuts)))
        for ct, change, px in self.cuts:
            out += [struct.pack('>qf', ct, change), px]
        self.blacks, self.cuts = [], []
        box = self.box
        if box:
            out += [struct.pack('>B4h', 1, *box), p.spot(box, *self.bigw, self.bt709).tobytes()]
        else:
            out.append(b'\0')
        out.append(a.tobytes())
        self.next = t + self.step if self.next is None or t - self.next > 4 * self.step else self.next + self.step
        if self.full and (self.next_full is None or t >= self.next_full or self.next_full - t > 4 * FULL_STEP):
            y, u, v = p.whole()
            m = number()
            keep(bigs, m, (y, u, v, self.bt709), BIGS)
            self.next_full = t + FULL_STEP
            self.give(b'B', struct.pack('>qIHH', t, m, y.shape[1], y.shape[0]))
        self.give(b'P', *out)

    def keep_cut(self, p, t, change):
        """A cut's picture for the next one; the weakest let go past the most."""
        if len(self.cuts) >= self.most:
            weakest = min(range(len(self.cuts)), key=lambda i: self.cuts[i][1])
            if self.cuts[weakest][1] >= change:
                return
            self.cuts.pop(weakest)
        self.cuts.append((t, change, p.small(*self.pic, self.bt709).tobytes()))


def serve(handler, say):
    """GET /ahead: the line, till it ends."""
    if av is None:
        return handler.reply(503, {'note': WHY_NOT})
    handler.close_connection = True
    Line(handler, say).serve()


def trial(w=1920, h=1080, fps=60, seconds=3):
    """How fast this Pi decodes a made-up channel, by its own decoder and by the processor (GET /ahead/try): the work it is
    for each second of it."""
    if av is None:
        return {'note': WHY_NOT}
    w, h, fps, seconds = max(320, min(1920, w)) & ~1, max(180, min(1088, h)) & ~1, max(1, min(60, fps)), max(1, min(6, seconds))
    c = av.CodecContext.create('libx264', 'w')
    c.width, c.height, c.pix_fmt, c.time_base, c.framerate = w, h, 'yuv420p', US, Fraction(fps, 1)
    c.gop_size, c.bit_rate = fps, 8_000_000
    c.options = {'preset': 'superfast', 'x264-params': 'bframes=2:b-pyramid=0:ref=3:repeat-headers=1'}
    c.open()
    r = np.random.default_rng(1)
    noise = r.integers(40, 200, (h // 8 + 64, w // 8 + 64), np.uint8).repeat(8, 0).repeat(8, 1)
    fresh = r.integers(0, 24, (h + 64, w + 64), np.uint8)  # (and some that's new in each: about a channel's Mbps)
    packs = []
    for i in range(fps * seconds):
        f = av.VideoFrame(w, h, 'yuv420p')
        k = i % 256
        for q, s in ((0, 1), (1, 2), (2, 2)):
            p = f.planes[q]
            a = np.zeros((p.height, p.line_size), np.uint8)
            if q == 0:
                j = i * 7 % 60
                a[:, :p.width] = noise[k:k + h, k:k + w][:p.height, :p.width] + fresh[j:j + h, 60 - j:60 - j + w][:p.height, :p.width]
            else:
                a[:, :p.width] = 128
            p.update(a.tobytes())
        f.pts, f.time_base = i * 1_000_000 // fps, US
        packs += [(p.pts, bool(p.is_keyframe), bytes(p)) for p in c.encode(f)]
    packs += [(p.pts, bool(p.is_keyframe), bytes(p)) for p in c.encode(None)]
    out = {'what': '%dx%d, %d a second, %d s, %.1f Mbps' % (w, h, fps, seconds, sum(len(p[2]) for p in packs) * 8 / seconds / 1e6)}
    fmt = {'codec': 'h264', 'w': w, 'h': h, 'fps': fps}
    for name, hard in (('own', True), ('processor', False)):
        if hard and not os.path.exists(HARD):
            out[name] = {'note': 'not here'}
            continue
        try:
            d = Decoder(fmt)
            if d.hard != hard:
                d.open(hard)
            d.since = None if not hard else []
            t0, c0 = time.time(), os.times()
            n, bad = 0, 0
            last = None
            for us, key, data in packs:
                for f in d.go(us, key, data):
                    n += 1
                    if last is not None and f.pts <= last:
                        bad += 1
                    last = f.pts
                    p = Planes(f)
                    p.grid()
                    if n % (fps // 2 or 1) == 0:
                        p.small(320, 180, True)
            c1 = os.times()
            out[name] = {'pictures': n, 'of': len(packs), 'seconds': round(time.time() - t0, 2),
                         'core': round((c1.user + c1.system - c0.user - c0.system) / seconds * 100), 'out_of_order': bad,
                         'stayed': d.hard == hard}
            d.close()
        except Exception as e:
            out[name] = {'note': '%s: %s' % (type(e).__name__, str(e)[:160])}
    return out
