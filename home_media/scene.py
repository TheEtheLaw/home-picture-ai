"""
Home media (1.3.1): where the scene after a film's credits starts, found as soon as the film is all in. Home tells it,
from the subtitles it reads, where a line of dialogue comes long after the one before it near the film's end (the
scene's first line) and where that one before it ended (the story's last); this looks at the film's own key frames
(from its index, as the picture previews do), going back from that first line about every 3 seconds, till the credits
show: the scene starts after the last of them (the key frames between looked at one by one). Home's skip lands 5
seconds before it, in the credits' last seconds, so nothing of the scene is missed.

What it looks for is Home's own look at the playing picture (Credits.look, SceneFinder on the TV): credits are mostly
dark with a little light, hardly colored, in thin lines across several rows (words); black is nearly all dark; anything
else is the scene's. A frame within the scene that looks like credits (a sign, a card) is passed over: the credits are
credits twice running (or credits, then black before them). Black counts as the scene's (it may open in the dark: early,
never late). Pictures as the previews' (tone-mapped from HDR), 384x216 with the film in the middle. A few dozen at
most, one at a time, below everything else on the Pi. Nothing of a link in it or in the log.
"""
import bisect
import json
import os
import re
import subprocess
import threading
import time

import previews

W, H = 384, 216
CREDITS, DARK, SCENE = 0, 1, 2
NAMES = {CREDITS: 'credits', DARK: 'black', SCENE: 'the scene'}
STEP = 3.0          # looked at about this far apart (seconds)
BACK = 150.0        # at most this far back from the first line
ON = 40.0           # or this far on from it (the first line still on the credits)
MOST_LOOKS = 60     # pictures, at most, for one first line
DARK_LUM, LIGHT, LIGHT_LOW = 48, 150, 90
TIMEOUT = 40        # one picture's ffmpeg is stopped after this long
NICE = 15


# ---- What a picture is (Credits.look) ----

def look(rgb, w=W, h=H):
    """(dark %, light per mille, colored %, text rows, credits?) of an RGB picture (3 bytes a pixel)."""
    n = w * h
    if len(rgb) < n * 3:
        return 0, 0, 0, 0, False
    lum = bytearray(n)
    hist = [0] * 256
    for i in range(n):
        o = i * 3
        v = (54 * rgb[o] + 183 * rgb[o + 1] + 19 * rgb[o + 2]) >> 8
        lum[i] = v
        hist[v] += 1
    top, seen = 255, 0
    while top > 0:
        seen += hist[top]
        if seen * 10000 >= 5 * n:
            break
        top -= 1
    cut = min(LIGHT, max(LIGHT_LOW, top // 2 + 30))
    if top < LIGHT_LOW:
        cut = 256  # nothing light in it
    dark = light = colored = in_text = rows = 0
    for y in range(h):
        changes = row_light = 0
        was = False
        base = y * w
        for x in range(w):
            v = lum[base + x]
            on = v >= cut
            if v < DARK_LUM:
                dark += 1
            if on:
                light += 1
                row_light += 1
                o = (base + x) * 3
                r, g, b = rgb[o], rgb[o + 1], rgb[o + 2]
                mx = max(r, g, b)
                if mx > 0 and (mx - min(r, g, b)) * 100 // mx > 35:
                    colored += 1
            if x > 0 and on != was:
                changes += 1
            was = on
        if changes >= 6:
            if y < h * 3 // 4:
                rows += 1
            in_text += row_light
    some_light = light * 1000 >= 2 * n and light * 100 <= 20 * n
    credits = dark * 100 >= 75 * n and some_light and colored * 100 < 30 * light and rows >= 3 and in_text * 2 >= light
    return dark * 100 // n, int(round(light * 1000.0 / n)), (colored * 100 // light if light else 0), rows, credits


def kind(rgb):
    d, lp, _, _, credits = look(rgb)
    if credits:
        return CREDITS
    if d >= 97 and lp < 2:
        return DARK
    return SCENE


# ---- Where the scene starts (SceneFinder) ----

class Found:
    def __init__(self):
        self.credits = -1.0   # the credits' last key frame before the scene (seconds)
        self.scene = -1.0     # the scene's first key frame after them
        self.looks = 0
        self.why = ''

    def found(self):
        return self.credits >= 0 and self.scene > self.credits


def find(frames, line, floor):
    """Where the scene with its first line at {@code line} starts (seconds), nothing before {@code floor} looked at.
    {@code frames}: key_before(t), key_after(t) (a key frame's time, or None), picture(t) (RGB bytes, or None), stop()."""
    r = Found()
    floor = max(floor, line - BACK)

    def seen(t):
        if r.looks >= MOST_LOOKS:
            return None
        r.looks += 1
        p = frames.picture(t)
        return None if p is None else kind(p)

    k = frames.key_before(line)
    if k is None:
        r.why = 'its index has no key frame before the first line'
        return r
    kk = seen(k)
    if kk is None:
        r.why = "its pictures couldn't be had"
        return r
    if kk == CREDITS:
        return _onward(frames, k, line, r, seen)
    after = k
    while True:
        if frames.stop():
            r.why = 'it took too long (%d looked at)' % r.looks
            return r
        c = frames.key_before(after - STEP)
        if c is None or c < floor:
            r.why = 'no credits in the %d s before its first line' % round(line - max(floor, c if c is not None else floor))
            return r
        ck = seen(c)
        if ck is None:
            r.why = ('no credits in %d pictures' % MOST_LOOKS) if r.looks >= MOST_LOOKS else "a picture couldn't be had"
            return r
        if ck != CREDITS:
            after = c
            continue
        b = frames.key_before(c - STEP)
        bk = seen(b) if b is not None and b >= floor else CREDITS
        if bk is None:
            r.why = "a picture couldn't be had"
            return r
        if bk == SCENE:  # a card within the scene: passed over
            after = b
            continue
        return _pinned(frames, c, after, r, seen)


def _onward(frames, c, line, r, seen):
    while True:
        if frames.stop():
            r.why = 'it took too long (%d looked at)' % r.looks
            return r
        n = frames.key_after(c + STEP)
        if n is None or n > line + ON:
            r.why = 'credits at its first line and %d s on' % ON
            return r
        nk = seen(n)
        if nk is None:
            r.why = "a picture couldn't be had"
            return r
        if nk == CREDITS:
            c = n
            continue
        return _pinned(frames, c, n, r, seen)


def _pinned(frames, c, s, r, seen):
    while not frames.stop():
        m = frames.key_before(s - 0.001)
        if m is None or m <= c:
            break
        mk = seen(m)
        if mk is None:
            break
        if mk == CREDITS:
            c = m
        else:
            s = m
    r.credits, r.scene = c, s
    return r


# ---- A file's frames: its index's key frames, ffmpeg's pictures of them ----

class Frames:
    def __init__(self, data, info, times, budget=240):
        self.data = data
        self.info = info
        self.times = times      # its key frames' times (seconds), in order
        self.until = time.time() + budget
        self.cancel = False
        self.took = 0.0
        self.pictures = 0
        self.last = ''
        w, h = info['w'], info['h']
        if h > H:  # taller than 16:9 (4:3): as tall as it can be
            w, h = int(round(W * H / float(h))) // 2 * 2, H
        self.pw, self.ph = w, h

    def key_before(self, t):
        i = bisect.bisect_right(self.times, t + 1e-6) - 1
        return self.times[i] if i >= 0 else None

    def key_after(self, t):
        i = bisect.bisect_left(self.times, t - 1e-6)
        return self.times[i] if i < len(self.times) else None

    def stop(self):
        return self.cancel or time.time() > self.until

    def picture(self, t):
        """The key frame at {@code t}: W x H RGB, the film in the middle (None if it didn't come out)."""
        if self.stop():
            return None
        # The key frame at t itself: ffmpeg's seek lands a little before (a key frame back, with B-frames), so the
        # pictures before t are passed over (only key frames are decoded).
        vf = 'select=gte(t\\,%.3f),' % (t - 0.02) + previews.chain(dict(self.info, w=self.pw, h=self.ph)).replace(',format=yuvj420p', ',format=rgb24')
        cmd = ['nice', '-n', str(NICE), 'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'info', '-threads', '2',
               '-copyts', '-ss', '%.3f' % t, '-noaccurate_seek', '-skip_frame', 'nokey', '-i', self.data,
               '-map', '0:v:0', '-frames:v', '1', '-an', '-sn', '-dn', '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            self.last = 'it took over %d s' % TIMEOUT
            return None
        except FileNotFoundError:
            self.last = 'no ffmpeg'
            return None
        finally:
            self.took += time.time() - t0
        err = p.stderr.decode('utf-8', 'replace')
        if p.returncode != 0 and self.info.get('hdr') and previews.ZSCALE[0] and re.search(r"No such filter: '(zscale|tonemap)'", err):
            previews.ZSCALE[0] = False  # this ffmpeg can't tone-map: as they are, from now on
            return self.picture(t)
        size = self.pw * self.ph * 3
        if p.returncode != 0 or len(p.stdout) < size:
            self.last = 'no picture came out'
            return None
        m = previews.PTS.search(err)
        if not m or not t - 0.05 <= float(m.group(1)) <= t + 0.05:
            self.last = 'a picture from somewhere else'
            return None
        self.pictures += 1
        out = bytearray(W * H * 3)
        x0, y0 = (W - self.pw) // 2, (H - self.ph) // 2
        src = p.stdout
        for y in range(self.ph):
            a = (y0 + y) * W * 3 + x0 * 3
            out[a:a + self.pw * 3] = src[y * self.pw * 3:(y + 1) * self.pw * 3]
        return bytes(out)


# ---- The finder: Home's asks, kept, looked at once each file is all in ----

def clock(s, tenths=False):
    t = max(0.0, s)
    i = int(t)
    c = '%d:%02d:%02d' % (i // 3600, i % 3600 // 60, i % 60) if i >= 3600 else '%d:%02d' % (i // 60, i % 60)
    return c + ('.%d' % int((t - i) * 10) if tenths else '')


class Finder:
    """Home's asks (a file's first lines), each looked at once its file is all in; what was found kept beside it."""

    def __init__(self, say, items, items_lock, maker, folder):
        self.say = say
        self.items = items
        self.items_lock = items_lock
        self.maker = maker
        self.folder = folder
        self.asks = {}            # id: {'lines': [[line_ms, floor_ms]], 'found': {line_ms: {...}}, 'state': ...}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.thread = None
        self.busy = None          # the Frames being looked at (let go of when its file goes)
        self.resumed = False
        self.unread = {}          # id: (ffprobe's tries that couldn't read it, the last one's time)
        self.tv_files = lambda: set()  # (1.3.3) the ids of the files TVs are playing (set by the server)

    def path(self, iid):
        # Not ".json": the app's clean-up takes a ".json" with no file of its own for a leftover.
        return os.path.join(self.folder, iid + '.scene')

    def load(self, iid):
        try:
            with open(self.path(iid)) as f:
                m = json.load(f)
            if isinstance(m, dict) and isinstance(m.get('lines'), list):
                return m
        except Exception:
            pass
        return None

    def save(self, iid, a):
        try:
            tmp = self.path(iid) + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(a, f)
            os.replace(tmp, self.path(iid))
        except Exception:
            pass

    def ask(self, it, lines):
        """Home's ask for {@code it}: its first lines (ms) and the story's last before each. Kept; answered once found."""
        clean = []
        for x in lines[:4]:
            try:
                line, floor = int(x[0]), int(x[1])
            except Exception:
                continue
            if 0 < line < 86400000 and 0 <= floor < line:
                clean.append([line, floor])
        if not clean:
            return None
        with self.lock:
            a = self.asks.get(it.id) or self.load(it.id) or {'lines': [], 'found': {}}
            new = []
            for x in clean:  # (a line within 3 s of one asked already is the same line)
                if not any(abs(x[0] - y[0]) <= 3000 for y in a['lines'] + new):
                    new.append(x)
            a['lines'] = (a['lines'] + new)[-6:]
            a.setdefault('found', {})
            self.asks[it.id] = a
        if new:
            self.save(it.id, a)
            self.say('%s: the scene after the credits: asked (its first line at %s); looked for %s' % (
                it.name, ', '.join(clock(x[0] / 1000.0) for x in new), 'now' if it.complete() else 'once it\'s all in'))
        self.start()
        self.wake.set()
        return self.answer(it)

    def answer(self, it):
        """What Home is told (GET /scene/<id>): where it stands, and what was found for each first line."""
        with self.lock:
            a = self.asks.get(it.id) or self.load(it.id)
            if a:
                self.asks[it.id] = a
        if not a:
            return {'state': 'not asked', 'found': []}
        found = [dict(v, line=int(k)) for k, v in a.get('found', {}).items()]
        left = [x for x in a['lines'] if str(x[0]) not in a.get('found', {})]
        if left:
            self.start()
        state = 'done' if not left else ('looking' if it.complete() else 'waiting for all of it')
        return {'state': state, 'found': found}

    def poke(self):
        """A file is all in: looked for now (not at the next round)."""
        if self.asks:
            self.start()
            self.wake.set()

    def resume(self):
        """Asks from before the app started again: looked for as before; a file's that isn't on the drive any more, let go."""
        if self.resumed:
            return
        try:
            names = [n for n in os.listdir(self.folder) if n.endswith('.scene')]
        except OSError:
            return
        self.resumed = True
        left = 0
        for n in names:
            iid = n[:-len('.scene')]
            with self.items_lock:
                it = self.items.get(iid)
            if it is None:
                if not os.path.exists(os.path.join(self.folder, iid + '.json')):
                    try:
                        os.remove(os.path.join(self.folder, n))
                    except OSError:
                        pass
                continue
            a = self.load(iid)
            if not a:
                continue
            with self.lock:
                self.asks.setdefault(iid, a)
            if any(str(x[0]) not in a.get('found', {}) for x in a['lines']):
                left += 1
        if left:
            self.say('the scene after the credits: %d asked before the app started again, looked for' % left)
            self.start()
            self.wake.set()

    def dropped(self, it):
        with self.lock:
            self.asks.pop(it.id, None)
            self.unread.pop(it.id, None)
        b = self.busy
        if b is not None and b.data == it.data():
            b.cancel = True
        try:
            os.remove(self.path(it.id))
        except OSError:
            pass

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self.run, name='scene', daemon=True)
            self.thread.start()

    def run(self):
        while True:
            job = None
            try:
                job = self.pick()
            except Exception as e:
                self.say('the scene after the credits: looking for the next ask failed (%s)' % type(e).__name__)
            if job is None:
                self.wake.wait(30)
                self.wake.clear()
                continue
            it, p, line, floor = job
            try:
                self.look(it, p, line, floor)
            except Exception as e:
                self.done(it, line, {'why': 'the look failed (%s)' % type(e).__name__})
            time.sleep(1)

    def pick(self):
        """The next first line to look for: of a file that's all in, its length and index known (as the previews')."""
        with self.lock:
            asks = list(self.asks.items())
        busy = self.tv_files()
        for iid, a in asks:
            left = [x for x in a['lines'] if str(x[0]) not in a.get('found', {})]
            if not left:
                continue
            if busy and iid not in busy:
                continue  # (1.3.3) a TV is playing another file: this one waits (the drive is the TV's)
            with self.items_lock:
                it = self.items.get(iid)
            if it is None or it.gone or not it.complete():
                continue
            p = self.maker.of(it)
            fd = None
            try:
                fd, read = previews._reader(it)
                if not p.ready_to_make(read):
                    why = p.why
                    if not why and not p.info and p.probed_at:
                        # All in, and ffprobe can't tell its length and shape: twice (20 s apart at least), not a film.
                        n, at = self.unread.get(iid, (0, 0))
                        if p.probed_at != at:
                            n, at = n + 1, p.probed_at
                            self.unread[iid] = (n, at)
                        if n >= 2:
                            why = 'ffprobe can\'t tell its length and shape'
                    if why:
                        for x in left:
                            self.done(it, x[0], {'why': 'its pictures can\'t be read (%s)' % why})
                        self.say('%s: where the scene after the credits starts can\'t be looked for: its pictures can\'t be read (%s)' % (it.name, why))
                    continue
            finally:
                if fd is not None:
                    os.close(fd)
            return it, p, left[0][0], left[0][1]
        return None

    def look(self, it, p, line_ms, floor_ms):
        times = list(p.index_times)
        if not times:
            times = keys_by_ffprobe(it.data(), floor_ms / 1000.0 - 10, line_ms / 1000.0 + ON + 5)
        if not times:
            return self.done(it, line_ms, {'why': 'no key frames found near it'})
        fr = Frames(it.data(), p.info, times)
        self.busy = fr
        t0 = time.time()
        try:
            r = find(fr, line_ms / 1000.0, floor_ms / 1000.0)
        finally:
            self.busy = None
        secs = time.time() - t0
        if r.found():
            self.done(it, line_ms, {'credits': int(round(r.credits * 1000)), 'scene': int(round(r.scene * 1000)), 'looks': r.looks,
                                    'secs': round(secs, 1)})
            self.say('%s: the scene after the credits starts at %s (the credits\' last at %s, its first line at %s): %d '
                     'pictures in %.0f s' % (it.name, clock(r.scene, True), clock(r.credits, True), clock(line_ms / 1000.0), fr.pictures, secs))
        else:
            why = r.why + (' (ffmpeg: %s)' % fr.last if fr.last and 'picture' in r.why else '')
            self.done(it, line_ms, {'why': why, 'looks': r.looks, 'secs': round(secs, 1)})
            self.say('%s: where the scene after the credits starts (its first line at %s) wasn\'t found: %s' % (
                it.name, clock(line_ms / 1000.0), why))

    def done(self, it, line_ms, result):
        with self.lock:
            a = self.asks.get(it.id)
            if a is None:
                return
            a.setdefault('found', {})[str(line_ms)] = result
        self.save(it.id, a)


def keys_by_ffprobe(data, a, b):
    """A file with no index (as the previews' read it): its key frames between {@code a} and {@code b} seconds, from
    its packets' marks (read, not decoded)."""
    cmd = ['nice', '-n', str(NICE), 'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals',
           '%.3f%%%.3f' % (max(0.0, a), b), '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', data]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=120)
    except Exception:
        return []
    out = []
    for ln in p.stdout.decode('utf-8', 'replace').splitlines():
        parts = ln.split(',')
        if len(parts) >= 2 and 'K' in parts[1]:
            try:
                out.append(float(parts[0]))
            except ValueError:
                pass
    return sorted(set(out))
