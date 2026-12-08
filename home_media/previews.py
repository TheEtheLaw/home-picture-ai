"""
Home media (1.1.0): the picture previews of what the TVs play, for Home's player to show while he skips (as Plex and
Jellyfin make theirs, from the file itself). A picture every 10 seconds of the film, 384 wide (its height by the film's
shape), each from the key frame at or just before its moment (ffmpeg); HDR ones tone-mapped, so they look as they do on
the TV. Made from the app's own copy, one at a time and gently (what the TVs play comes first): around where a TV looks
first (where it plays, or where he skips to), then on to the end, then back to the start, each once its part of the
file is in. Where each moment sits in the file comes from the file's own index (a Matroska file's cues, an MP4's sample
tables), read only once those parts are in; a file of another kind gets its pictures once it's all in. Kept beside the
file (<id>.prev/) and gone with it. Nothing about a link goes into them or into the log.
"""
import base64
import bisect
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import threading
import time

EVERY = 10                 # a picture every 10 seconds of the film
WIDTH = 384                # the pictures' width (Home's preview card); their height by the film's shape
NEAR = 18                  # 3 minutes either side of where a TV looks, made first
TRIES = 3                  # a picture that didn't come out is tried again this many times in all
TIMEOUT = 30               # one picture's ffmpeg is stopped after this long
GIVE_UP = 12               # (1.2.2) a file that's all in and gave none of its first this many: no pictures from it
PROTECTED = "it's copy-protected by DRM"  # (1.2.2) what a TV is told of a file whose pictures can't be read
SPAN_MIN = 1 << 20         # a key frame's part of the file: from its place to the next key frame's,
SPAN_MAX = 64 << 20        # at least this much and at most this much
HEAD = 64 << 10            # the first look at a file's start
NICE = 15                  # ffmpeg runs below everything else on the Pi
VERSION = 1                # the pictures' own version (made again if it changes)

CHUNK = 1 << 20            # as the app keeps track of what's in (server.CHUNK)


class NotIn(Exception):
    """A part of the file that isn't in yet."""


def _reader(it):
    """Reads from the app's copy of {@code it}, only from parts that are in (NotIn otherwise)."""
    fd = os.open(it.data(), os.O_RDONLY)

    def read(off, n):
        if off < 0 or n <= 0 or off + n > it.size:
            raise NotIn()
        c0, c1 = off // CHUNK, (off + n - 1) // CHUNK
        done = it.done
        for c in range(c0, c1 + 1):
            if c >= len(done) or not done[c]:
                raise NotIn()
        b = os.pread(fd, n, off)
        if len(b) != n:
            raise NotIn()
        return b

    return fd, read


# ---- The file's index: where its key frames are (seconds, byte offset) ----

def _vint(b, i, keep_marker):
    """A Matroska number at b[i]: (value, length). Its first byte says its length."""
    first = b[i]
    mask, n = 0x80, 1
    while n <= 8 and not first & mask:
        mask >>= 1
        n += 1
    if n > 8:
        raise ValueError('not a Matroska number')
    v = first if keep_marker else first & (mask - 1)
    for k in range(1, n):
        v = (v << 8) | b[i + k]
    if not keep_marker and v == (1 << (7 * n)) - 1:
        v = -1  # unknown size
    return v, n


def _element(read, off, end):
    """The Matroska element at {@code off}: (id, data start, data size; -1: unknown)."""
    h = read(off, min(12, end - off))
    eid, n1 = _vint(h, 0, True)
    size, n2 = _vint(h, n1, False)
    return eid, off + n1 + n2, size


def _uint(b):
    v = 0
    for x in b:
        v = (v << 8) | x
    return v


def _children(read, start, size):
    """A Matroska element's children (id, data start, size), read from its data."""
    data = read(start, size)
    out, i = [], 0
    while i < len(data):
        eid, n1 = _vint(data, i, True)
        sz, n2 = _vint(data, i + n1, False)
        if sz < 0:
            break
        out.append((eid, start + i + n1 + n2, sz, data[i + n1 + n2:i + n1 + n2 + sz]))
        i += n1 + n2 + sz
    return out


def mkv_index(read, size):
    """A Matroska (MKV, WebM) file's key frames from its cues: [(seconds, byte offset of its cluster)], the video
    track's only; None if it isn't one or has no cues. NotIn if a part it needs isn't in yet."""
    head = read(0, min(HEAD, size))
    if head[:4] != b'\x1a\x45\xdf\xa3':
        return None
    eid, d, sz = _element(read, 0, size)
    off = d + sz
    eid, seg, seg_size = _element(read, off, size)
    if eid != 0x18538067:
        return None
    seg_end = size if seg_size < 0 else min(size, seg + seg_size)
    scale, video, cues_at = 1000000, None, None
    off = seg
    while off < seg_end:
        eid, d, sz = _element(read, off, seg_end)
        if sz < 0:
            break
        if eid == 0x114D9B74:  # SeekHead: where the cues are
            for cid, cd, csz, cb in _children(read, d, sz):
                if cid != 0x4DBB:
                    continue
                sid, pos = None, None
                for gid, gd, gsz, gb in _children(read, cd, csz):
                    if gid == 0x53AB:
                        sid = _uint(gb)
                    elif gid == 0x53AC:
                        pos = _uint(gb)
                if sid == 0x1C53BB6B and pos is not None:
                    cues_at = seg + pos
        elif eid == 0x1549A966:  # Info: its time scale
            for cid, cd, csz, cb in _children(read, d, sz):
                if cid == 0x2AD7B1:
                    scale = _uint(cb) or 1000000
        elif eid == 0x1654AE6B:  # Tracks: the video track's number
            for cid, cd, csz, cb in _children(read, d, sz):
                if cid != 0xAE:
                    continue
                num, kind = None, None
                for gid, gd, gsz, gb in _children(read, cd, csz):
                    if gid == 0xD7:
                        num = _uint(gb)
                    elif gid == 0x83:
                        kind = _uint(gb)
                if kind == 1 and video is None:
                    video = num
        elif eid == 0x1C53BB6B:  # the cues before the clusters
            cues_at = off
        elif eid == 0x1F43B675:  # the first cluster: what's after it is read through the seek head
            break
        off = d + sz
    if cues_at is None or video is None:
        return None
    eid, d, sz = _element(read, cues_at, size)
    if eid != 0x1C53BB6B or sz < 0:
        return None
    out = []
    for cid, cd, csz, cb in _children(read, d, sz):
        if cid != 0xBB:
            continue
        t, pos = None, None
        for gid, gd, gsz, gb in _children(read, cd, csz):
            if gid == 0xB3:
                t = _uint(gb)
            elif gid == 0xB7:
                track, cpos = None, None
                for hid, hd, hsz, hb in _children(read, gd, gsz):
                    if hid == 0xF7:
                        track = _uint(hb)
                    elif hid == 0xF1:
                        cpos = _uint(hb)
                if track == video and cpos is not None and pos is None:
                    pos = seg + cpos
        if t is not None and pos is not None:
            out.append((t * scale / 1e9, pos))
    out.sort()
    return out or None


def _boxes(b, start=0, end=None):
    """An MP4 box's children: (type, data start, data end), within b."""
    end = len(b) if end is None else end
    i, out = start, []
    while i + 8 <= end:
        sz = struct.unpack('>I', b[i:i + 4])[0]
        kind = b[i + 4:i + 8]
        hd = 8
        if sz == 1:
            sz = struct.unpack('>Q', b[i + 8:i + 16])[0]
            hd = 16
        elif sz == 0:
            sz = end - i
        if sz < hd or i + sz > end:
            break
        out.append((kind, i + hd, i + sz))
        i += sz
    return out


def mp4_index(read, size):
    """An MP4 (or MOV) file's key frames from its sample tables: [(seconds, byte offset)], its video track's; None if
    it isn't one, is a fragmented one, or has no video. NotIn if a part it needs isn't in yet."""
    off, moov = 0, None
    head = read(0, min(16, size))
    if head[4:8] not in (b'ftyp', b'moov', b'free', b'wide', b'mdat', b'skip', b'pnot'):
        return None
    while off + 8 <= size:
        h = read(off, min(16, size - off))
        sz = struct.unpack('>I', h[:4])[0]
        kind = h[4:8]
        if sz == 1:
            sz = struct.unpack('>Q', h[8:16])[0]
        elif sz == 0:
            sz = size - off
        if sz < 8:
            return None
        if kind == b'moov':
            moov = (off, sz)
            break
        if kind == b'moof':
            return None
        off += sz
    if moov is None:
        return None
    b = read(moov[0], moov[1])
    for kind, s, e in _boxes(b, 8, len(b)):
        if kind != b'trak':
            continue
        mdia = next(((s2, e2) for k2, s2, e2 in _boxes(b, s, e) if k2 == b'mdia'), None)
        if mdia is None:
            continue
        parts = {k2: (s2, e2) for k2, s2, e2 in _boxes(b, mdia[0], mdia[1])}
        hdlr = parts.get(b'hdlr')
        if hdlr is None or b[hdlr[0] + 8:hdlr[0] + 12] != b'vide':
            continue
        mdhd = parts.get(b'mdhd')
        if mdhd is None:
            continue
        ver = b[mdhd[0]]
        timescale = struct.unpack('>I', b[mdhd[0] + (20 if ver == 1 else 12):][:4])[0] or 1
        minf = parts.get(b'minf')
        stbl = None
        if minf:
            stbl = next(((s3, e3) for k3, s3, e3 in _boxes(b, minf[0], minf[1]) if k3 == b'stbl'), None)
        if stbl is None:
            continue
        t = {k4: (s4, e4) for k4, s4, e4 in _boxes(b, stbl[0], stbl[1])}

        def table(name, width):
            if name not in t:
                return None
            s5 = t[name][0]
            n = struct.unpack('>I', b[s5 + 4:s5 + 8])[0]
            return [struct.unpack('>' + 'I' * width, b[s5 + 8 + i * 4 * width:s5 + 8 + (i + 1) * 4 * width]) for i in range(n)]

        stts = table(b'stts', 2) or []
        stss = table(b'stss', 1)
        stsc = table(b'stsc', 3) or []
        if b'stco' in t:
            offs = [x[0] for x in table(b'stco', 1)]
        elif b'co64' in t:
            s5 = t[b'co64'][0]
            n = struct.unpack('>I', b[s5 + 4:s5 + 8])[0]
            offs = [struct.unpack('>Q', b[s5 + 8 + i * 8:s5 + 16 + i * 8])[0] for i in range(n)]
        else:
            continue
        s5 = t[b'stsz'][0] if b'stsz' in t else None
        if s5 is None:
            continue
        fixed, count = struct.unpack('>II', b[s5 + 4:s5 + 12])
        sizes = None if fixed else struct.unpack('>' + 'I' * count, b[s5 + 12:s5 + 12 + 4 * count])
        sync = None if stss is None else set(x[0] for x in stss)
        # Each sample's time (stts) and place (stsc, stco, stsz), its key frames kept.
        out, sample, dts = [], 1, 0
        times = []
        for n, delta in stts:
            for _ in range(n):
                times.append(dts)
                dts += delta
        runs = list(stsc) + [(len(offs) + 1, 0, 0)]
        for r in range(len(runs) - 1):
            first, per, _desc = runs[r]
            for chunk in range(first, runs[r + 1][0]):
                if chunk - 1 >= len(offs):
                    break
                pos = offs[chunk - 1]
                for _ in range(per):
                    if sample > count:
                        break
                    sz = fixed or sizes[sample - 1]
                    if (sync is None or sample in sync) and sample - 1 < len(times):
                        out.append((times[sample - 1] / timescale, pos))
                    pos += sz
                    sample += 1
        out.sort()
        return out or None
    return None


def protected(path, read, size):
    """(1.2.2) A copy-protected file (DRM): a Matroska or WebM one whose track has its key (ffprobe's enc_key_id), or an
    MP4 whose track is protected (mp4_protected). NotIn: a part it needs isn't in yet."""
    try:
        p = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream_tags=enc_key_id',
                            '-of', 'json', path], capture_output=True, timeout=60)
        o = json.loads(p.stdout.decode('utf-8', 'replace') or '{}')
        for st in o.get('streams') or []:
            if (st.get('tags') or {}).get('enc_key_id'):
                return True
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return mp4_protected(read, size)


def mp4_protected(read, size):
    """(1.2.2) An MP4 whose track is copy-protected (Common Encryption: its sample entry is 'encv' or 'enca', the kind
    under it in its 'sinf'). False for anything else, or one whose 'moov' isn't before its media. NotIn: not in yet."""
    if size < 16:
        return False
    head = read(0, 16)
    if head[4:8] not in (b'ftyp', b'moov', b'free', b'wide', b'skip', b'pnot'):
        return False
    off, moov = 0, None
    while off + 8 <= size:
        h = read(off, min(16, size - off))
        sz = struct.unpack('>I', h[:4])[0]
        kind = h[4:8]
        if sz == 1:
            sz = struct.unpack('>Q', h[8:16])[0]
        elif sz == 0:
            sz = size - off
        if sz < 8:
            return False
        if kind == b'moov':
            moov = (off, sz)
            break
        if kind in (b'moof', b'mdat'):
            return False
        off += sz
    if moov is None or moov[1] > (64 << 20):
        return False
    b = read(moov[0], moov[1])
    for kind, s, e in _boxes(b, 8, len(b)):
        if kind != b'trak':
            continue
        for k2, s2, e2 in _boxes(b, s, e):
            if k2 != b'mdia':
                continue
            for k3, s3, e3 in _boxes(b, s2, e2):
                if k3 != b'minf':
                    continue
                for k4, s4, e4 in _boxes(b, s3, e3):
                    if k4 != b'stbl':
                        continue
                    for k5, s5, e5 in _boxes(b, s4, e4):
                        # stsd: its version and flags, its count, then its entries (each a box)
                        if k5 == b'stsd' and any(k6 in (b'encv', b'enca') for k6, _, _ in _boxes(b, s5 + 8, e5)):
                            return True
    return False


# ---- One file's pictures ----

class Previews:
    """One file's picture previews: which are made, where its key frames are, and where a TV looks."""

    def __init__(self, it, say):
        self.it = it
        self.say = say
        self.dir = it.data()[:-len('.data')] + '.prev'
        self.lock = threading.Lock()
        self.info = None          # duration, w, h, hdr ('' | 'pq' | 'hlg'), count
        self.why = ''             # why it can't have pictures (said once)
        self.index = None         # [(seconds, byte offset)] of its key frames; [] for none (all of it first)
        self.index_times = []
        self.ready = bytearray()
        self.tries = bytearray()
        self.near = 0
        self.near_ms = None       # where a TV looked before its length was known
        self.asked = 0.0          # when a TV last showed interest (playing it, or asking for its pictures)
        self.probed_at = 0.0      # ffprobe's last look (again 20 s on at most, while its start isn't readable)
        self.made = 0
        self.said = -1
        self.took = 0.0           # all the pictures' time, for the log
        self.misses = 0           # the ones that didn't come out
        self.last_took = 0.0      # the last one's time, when it wasn't near where a TV looks (a rest after it)
        self.plain = False        # (1.2.1) its key frames come out only decoded with what follows them (take)
        self.checked = False      # (1.2.2) looked at for copy protection since the app started
        self.load()

    def meta_path(self):
        return os.path.join(self.dir, 'info.json')

    def load(self):
        try:
            with open(self.meta_path()) as f:
                m = json.load(f)
            if m.get('v') != VERSION:
                return
            self.info = m.get('info')
            if self.info:
                n = int(self.info['count'])
                self.ready = bytearray(n)
                self.tries = bytearray(n)
                for name in os.listdir(self.dir):
                    mm = re.match(r'^(\d+)\.jpg$', name)
                    if mm and int(mm.group(1)) < n:
                        self.ready[int(mm.group(1))] = 1
                self.made = sum(self.ready)
        except Exception:
            pass

    def save(self):
        try:
            os.makedirs(self.dir, exist_ok=True)
            tmp = self.meta_path() + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'v': VERSION, 'info': self.info}, f)
            os.replace(tmp, self.meta_path())
        except Exception:
            pass

    def looked(self, near_ms=None):
        """A TV plays it or asks for its pictures (near where, if said): its pictures come first, from there."""
        self.asked = time.time()
        if near_ms is not None:
            self.near_ms = near_ms
            if self.info:
                self.near = max(0, min(self.info['count'] - 1, int(near_ms // 1000 // EVERY)))

    def state(self):
        if self.why:
            return 'not for this file: ' + self.why
        if not self.info:
            return 'waiting for the start of the file'
        if self.made >= self.info['count']:
            return 'all made'
        return 'making'

    def answer(self):
        """What Home is told (GET /previews/<id>): the pictures' size and spacing, and which are made."""
        with self.lock:
            info = self.info
            if not info:
                return {'every': EVERY * 1000, 'w': 0, 'h': 0, 'count': 0, 'made': 0, 'ready': '', 'state': self.state()}
            bits = bytearray((info['count'] + 7) // 8)
            for i, v in enumerate(self.ready):
                if v:
                    bits[i >> 3] |= 1 << (i & 7)
            return {'every': EVERY * 1000, 'w': info['w'], 'h': info['h'], 'count': info['count'], 'made': self.made,
                    'ready': base64.b64encode(bytes(bits)).decode(), 'state': self.state()}

    def picture(self, n):
        """Picture {@code n}'s bytes, if it's made."""
        if n < 0 or n >= len(self.ready) or not self.ready[n]:
            return None
        try:
            with open(os.path.join(self.dir, '%d.jpg' % n), 'rb') as f:
                return f.read()
        except Exception:
            return None

    def drop(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    # -- getting ready: its kind, length and shape; its key frames --

    def ready_to_make(self, read):
        """Its length and shape (ffprobe) and its index, once the parts they're in are in. False: not yet."""
        it = self.it
        if self.why:
            return False
        if not self.checked:
            # (1.2.2) Copy-protected? Looked for once each time the app starts, also of a file whose length and shape
            # were known before (its start is what tells).
            try:
                read(0, min(HEAD, it.size))
                locked = protected(it.data(), read, it.size)
            except NotIn:
                return False
            self.checked = True
            if locked:
                self.why = PROTECTED
                self.say('%s: no picture previews (%s)' % (it.name, PROTECTED))
                return False
        if not self.info:
            try:
                read(0, min(HEAD, it.size))  # its start is in (what ffprobe reads)
            except NotIn:
                return False
            if time.time() - self.probed_at < 20:
                return False
            self.probed_at = time.time()
            info, why = probe(it.data())
            if why:
                self.why = why
                self.say('%s: no picture previews (%s)' % (it.name, why))
                return False
            if not info:
                return False  # not readable yet: looked at again later
            with self.lock:
                self.info = info
                self.ready = bytearray(info['count'])
                self.tries = bytearray(info['count'])
                self.made = 0
                if self.near_ms is not None:
                    self.near = max(0, min(info['count'] - 1, int(self.near_ms // 1000 // EVERY)))
            self.save()
            self.say('%s: picture previews: %d to make (%s%s, %dx%d each)' % (
                it.name, info['count'], info['kind'], ', tone-mapped from HDR' if info['hdr'] else '', info['w'], info['h']))
        if self.index is None:
            try:
                idx = mkv_index(read, it.size)
                if idx is None:
                    idx = mp4_index(read, it.size)
            except NotIn:
                return False
            except Exception:
                idx = None
            self.index = idx or []
            self.index_times = [t for t, _ in self.index]
            if not self.index:
                self.say('%s: picture previews once it\'s all in (no index of its key frames to go by)' % it.name)
        return True

    def part_in(self, i, done_sum):
        """Picture {@code i}'s part of the file is in: its key frame's, by the index (or, with no index, all of it)."""
        it = self.it
        if not self.index:
            return it.complete()
        t = i * EVERY
        k = bisect.bisect_right(self.index_times, t + 0.001) - 1
        if k < 0:
            k = 0
        pos = self.index[k][1]
        nxt = self.index[k + 1][1] if k + 1 < len(self.index) else it.size
        span = max(SPAN_MIN, min(SPAN_MAX, nxt - pos if nxt > pos else SPAN_MIN))
        a, b = pos // CHUNK, min(len(it.done), (min(it.size, pos + span) + CHUNK - 1) // CHUNK)
        if a >= b:
            return False
        return done_sum[b] - done_sum[a] == b - a

    def order(self):
        """Its pictures in the order they're made: around where a TV looks, then on to the end, then back."""
        n, c = len(self.ready), self.near
        out = [c] if 0 <= c < n else []
        for d in range(1, NEAR + 1):
            for i in (c + d, c - d):
                if 0 <= i < n:
                    out.append(i)
        out.extend(range(c + NEAR + 1, n))
        out.extend(range(c - NEAR - 1, -1, -1))
        return out

    def next_one(self):
        """The next picture to make now (its part in), or None."""
        it = self.it
        if it.gone or not it.size or not self.info:
            return None
        sums = [0]
        sums.extend(itertools.accumulate(it.done))
        for i in self.order():
            if self.ready[i] or self.tries[i] >= TRIES:
                continue
            if self.part_in(i, sums):
                return i
        return None

    def make(self, i):
        """Picture {@code i}: ffmpeg's look at the key frame at or before its moment, scaled (and tone-mapped)."""
        info = self.info
        t = min(i * EVERY, max(0.0, info['duration'] - 1))
        os.makedirs(self.dir, exist_ok=True)
        out = os.path.join(self.dir, '%d.jpg' % i)
        tmp = out + '.tmp'
        t0 = time.time()
        ok = take(self.it.data(), t, info, tmp, self.plain)
        if not ok and not self.plain and take(self.it.data(), t, info, tmp, True):
            # (1.2.1) Its key frames aren't pictures on their own (YouTube's VP9: a hidden key frame, shown by the frame
            # after it): from now on decoded with what follows them.
            ok = self.plain = True
            self.say('%s: picture previews: its key frames come out only with what follows them: made that way' % self.it.name)
        took = time.time() - t0
        self.took += took
        with self.lock:
            if ok and not self.it.gone:
                os.replace(tmp, out)
                self.ready[i] = 1
                self.made += 1
            else:
                self.tries[i] += 1
                self.misses += 1
                try:
                    os.remove(tmp)
                except FileNotFoundError:
                    pass
        if not ok and self.made == 0 and self.misses == 5:
            self.say('%s: picture previews: none has come out yet (5 tries; ffmpeg: %s)' % (self.it.name, LAST[0]))
        if not ok and self.made == 0 and self.misses >= GIVE_UP and not self.why and self.it.complete():
            # (1.2.2) All of it is in and none of its first came out: none will (a file ffmpeg can't read the pictures
            # of). No more tries at it (till the app starts again); a TV asking is told why.
            self.why = 'no picture came out of it (%d tries; ffmpeg: %s)' % (self.misses, LAST[0])
            self.say('%s: no picture previews (%s)' % (self.it.name, self.why))
        self.last_took = took if abs(i - self.near) > NEAR else 0.0
        share = self.made * 4 // max(1, info['count'])
        if share > self.said and (share == 4 or self.made >= NEAR):
            self.said = share
            self.say('%s: picture previews: %d of %d made (%.1f s each)' % (
                self.it.name, self.made, info['count'], self.took / max(1, self.made)))


# ---- ffmpeg ----

def probe(path):
    """The film's length, its pictures' size and its kind (ffprobe): (info, why not). (None, ''): not readable yet."""
    entries = 'format=duration:stream=codec_name,width,height,sample_aspect_ratio,color_transfer,pix_fmt'
    o = None
    # Its Dolby Vision note asked for too; an ffprobe that doesn't know how to ask for it is asked without it.
    for more in (':stream_side_data=dv_profile,dv_bl_signal_compatibility_id', ''):
        try:
            p = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', entries + more,
                                '-of', 'json', path], capture_output=True, timeout=60)
        except FileNotFoundError:
            return None, 'no ffmpeg on the Pi'
        except subprocess.TimeoutExpired:
            return None, ''
        try:
            o = json.loads(p.stdout.decode('utf-8', 'replace') or '{}')
        except ValueError:
            o = None
        if p.returncode == 0 and o and o.get('streams'):
            break
    if not o:
        return None, ''
    streams = o.get('streams') or []
    if not streams:
        return None, ''
    s = streams[0]
    try:
        dur = float((o.get('format') or {}).get('duration') or 0)
    except ValueError:
        dur = 0
    w, h = int(s.get('width') or 0), int(s.get('height') or 0)
    if dur <= 0 or w <= 0 or h <= 0:
        return None, ''
    sar = 1.0
    m = re.match(r'^(\d+):(\d+)$', str(s.get('sample_aspect_ratio') or ''))
    if m and int(m.group(1)) > 0 and int(m.group(2)) > 0:
        sar = int(m.group(1)) / int(m.group(2))
    dar = w * sar / h
    ph = max(96, min(288, int(round(WIDTH / dar / 2)) * 2))
    trc = str(s.get('color_transfer') or '')
    hdr = 'pq' if trc == 'smpte2084' else 'hlg' if trc == 'arib-std-b67' else ''
    for sd in s.get('side_data_list') or []:
        prof = sd.get('dv_profile')
        if prof is None:
            continue
        compat = int(sd.get('dv_bl_signal_compatibility_id') or 0)
        if int(prof) == 5 or (compat == 0 and not hdr):
            return None, 'Dolby Vision with no HDR10 or SDR picture under it'
        if compat == 4:
            hdr = 'hlg'
        elif compat in (1, 6) or not hdr:
            hdr = hdr or 'pq'
    kind = '%s %dx%d' % (str(s.get('codec_name') or '?').upper(), w, h)
    return {'duration': dur, 'w': WIDTH, 'h': ph, 'hdr': hdr, 'count': max(1, int((dur + EVERY - 1) // EVERY)),
            'kind': kind}, ''


ZSCALE = [True]  # this ffmpeg can tone-map (zscale); a build without it gives HDR pictures as they are


def chain(info):
    """The picture's way through ffmpeg's filters: its moment noted (showinfo), scaled, and HDR tone-mapped (hable)."""
    v = 'showinfo,scale=%d:%d:flags=bilinear,setsar=1' % (info['w'], info['h'])
    if info['hdr'] and ZSCALE[0]:
        tin = 'smpte2084' if info['hdr'] == 'pq' else 'arib-std-b67'
        v += (',zscale=tin=%s:min=bt2020nc:pin=bt2020:rin=tv:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,'
              'tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv' % tin)
    return v + ',format=yuvj420p'


PTS = re.compile(r'pts_time:\s*(-?[0-9.]+)')
LAST = ['']  # what ffmpeg said last when a picture didn't come out (for the log; no paths in it)


TELLING = re.compile(r'(?i)error|invalid|fail|not supported|unsupported|could not|cannot|empty|nothing')


def take(data, t, info, out, plain=False):
    """One picture of the key frame at or before {@code t} seconds into {@code data}, into {@code out} (a JPEG). True
    if it came out, from about the right moment (within a minute before it: never one from somewhere else). (1.2.1)
    {@code plain}: every frame decoded from that key frame on, none skipped, for a file whose key frames aren't pictures
    on their own (the first picture that comes is taken)."""
    cmd = ['nice', '-n', str(NICE), 'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'info', '-threads', '2',
           '-copyts', '-ss', '%.3f' % t, '-noaccurate_seek'] + ([] if plain else ['-skip_frame', 'nokey']) + ['-i', data,
           '-map', '0:v:0', '-frames:v', '1', '-an', '-sn', '-dn', '-vf', chain(info), '-q:v', '4', '-f', 'mjpeg', '-y', out]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        LAST[0] = 'it took over %d s' % TIMEOUT
        return False
    except FileNotFoundError:
        LAST[0] = 'no ffmpeg'
        return False
    if p.returncode != 0:
        err = p.stderr.decode('utf-8', 'replace')
        if info['hdr'] and ZSCALE[0] and re.search(r"No such filter: '(zscale|tonemap)'", err):
            ZSCALE[0] = False  # this ffmpeg can't tone-map: HDR pictures as they are, from now on
            return take(data, t, info, out, plain)
        lines = [x for x in err.splitlines() if x.strip() and 'pts_time' not in x]
        # (1.2.1) The line that says why (its last "Conversion failed!" says nothing of it), with no path in it.
        telling = [x for x in lines if TELLING.search(x) and 'Conversion failed' not in x]
        said = (telling or lines)[-1].strip() if (telling or lines) else 'it said nothing'
        LAST[0] = re.sub(r'/[^\s:\'"]+', '(a path)', said)[:160]
        return False
    try:
        if os.path.getsize(out) < 300:
            LAST[0] = 'no picture came out'
            return False
    except OSError:
        LAST[0] = 'no picture came out'
        return False
    m = PTS.search(p.stderr.decode('utf-8', 'replace'))
    if not m:
        LAST[0] = 'a picture with no time'
        return False
    at = float(m.group(1))
    if not t - 60 <= at <= t + 2:
        LAST[0] = 'a picture from %.0f s, not %.0f s' % (at, t)
        return False
    return True


# ---- The maker: one picture at a time, for the file a TV looked at last ----

class Maker:
    def __init__(self, say, items, items_lock):
        self.say = say
        self.items = items
        self.items_lock = items_lock
        self.tv_files = lambda: set()  # (1.3.3) the ids of the files TVs are playing (set by the server)
        self.all = {}             # id: Previews
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.thread = None

    def of(self, it):
        """{@code it}'s pictures (kept while the file is)."""
        with self.lock:
            p = self.all.get(it.id)
            if p is None or p.it is not it:
                p = Previews(it, self.say)
                self.all[it.id] = p
            return p

    def looked(self, it, near_ms=None):
        p = self.of(it)
        p.looked(near_ms)
        self.start()
        self.wake.set()
        return p

    def dropped(self, it):
        with self.lock:
            p = self.all.pop(it.id, None)
        (p or Previews(it, self.say)).drop()

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self.run, name='previews', daemon=True)
            self.thread.start()

    def run(self):
        while True:
            try:
                job = self.pick()
            except Exception as e:
                self.say('picture previews: looking for the next one failed (%s)' % type(e).__name__)
                job = None
            if job is None:
                self.wake.wait(5)
                self.wake.clear()
                continue
            p, i = job
            p.last_took = 0.0
            try:
                p.make(i)
            except Exception as e:
                self.say('%s: a picture preview failed (%s)' % (p.it.name, type(e).__name__))
                with p.lock:
                    if i < len(p.tries):
                        p.tries[i] = TRIES
            # The ones near where a TV looks one after the other; the rest with a rest between (half their time), so
            # the Pi (with no fan) isn't kept busy for long.
            time.sleep(max(0.05, min(2.0, p.last_took * 0.5)))

    def pick(self):
        with self.lock:
            ps = sorted(self.all.values(), key=lambda q: -q.asked)
        busy = self.tv_files()
        for p in ps:
            it = p.it
            if it.gone or not it.size or p.why:
                continue
            if busy and it.id not in busy:
                continue  # (1.3.3) a TV is playing another file: this one's previews wait (the drive is the TV's)
            fd = None
            try:
                fd, read = _reader(it)
                if not p.ready_to_make(read):
                    continue
            finally:
                if fd is not None:
                    os.close(fd)
            i = p.next_one()
            if i is not None:
                return p, i
        return None
