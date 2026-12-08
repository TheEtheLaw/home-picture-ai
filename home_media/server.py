#!/usr/bin/env python3
"""
Home media: a Home Assistant app (add-on) for the Raspberry Pi. Home, on the TVs, asks it for the file it's about to
play; it downloads the whole file onto its own USB drive over one steady connection, and plays it to the TV as it
comes in, so every jump is instant once that part is in. A jump to a part that isn't in yet moves the download there
first; then it fills in the rest. Files go once watched, after a few days unused, or when the drive runs low.
Announced on the home network (mDNS, _homemedia._tcp, port 8766), so the TVs find it.

The drive is the app's own: labelled HOMEMEDIA (ext4), mounted inside this app only, never Home Assistant's storage.
With no drive, nothing is written anywhere: the TVs play from the source as before. A new drive is formatted once,
when the app's option says so. Links are kept in memory only: never logged, never written down.

Since 1.1.0 it makes the picture previews of what the TVs play, for Home's player to show while he skips (previews.py:
a picture every 10 seconds, from its own copy, as Plex and Jellyfin make theirs from the file).

Since 1.2.0 it keeps game day's board for the TVs (board.py): what each plays (its providers only), and their looks at
game channels' pictures, so one TV's look does for all and no look opens a provider's stream while a TV plays from it.

Since 1.2.5 it keeps a log of the home network's drops, told apart (net.py): the router restarting or not answering,
the internet out with the router on, this Pi's own connection, a TV's own (told by Home), and when the app wasn't
running. GET /net.

Since 1.0.7 it also keeps the ad watch's recordings, from a TV whose recording is turned on (for tuning the ad AI on
his own channels): each minute's file as the TV sends it (pictures, the sound's levels, the watch's notes; never a
link), in home-recordings on the drive, REC_MAX at most with the oldest going first, and never at the expense of what
the TVs play (the drive running low, recordings go before any film or episode). Nothing leaves the home network.

Since 1.3.0 it keeps files for the TVs' own apps too (appfiles.py): an app's films, recordings and pictures, put on the
drive from the PC and played to the TVs from there (GET, HEAD, PUT and DELETE /files/<app>/<name>, the home network
only), each with its size and SHA-256 kept, so the PC sends only what's missing or changed.

Since 1.3.1 it finds where the scene after a film's credits starts, as soon as the film is all in (scene.py): Home tells
it where the scene's first line is (POST /scene), and asks what was found when the credits come (GET /scene/<id>), so
its skip lands 5 seconds before the scene with nothing left to look at on the TV.
"""
import base64
import hashlib
import http.server
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import appfiles as appfilesmod
import board as boardmod
import net as netmod
import previews
import scene as scenemod

VERSION = '1.3.3'
PORT = 8766
LABEL = 'HOMEMEDIA'
TEST_ROOT = os.environ.get('HOME_MEDIA_TEST_ROOT')  # (tests off the Pi) a folder instead of the drive
MOUNT = TEST_ROOT or '/mnt/homemedia'
DIR = os.path.join(MOUNT, 'home-media')
DATA = os.environ.get('HOME_MEDIA_DATA', '/data')
OPTIONS = os.path.join(DATA, 'options.json')
CHUNK = 1 << 20            # the drive keeps track of what's in a mebibyte at a time
SPANS = 32                 # (1.0.6) at most this many parts in a file's list entry
BLOCK = 256 << 10          # read and written in quarter mebibytes
AHEAD = 32 << 20           # a part wanted this close ahead of the download comes soon enough: no jump
STAY = 4 << 20             # (1.0.9) a connection opened for a TV waiting reads this much before it jumps again
LONG_WAIT = 5              # (1.0.9) a TV waiting this long (seconds) for a part is said in the log
# (1.3.2) A TV playing comes first: what it reads, and the downloads beside it (Pacer).
PLAYING_SECS = int(os.environ.get('HOME_MEDIA_PLAYING_SECS', 30))  # a TV read a file within this long: it's playing
NEED_AHEAD = 2 << 30       # a played file's part this close ahead of where a TV reads is needed now: full speed
NEED_SECS = int(os.environ.get('HOME_MEDIA_NEED_SECS', 600))  # (1.3.3) ... or this much of its running time, if more
NEED_RATE = 20 << 20       # (1.3.3) ... a file whose running time isn't known yet taken as this many bytes a second
FLUSH = 32 << 20           # a download's writes put on the drive every 32 MiB (never a pile it takes all at once)
READ_AHEAD = 64 << 20      # a TV's next reads asked of the drive this far ahead, in one go
SLOW_READ = 0.25           # a read of a quarter mebibyte for a TV taking this long (s): the drive is busy for it
PACE_START = 8 << 20       # bytes a second for the downloads beside a TV playing, at first
PACE_MIN = 1 << 20         # ... at least (a slow read for the TV halves it)
PACE_MAX = 64 << 20        # ... at most (10 s with no slow read: a quarter more)
PACE_BURST = 4 << 20
KEEP_FREE = int(os.environ.get('HOME_MEDIA_KEEP_FREE', 50 << 30))  # kept free on the drive (oldest unused go first)
MIN_DRIVE = 100 << 30      # never formats anything smaller (a stray USB stick)
WAIT = 60                  # a TV waits this long for a part before its connection ends (it asks again)
RUNNING = 2                # files downloading at once (the one playing, and the next episode's)
# (1.0.7) The ad watch's recordings: a minute's file each, under REC_DIR by day, REC_MAX in all (the oldest go first).
REC_DIR = os.path.join(MOUNT, 'home-recordings')
REC_MAX = int(os.environ.get('HOME_MEDIA_REC_MAX', 150 << 30))
REC_BODY_MAX = 256 << 20   # a minute's file with full-size pictures is about 20 MB
REC_NAME = re.compile(r'^(\d{8})-\d{6}-[A-Za-z0-9]{0,60}(-\d{1,3})?\.rec$')


def say(msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S ') + msg, flush=True)


def size_text(b):
    if b >= 1 << 30:
        return '%.1f GB' % (b / float(1 << 30))
    return '%.0f MB' % (b / float(1 << 20))


def options():
    try:
        with open(OPTIONS) as f:
            return json.load(f)
    except Exception:
        return {}


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, obj):
    tmp = '%s.%d.tmp' % (path, threading.get_ident())
    with open(tmp, 'w') as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def private(ip):
    """Only the home network's own devices are answered."""
    if ip.startswith('::ffff:'):
        ip = ip[7:]
    if ip.startswith(('10.', '192.168.', '127.', '169.254.')) or ip == '::1' or ip.startswith(('fc', 'fd', 'fe80')):
        return True
    m = re.match(r'^172\.(\d+)\.', ip)
    return bool(m) and 16 <= int(m.group(1)) <= 31


# ---- The drive ----

def run(cmd, timeout=600):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode, p.stdout.decode('utf-8', 'replace').strip()


class Drive:
    """The app's own drive: found, formatted once if the option says so, mounted inside this app, watched."""

    def __init__(self):
        self.ok = bool(TEST_ROOT)
        self.why = 'a test folder' if TEST_ROOT else 'not looked at yet'
        self.model = ''
        self.lock = threading.Lock()
        self.formatted = set()  # drives formatted since the app started (its settings file is rewritten only on a start)

    def disks(self):
        """The Pi's drives, from the kernel. Each part's filesystem, label and name are read off the drive itself: the
        app has no copy of the Pi's device database, so lsblk alone doesn't know them."""
        code, out = run(['lsblk', '-J', '-b', '-o', 'NAME,PATH,TYPE,SIZE,TRAN,MODEL,SERIAL'], 60)
        if code != 0:
            raise RuntimeError('lsblk: ' + out[:200])
        disks = json.loads(out).get('blockdevices', [])
        for d in disks:
            if not self.skipped(d):
                for p in self.parts(d):
                    p.update(self.probe(p.get('path')))
        return disks

    @staticmethod
    def probe(path):
        found = {'fstype': '', 'label': '', 'partname': ''}
        if path:
            code, out = run(['blkid', '-p', '-o', 'export', path], 60)
            names = {'TYPE': 'fstype', 'LABEL': 'label', 'PART_ENTRY_NAME': 'partname'}
            for line in out.splitlines():
                key, _, value = line.partition('=')
                if key in names:
                    found[names[key]] = value.replace('\\ ', ' ')
        return found

    @staticmethod
    def parts(d):
        return [d] + [c for c in d.get('children') or []]

    @staticmethod
    def skipped(d):
        """The Pi's own kinds of storage: the SD card, memory, loop devices, an NVMe drive."""
        return (d.get('name') or '').startswith(('mmcblk', 'zram', 'loop', 'ram', 'nvme'))

    @staticmethod
    def system(d):
        """Home Assistant's own disk (its hassos parts, also when it starts from a USB drive), the SD card, and the
        like: never touched."""
        if Drive.skipped(d):
            return True
        return any((p.get(k) or '').lower().startswith('hassos') for p in Drive.parts(d) for k in ('label', 'partname'))

    @staticmethod
    def in_use(path):
        """Why the drive can't be had for itself, or None: the kernel refuses this when any part of it is in use on the
        Pi (as Home Assistant's own disk always is)."""
        try:
            fd = os.open(path, os.O_RDONLY | os.O_EXCL)
        except OSError as e:
            return (e.strerror or type(e).__name__).lower()
        os.close(fd)
        return None

    @staticmethod
    def what(d):
        return '%s, %s' % ((d.get('model') or d.get('name') or '?').strip(), size_text(int(d.get('size') or 0)))

    @staticmethod
    def key(d):
        return '%s %s %s' % (d.get('path'), d.get('size'), (d.get('serial') or '').strip())

    def look(self):
        """Finds and mounts the drive (formatting a new one once, if the option says so). True if it's ready."""
        if TEST_ROOT:
            os.makedirs(DIR, exist_ok=True)
            return True
        with self.lock:
            if self.mounted():
                self.ok = True
                return True
            try:
                disks = self.disks()
            except Exception as e:
                return self.fail('the drives couldn\'t be listed (%s)' % e)
            ours = None
            for d in disks:
                for p in self.parts(d):
                    if p.get('label') == LABEL and p.get('fstype') == 'ext4' and not self.system(d):
                        ours = (d, p)
            if ours is None:
                usb = [d for d in disks if d.get('type') == 'disk' and (d.get('tran') or '') == 'usb' and not self.system(d)]
                if not usb:
                    return self.fail('no drive: plug it into the hub (on one of the Pi\'s blue USB 3 ports)')
                if len(usb) > 1:
                    return self.fail('more than one drive (%s): only the media drive should be plugged in'
                                     % ', '.join(self.what(d) for d in usb))
                d = usb[0]
                if self.key(d) in self.formatted:
                    return self.fail('the drive was formatted, but it doesn\'t read as this app\'s (%s)' % self.what(d))
                if not options().get('format_new_drive', False):
                    return self.fail('a drive is there (%s) but it isn\'t formatted for this app: turn on '
                                     '"Format a new drive" in the app\'s settings' % self.what(d))
                if int(d.get('size') or 0) < MIN_DRIVE:
                    return self.fail('the drive is too small for media (%s)' % self.what(d))
                busy = self.in_use(d.get('path'))
                if busy:
                    return self.fail('the drive (%s) is in use on the Pi (%s): it isn\'t formatted' % (self.what(d), busy))
                if not self.format(d):
                    return False
                ours = (d, {'path': d.get('path'), 'label': LABEL, 'fstype': 'ext4'})
            d, p = ours
            if p is d and d.get('children'):
                run(['blockdev', '--rereadpt', d.get('path')], 60)  # parts the kernel still lists from before
            os.makedirs(MOUNT, exist_ok=True)
            code, out = run(['mount', '-t', 'ext4', '-o', 'noatime', p.get('path'), MOUNT], 120)
            if code != 0:
                return self.fail('the drive couldn\'t be mounted (%s)' % ' '.join(out.split())[:200])
            os.makedirs(DIR, exist_ok=True)
            self.model = self.what(d)
            self.ok = True
            self.why = 'ready'
            st = os.statvfs(MOUNT)
            say('the drive is ready: %s, %s free' % (self.model, size_text(st.f_bavail * st.f_frsize)))
            return True

    def format(self, d):
        """Formats the whole drive for this app (ext4, HOMEMEDIA): once, and only when the app's setting says so."""
        path = d.get('path')
        say('formatting the new drive (%s) for this app: everything on it goes' % self.what(d))
        code, out = run(['wipefs', '-a', '-f', path], 120)
        if code != 0:
            return self.fail('the drive couldn\'t be cleared (%s)' % out[:200])
        run(['blockdev', '--rereadpt', path], 60)  # the kernel forgets the parts that were on it
        code, out = run(['mkfs.ext4', '-F', '-L', LABEL, '-m', '0', '-T', 'largefile4',
                         '-E', 'lazy_itable_init=1,lazy_journal_init=1', path], 1800)
        if code != 0:
            return self.fail('the drive couldn\'t be formatted (%s)' % out[-200:])
        self.formatted.add(self.key(d))
        set_option('format_new_drive', False)
        say('the drive is formatted (ext4, labelled %s)' % LABEL)
        return True

    def mounted(self):
        try:
            with open('/proc/mounts') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) > 1 and parts[1] == MOUNT:
                        os.statvfs(MOUNT)
                        return True
        except Exception:
            pass
        return False

    def fail(self, why):
        if why != self.why:
            say(why)
        self.ok = False
        self.why = why
        return False

    def free(self):
        try:
            st = os.statvfs(MOUNT)
            return st.f_bavail * st.f_frsize, st.f_blocks * st.f_frsize
        except Exception:
            return 0, 0

    def check(self):
        """Still there and answering (a drive unplugged gives errors): if not, let go of it and look again."""
        if TEST_ROOT:
            return self.look()
        if self.ok:
            try:
                probe = os.path.join(DIR, '.alive')
                with open(probe, 'w') as f:
                    f.write(str(time.time()))
                    f.flush()
                    os.fsync(f.fileno())
                return True
            except Exception as e:
                say('the drive stopped answering (%s): letting go of it' % type(e).__name__)
                run(['umount', '-l', MOUNT], 60)
                self.ok = False
                self.why = 'the drive stopped answering'
        return self.look()


def set_option(name, value):
    """The app's own setting changed (the format switch goes back off once used)."""
    token = os.environ.get('SUPERVISOR_TOKEN')
    if not token:
        return
    opts = options()
    opts[name] = value
    try:
        req = urllib.request.Request('http://supervisor/addons/self/options', data=json.dumps({'options': opts}).encode(),
                                     headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
        urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:
        say('the setting couldn\'t be changed back (%s)' % type(e).__name__)


drive = Drive()
appfiles = appfilesmod.AppFiles(MOUNT)  # (1.3.0) files for the TVs' own apps


# ---- The files ----

class Gone(Exception):
    pass


class Item:
    """One file: what's in (a mebibyte at a time), its download, and the TVs reading it."""

    def __init__(self, iid, meta):
        self.id = iid
        self.key = meta.get('key', '')
        self.name = meta.get('name', '')
        self.ext = meta.get('ext', 'mkv')
        # (1.0.5) An episode's show (its IMDb id), season and episode: watched, it's kept until 20% of a later one plays
        self.show = str(meta.get('show') or '')
        self.season = int(meta.get('season') or 0)
        self.episode = int(meta.get('episode') or 0)
        self.size = int(meta.get('size', 0))
        self.done = bytearray((self.size + CHUNK - 1) // CHUNK) if self.size else bytearray()
        for a, b in meta.get('have', []):
            for c in range(a, min(b, len(self.done))):
                self.done[c] = 1
        self.count = sum(self.done)
        self.created = meta.get('created', time.time())
        self.last_used = meta.get('last_used', time.time())
        self.watched = meta.get('watched', False)
        self.prefetch = meta.get('prefetch', False)
        self.ranges = meta.get('ranges', True)
        self.url = None             # in memory only
        self.headers = {}
        self.state = 'complete' if self.complete() else 'waiting for its link'
        self.rate = 0.0
        # (1.0.9) The TVs' reads waiting for a part that isn't in: each its own (where, since when). One "want" before
        # (the last read to wake set it): two reads waiting at once woke each other without end, the part wanted
        # flipped between them, and the download jumped back and forth without reading either (Nov 29: seven jumps in
        # 15 s when a film was picked 89% of the way in).
        self.wants = {}
        self.said_wait = 0.0
        self.poke = threading.Event()  # (1.0.9) news for a download resting after the source refused: a link, a TV waiting
        self.readers = 0
        self.read_pos = -1          # (1.3.2) where a TV read last, and when
        self.read_at = 0.0
        self.cond = threading.Condition()
        self.thread = None
        self.saved_at = 0
        self.save_lock = threading.Lock()
        self.gone = False
        self.dropped = False        # not wanted any more (another copy was picked): its download stops

    def data(self):
        return os.path.join(DIR, self.id + '.data')

    def meta_path(self):
        return os.path.join(DIR, self.id + '.json')

    def complete(self):
        return self.size > 0 and self.count == len(self.done)

    def have_bytes(self):
        if not self.size:
            return 0
        n = self.count * CHUNK
        if self.done and self.done[-1]:
            n -= len(self.done) * CHUNK - self.size
        return max(0, n)

    def ranges_held(self):
        out, start = [], None
        for i, v in enumerate(self.done):
            if v and start is None:
                start = i
            elif not v and start is not None:
                out.append([start, i])
                start = None
        if start is not None:
            out.append([start, len(self.done)])
        return out

    def save(self, force=False):
        if self.gone or (not force and time.time() - self.saved_at < 5):
            return
        self.saved_at = time.time()
        try:
            with self.save_lock:
                save_json(self.meta_path(), {'key': self.key, 'name': self.name, 'ext': self.ext, 'size': self.size,
                                         'have': self.ranges_held(), 'created': self.created, 'last_used': self.last_used,
                                             'watched': self.watched, 'prefetch': self.prefetch, 'ranges': self.ranges,
                                             'show': self.show, 'season': self.season, 'episode': self.episode})
        except Exception as e:
            say('%s: couldn\'t note what\'s in (%s)' % (self.name, type(e).__name__))

    def save_soon(self):
        """Noted on the drive, but not while a TV waits for the answer (writing it out can take seconds while a file
        comes in at full speed)."""
        threading.Thread(target=self.save, args=(True,), name='save-' + self.id, daemon=True).start()

    def summary(self):
        return {'id': self.id, 'name': self.name, 'size': self.size, 'have': self.have_bytes(), 'complete': self.complete(),
                'state': self.state, 'rate': int(self.rate), 'prefetch': self.prefetch, 'watched': self.watched,
                'last_used': int(self.last_used), 'play': '/play/' + self.id, 'show': self.show, 'season': self.season,
                'episode': self.episode, 'spans': self.spans()}

    def spans(self, most=SPANS):
        """(1.0.6) The parts that are in, as [start, end) byte offsets, in order (Home shows them on its player's bar,
        so what's on the Pi can be seen, not only what the TV has loaded); at most {@code most}, the smallest gaps
        closed first when there are more."""
        if not self.size or not self.done:
            return []
        out = []
        c, n = 0, len(self.done)
        while c < n:
            if not self.done[c]:
                c += 1
                continue
            a = c
            while c < n and self.done[c]:
                c += 1
            out.append([a * CHUNK, min(self.size, c * CHUNK)])
        while len(out) > most:
            k = min(range(len(out) - 1), key=lambda i: out[i + 1][0] - out[i][1])
            out[k] = [out[k][0], out[k + 1][1]]
            del out[k + 1]
        return out

    # -- what to download next --

    def next_pos(self, at=None):
        """Where the download goes on from: the part a TV is waiting for, else (going on from {@code at}) the next part
        that isn't in, else the first one that isn't; None once it's all in."""
        if not self.size:
            return 0
        w = self.first_want()
        if w is not None:
            return w // CHUNK * CHUNK
        start = 0 if at is None else at // CHUNK
        for c in range(start, len(self.done)):
            if not self.done[c]:
                return c * CHUNK
        for c in range(0, min(start, len(self.done))):
            if not self.done[c]:
                return c * CHUNK
        return None

    def first_want(self, off=None):
        """(1.0.9) The part the read waiting longest wants (where), of those not in yet; given where a connection is
        ({@code off}), only one it won't reach soon. None if no TV is waiting."""
        with self.cond:
            best = None
            for at, since in self.wants.values():
                c = at // CHUNK
                if self.size and (c >= len(self.done) or self.done[c]):
                    continue
                if off is not None and off <= at < off + AHEAD:
                    continue
                if best is None or since < best[1]:
                    best = (at, since)
            return None if best is None else best[0]

    def jump_wanted(self, off):
        """A TV is waiting for a part this connection won't reach soon: start over there (the one waiting longest)."""
        return bool(self.size) and self.first_want(off) is not None

    def rest(self, secs):
        """(1.0.9) A pause before the source is tried again, cut short by news (a fresh link, a TV waiting), but a
        second at least: a source that refused isn't asked again in a burst."""
        self.poke.clear()
        time.sleep(min(1.0, secs))
        if secs > 1 and not self.poke.is_set():
            self.poke.wait(secs - 1)

    # -- the download (one connection at a time) --

    def download(self):
        backoff = 5
        at = None
        while not self.gone:
            if self.dropped or self.watched:
                self.state = 'not wanted' if self.dropped else 'watched'
                self.save(True)
                return  # (watched: nothing more of it is needed; a TV asking for it again starts it again)
            with self.cond:
                wanted = self.first_want()
                pos = self.next_pos(at)
                if pos is None:
                    self.state = 'complete'
                    self.rate = 0.0
                    self.save(True)
                    self.cond.notify_all()
                    say('%s: all in (%s)' % (self.name, size_text(self.size)))
                    finder.poke()  # (1.3.1) a scene after its credits asked about: looked for now
                    return
                if not self.url:
                    self.state = 'waiting for its link'
                    self.cond.wait(30)
                    continue
                url, headers = self.url, dict(self.headers)
            if not drive.ok:
                self.state = 'no drive'
                time.sleep(10)
                continue
            if self.prefetch and others_busy(self):
                self.state = 'waiting (the one playing first)'
                with self.cond:
                    self.cond.wait(5)  # woken at once when it's the one played (a TV asks for it)
                continue
            if self.ranges and pacer.turn(self, pos) == 'wait':
                self.state = 'waiting (a TV is playing)'  # (1.3.2) one at a time beside a TV playing
                with self.cond:
                    self.cond.wait(5)
                continue
            self.state = 'downloading'
            try:
                # (1.0.9) Opened for a TV waiting: it reads STAY before it goes anywhere else.
                at = self.fetch(url, headers, pos, STAY if wanted is not None and pos == wanted // CHUNK * CHUNK else 0)
                backoff = 5
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404, 410):
                    with self.cond:
                        if self.url == url:
                            self.url = None  # the link ran out: the TV sends a fresh one when it asks again
                    say('%s: its link no longer works (%d): waiting for a new one' % (self.name, e.code))
                else:
                    say('%s: the source said %d; again in %d s' % (self.name, e.code, backoff))
                    self.rest(backoff)
                    backoff = min(backoff * 2, 120)
            except Gone:
                return
            except Exception as e:
                say('%s: the connection broke (%s); again in %d s' % (self.name, type(e).__name__, backoff))
                self.rest(backoff)
                backoff = min(backoff * 2, 120)

    def fetch(self, url, headers, pos, stay=0):
        """One connection from {@code pos}, written in as it comes; returns where it stopped (None: a jump). (1.0.9) One
        opened for a TV waiting reads {@code stay} before it jumps again, so parts wanted far apart at the same time are
        read one after the other, the one waiting longest first."""
        h = dict(headers)
        h.setdefault('User-Agent', 'HomeMedia/' + VERSION)
        if pos > 0 or not self.size:
            h['Range'] = 'bytes=%d-' % pos
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30)
        try:
            start, total = pos, None
            cr = resp.headers.get('Content-Range')
            if resp.status == 206 and cr:
                m = re.match(r'bytes (\d+)-(\d+)/(\d+|\*)', cr)
                if m:
                    start = int(m.group(1))
                    if m.group(3) != '*':
                        total = int(m.group(3))
            else:
                start = 0  # the source sent the whole file: no jumps with it
                cl = resp.headers.get('Content-Length')
                total = int(cl) if cl and cl.isdigit() else None
                if pos > 0 and self.ranges:
                    self.ranges = False
                    say('%s: its source can\'t jump: it comes in from the start' % self.name)
            if not self.size:
                if not total:
                    raise RuntimeError('no size')
                self.begin(total)
            elif total and total != self.size:
                raise RuntimeError('the file changed size')
            fd = os.open(self.data(), os.O_RDWR)
            flushed = start  # (1.3.2) written up to here is on the drive
            try:
                off = start
                t0, got0 = time.time(), 0
                while not self.gone:
                    c = off // CHUNK
                    if c >= len(self.done):
                        break
                    if self.done[c] and self.ranges:
                        return off  # this part is in already: go on from the next that isn't
                    if self.ranges and off - start >= stay and self.jump_wanted(off):
                        w = self.first_want(off)
                        say('%s: a jump to %s: the download goes there first' % (self.name, size_text(w if w is not None else off)))
                        return None
                    if self.dropped or self.watched:
                        return off
                    if self.url != url:
                        return off  # (1.3.3) its link was let go or replaced: on from here with the new one
                    if self.prefetch and self.ranges and others_busy(self):
                        say('%s: one being played started coming in: this one (ahead of time) waits for it' % self.name)
                        return off  # one connection at a time: it goes on from here once that one is all in
                    # (1.3.2) Beside a TV playing: its turn (one at a time) at the allowance; else it waits.
                    how = pacer.turn(self, off)
                    if how == 'wait' and self.ranges:
                        return off
                    if how != 'free':
                        pacer.take(min(CHUNK, self.size - off), self)
                    end = min((c + 1) * CHUNK, self.size)
                    while off < end:
                        b = resp.read(min(BLOCK, end - off))
                        if not b:
                            raise RuntimeError('the source stopped sending')
                        if not self.done[c]:
                            os.pwrite(fd, b, off)
                        off += len(b)
                        got0 += len(b)
                    with self.cond:
                        if not self.done[c]:
                            self.done[c] = 1
                            self.count += 1
                        self.cond.notify_all()
                    if off - flushed >= FLUSH:
                        flush(fd, flushed, off, self.readers == 0)
                        flushed = off
                    dt = time.time() - t0
                    if dt >= 2:
                        r = got0 / dt
                        self.rate = r if self.rate == 0 else self.rate * 0.7 + r * 0.3
                        t0, got0 = time.time(), 0
                    self.save()
                if self.gone:
                    raise Gone()
                return off
            finally:
                if off > flushed:
                    flush(fd, flushed, off, self.readers == 0)
                os.close(fd)
                self.save(True)
        finally:
            resp.close()

    def begin(self, total):
        with self.cond:
            self.size = total
            self.done = bytearray((total + CHUNK - 1) // CHUNK)
            self.count = 0
            with open(self.data(), 'wb') as f:
                f.truncate(total)  # sparse: the drive fills as parts come in
            self.cond.notify_all()
        say('%s: %s, downloading' % (self.name, size_text(total)))
        self.save(True)

    # -- the TVs reading it --

    def wait_for(self, off, alive=None):
        """Until the part holding {@code off} is in (a TV waiting: the download goes there first if it must). (1.0.9) The
        read is noted with when it began, and the download told once (not on every wake: two reads waiting woke each
        other without end); {@code alive} says the TV is still there, so a read it gave up on stops waiting at once."""
        c = off // CHUNK
        with self.cond:
            if self.size and c < len(self.done) and self.done[c]:
                return
        t0 = time.time()
        why = None
        try:
            self.wait(off, alive, lambda: self.size and c < len(self.done) and self.done[c])
        except TimeoutError:
            why = 'a TV waited a minute for %s: it asks again' % size_text(off)
            raise
        except BrokenPipeError:
            why = 'a TV stopped waiting for %s after %d s (it hung up)' % (size_text(off), time.time() - t0)
            raise
        except Gone:
            why = ''
            raise
        finally:
            took = time.time() - t0
            if why is None and took >= LONG_WAIT:
                why = 'a TV waited %d s for %s' % (took, size_text(off))
            if why and time.time() - self.said_wait >= 10:  # said once in 10 s at most
                self.said_wait = time.time()
                say('%s: %s' % (self.name, why))

    def wait_size(self, alive=None):
        with self.cond:
            if self.size:
                return
        self.wait(0, alive, lambda: self.size)

    def wait(self, off, alive, ready):
        """(1.0.9) A read waiting at {@code off} until {@code ready()}: noted for the download, a minute at most."""
        deadline = time.time() + WAIT
        token = object()
        with self.cond:
            try:
                self.wants[token] = (off, time.time())
                self.cond.notify_all()  # the download hears of it at once (once: not on every wake)
                self.poke.set()
                while True:
                    if self.gone:
                        raise Gone()
                    if ready():
                        return
                    left = deadline - time.time()
                    if left <= 0:
                        raise TimeoutError()
                    if alive is not None and not alive():
                        raise BrokenPipeError()
                    self.cond.wait(min(1.0, left))
            finally:
                self.wants.pop(token, None)

    def start(self):
        if self.thread and self.thread.is_alive():
            with self.cond:
                self.cond.notify_all()
            return
        if self.complete():
            self.state = 'complete'
            return
        self.thread = threading.Thread(target=self.download, name='dl-' + self.id, daemon=True)
        self.thread.start()

    def drop(self):
        with self.cond:
            self.gone = True
            self.cond.notify_all()
        self.poke.set()
        for p in (self.data(), self.meta_path()):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
            except Exception as e:
                say('%s: couldn\'t remove a file (%s)' % (self.name, type(e).__name__))
        maker.dropped(self)  # (1.1.0) its picture previews go with it
        finder.dropped(self)  # (1.3.1) and where its scene after the credits starts


items = {}
items_lock = threading.Lock()
maker = previews.Maker(say, items, items_lock)  # (1.1.0) the picture previews, one at a time
finder = scenemod.Finder(say, items, items_lock, maker, DIR)  # (1.3.1) where the scene after a film's credits starts
gameboard = boardmod.Board(say)  # (1.2.0) game day's board, shared by the TVs
netwatch = netmod.Watcher(DATA, say)  # (1.2.5) the home network's drops


def others_busy(me):
    """Something being played is still coming in (the next episode waits for it). (1.3.2) Played: a TV read it in the
    last 15 minutes (one left for another, as an episode picked by mistake, doesn't hold the next episode back)."""
    now = time.time()
    with items_lock:
        return any(i is not me and not i.prefetch and not i.gone and i.state == 'downloading' and now - i.last_used < 900
                   for i in items.values())


def flush(fd, start, end, drop):
    """(1.3.2) What a download wrote, put on the drive now: a little at a time (never a pile the drive takes all at once
    while a TV reads), and out of memory when no TV reads that file (the memory kept for what the TVs read)."""
    try:
        os.fdatasync(fd)
        if drop and end > start and hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fd, start, end - start, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def read_ahead(fd, it, off, end):
    """(1.3.2) A TV's next reads asked of the drive in one go (the parts that are in, up to READ_AHEAD on): the drive
    reads them in big pieces between a download's writes, and the TV's reads come from memory. Where they're asked up to."""
    stop = min(end + 1, off + READ_AHEAD)
    c = off // CHUNK
    with it.cond:
        while c * CHUNK < stop and c < len(it.done) and it.done[c]:
            c += 1
    upto = min(stop, c * CHUNK)
    if upto > off and hasattr(os, 'posix_fadvise'):
        try:
            os.posix_fadvise(fd, off, upto - off, os.POSIX_FADV_WILLNEED)
        except OSError:
            pass
    return max(upto, off + CHUNK)


def need_ahead(it):
    """(1.3.3) How far ahead of where a TV reads its file comes in at full speed (so it never lags for a part not in
    yet): the next NEED_SECS of it at the file's own rate (its size over its running time, as ffprobe gave it for its
    previews), never less than NEED_AHEAD; a file whose running time isn't known yet as if it ran at NEED_RATE. Beyond
    that it's paced, and as the TV reads on, more of it comes inside again: the part a TV is about to read is never the
    one held back."""
    rate = NEED_RATE
    p = maker.all.get(it.id)  # (not made here: only a file whose previews were looked at knows its running time)
    info = p.info if p is not None else None
    if info and info.get('duration', 0) > 60 and it.size:
        rate = it.size / float(info['duration'])
    return max(NEED_AHEAD, int(rate * NEED_SECS))


class Pacer:
    """(1.3.2) A TV playing comes first (Dec 7, 19:08: Game of Thrones in 4K kept pausing on the Shield while the Pi
    brought in three 4K episodes at once, about 36 MB/s onto its portable drive, beside the one playing at about 80
    Mbps: the drive fell behind the TV's reads). While a TV plays from the Pi, what it needs next comes in at full speed
    (a part it waits for, or its file's next NEED_AHEAD); then, one at a time, the rest of the episode playing and the
    show's next episode, at an allowance that halves whenever a read for a TV is slow and grows again while they're
    quick; anything else waits. No TV playing for PLAYING_SECS: all at full speed again. (1.3.3) What it needs next is
    reckoned in time (need_ahead), and the previews and the scene finder wait too for any file but the one playing."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rate = float(PACE_START)
        self.tokens = 0.0
        self.t = time.time()
        self.cut_at = 0.0
        self.grown_at = 0.0
        self.said_slow = 0.0
        self.on = False

    def playing(self):
        now = time.time()
        with items_lock:
            return [i for i in items.values() if not i.gone and (i.readers > 0 or now - i.read_at < PLAYING_SECS)]

    def turn(self, it, off):
        """How this download goes now: 'free' (no TV playing, or a TV needs it now), 'paced' (its turn beside a TV
        playing) or 'wait'."""
        played = self.playing()
        self.note(played)
        if not played or it.first_want() is not None:
            return 'free'
        if it in played and it.read_pos >= 0 and off < it.read_pos + need_ahead(it):
            return 'free'

        def rank(i):  # the one playing first, then its show's next episode; anything else waits
            if i in played:
                return 0
            if i.prefetch and i.show and any(p.show == i.show for p in played):
                return 1
            return None

        if rank(it) is None:
            return 'wait'
        with items_lock:
            busy = [i for i in items.values() if not i.gone and not i.dropped and not i.watched and i.url
                    and i.thread is not None and i.thread.is_alive() and not i.complete() and rank(i) is not None]
        if it not in busy:
            busy.append(it)
        best = min(busy, key=lambda i: (rank(i), -i.last_used))
        return 'paced' if best is it else 'wait'

    def note(self, played):
        on = bool(played)
        if on == self.on:
            return
        with self.lock:
            if on == self.on:
                return
            self.on = on
            if on:
                self.rate, self.tokens, self.t, self.grown_at = float(PACE_START), 0.0, time.time(), time.time()
        if on:
            say('a TV is playing %s: what it needs comes first; the other downloads one at a time beside it, %s/s at first'
                % (played[0].name, size_text(PACE_START)))
        else:
            say('no TV playing: the downloads at full speed again')

    def take(self, n, it):
        """Waits for {@code n} bytes of the allowance (less if the TV stops playing or the file goes)."""
        while not it.gone and not it.dropped:
            with self.lock:
                now = time.time()
                if now - max(self.cut_at, self.grown_at) >= 10 and self.rate < PACE_MAX:
                    self.rate = min(float(PACE_MAX), self.rate * 1.25)
                    self.grown_at = now
                self.tokens = min(float(PACE_BURST), self.tokens + (now - self.t) * self.rate)
                self.t = now
                if self.tokens >= n:
                    self.tokens -= n
                    return
                need = (n - self.tokens) / self.rate
            time.sleep(min(0.5, need))
            if not self.on:
                return

    def slow(self, took, it):
        """A read for a TV was slow: the downloads beside it halve (once in 3 s at most)."""
        if not self.on:
            return
        with self.lock:
            now = time.time()
            if now - self.cut_at < 3:
                return
            self.cut_at = now
            self.rate = max(float(PACE_MIN), self.rate / 2)
            self.tokens = 0.0
            rate = self.rate
            tell = now - self.said_slow >= 30
            if tell:
                self.said_slow = now
        if tell:
            say('%s: a read for the TV took %.1f s: the downloads beside it slow to %s/s' % (it.name, took, size_text(rate)))


pacer = Pacer()
# (1.3.3) While a TV plays, the previews and the scene finder work on the file playing only (another episode's
# previews were made from the drive while one played in 4K): every other file's wait.
maker.tv_files = finder.tv_files = lambda: {i.id for i in pacer.playing()}


def item_id(key):
    return hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]


def load_items():
    with items_lock:
        if items or not os.path.isdir(DIR):
            return
        for f in os.listdir(DIR):
            if not f.endswith('.json'):
                continue
            iid = f[:-5]
            meta = load_json(os.path.join(DIR, f), None)
            if meta is None or not os.path.exists(os.path.join(DIR, iid + '.data')):
                continue
            items[iid] = Item(iid, meta)
        if items:
            say('%d files on the drive' % len(items))


def get(body):
    """A TV asks for a file (POST /get): it starts or goes on coming in; a fresh link replaces an old one."""
    key = str(body.get('key') or '').strip()
    url = str(body.get('url') or '').strip()
    if not key or not url.lower().startswith(('http://', 'https://')):
        raise ValueError('key and link needed')
    iid = item_id(key)
    with items_lock:
        it = items.get(iid)
        if it is None:
            name = str(body.get('name') or '')[:120] or iid
            ext = re.sub(r'[^a-z0-9]', '', str(body.get('ext') or 'mkv').lower())[:5] or 'mkv'
            it = Item(iid, {'key': key, 'name': name, 'ext': ext, 'prefetch': bool(body.get('prefetch'))})
            items[iid] = it
            say('%s: asked for%s' % (name, ' (ahead of time)' if it.prefetch else ''))
        elif not body.get('prefetch'):
            it.prefetch = False  # it's playing now
        if not it.prefetch:
            # (1.3.3) A TV asking for a file to play now counts as playing it from now (before its first read): beside
            # the one it played a moment ago, it isn't held back (1.3.2 held a new title back for 30 s, and Home, seeing
            # nothing come in, played it straight from the source instead).
            it.read_at = time.time()
            if it.read_pos < 0:
                it.read_pos = 0
        show = str(body.get('show') or '')[:20]
        if show and not it.show:
            it.show = show
            it.season = int(body.get('season') or 0)
            it.episode = int(body.get('episode') or 0)
    with it.cond:
        it.url = url
        hdrs = body.get('headers') or {}
        it.headers = {str(k): str(v) for k, v in hdrs.items() if str(k).lower() in ('user-agent', 'referer', 'cookie', 'authorization')}
        it.last_used = time.time()
        it.watched = it.dropped = False
        if it.state in ('waiting for its link', 'not wanted'):
            it.state = 'starting'  # its fresh link: the download picks it up at once
        it.cond.notify_all()
    it.poke.set()
    it.start()
    it.save_soon()
    return it.summary()


def forget_link(body):
    """(1.3.3, a check's) A file's link let go, as the app starting again lets every link go (Dec 7, 19:36: the update
    to 1.3.2 did, while S1E5 played): its download waits for a TV to send it again, as Home 3.24 does on its own."""
    iid = str(body.get('id') or '')
    with items_lock:
        it = items.get(iid)
    if not it or it.complete():
        return {'ok': False}
    with it.cond:
        it.url = None
        it.cond.notify_all()
    say('%s: its link let go (a check asked)' % it.name)
    return {'ok': True}


def done(body):
    """He watched it (POST /done): it goes, once no TV is reading it. With "why": "dropped", it isn't wanted any more
    (another copy was picked, or it plays straight from the source now): its download stops at once, and it goes at once
    when no TV is reading it."""
    iid = str(body.get('id') or '') or (item_id(str(body.get('key'))) if body.get('key') else '')
    with items_lock:
        it = items.get(iid)
    if not it:
        return {'ok': False}
    it.watched = True
    if body.get('why') == 'dropped':
        with it.cond:
            it.dropped = True
            it.cond.notify_all()
        if it.readers == 0:
            forget(it, DROPPED)
            return {'ok': True}
    with it.cond:
        it.cond.notify_all()  # its download stops: nothing more of it is needed
    it.save_soon()
    return {'ok': True}


DROPPED = 'not wanted: another copy was picked'


def moved_on(body):
    """(1.0.5) A later episode of a show is a fifth of the way in (POST /moved_on, from the TV playing it): that show's
    episodes before it that were watched go (kept till then: he sometimes watches one again before going on, and a next
    episode can start by itself at the end)."""
    show = str(body.get('show') or '')
    try:
        at = (int(body.get('season') or 0), int(body.get('episode') or 0))
    except (TypeError, ValueError):
        raise ValueError('season and episode are numbers')
    if not show or at == (0, 0):
        raise ValueError('show, season and episode needed')
    gone = 0
    with items_lock:
        mine = [i for i in items.values() if i.show == show and i.watched and (i.season, i.episode) < at]
    for it in mine:
        if it.readers == 0:
            forget(it, 'watched, and S%dE%d is a fifth of the way in' % at)
            gone += 1
    return {'ok': True, 'gone': gone}



def tidy():
    """Watched files go; one not watched (the next episode waiting for the weekend, one paused partway) after a week
    and a day unused (the setting: a Saturday's is still there the next Saturday); the oldest idle ones when the drive
    runs low."""
    keep_days = float(options().get('keep_days', 8) or 8)
    film_hours = float(options().get('film_hours', 6) or 6)
    now = time.time()
    with items_lock:
        all_items = list(items.values())
    for it in all_items:
        if it.readers > 0:
            continue
        why = None
        if it.watched and (it.dropped or (not it.show and now - it.last_used > film_hours * 3600)):
            # (a film, watched: kept some hours to go back to; an episode, watched, waits for a later one: moved_on)
            why = DROPPED if it.dropped else 'watched %g hours ago' % film_hours
        elif now - it.last_used > keep_days * 86400:
            why = 'unused for %g days' % keep_days
        if why:
            forget(it, why)
    rec_tidy()  # (1.0.7) recordings go before anything the TVs play
    free, total = drive.free()
    if total and free < KEEP_FREE:
        # Never one being played or coming in: only what's idle, oldest first.
        idle = [i for i in all_items if not i.gone and i.readers == 0 and i.state != 'downloading']
        for it in sorted(idle, key=lambda i: i.last_used):
            forget(it, 'the drive is getting full')
            free, total = drive.free()
            if free >= KEEP_FREE:
                break
    # Leftovers with no file of their own.
    try:
        known = set()
        with items_lock:
            for iid in items:
                known.add(iid + '.data')
                known.add(iid + '.json')
        for f in os.listdir(DIR):
            if f.startswith('.') or f in known:
                continue
            if f.endswith(('.data', '.json', '.tmp')) and time.time() - os.path.getmtime(os.path.join(DIR, f)) > 600:
                os.remove(os.path.join(DIR, f))
    except Exception:
        pass


# ---- The ad watch's recordings (1.0.7) ----

rec_lock = threading.Lock()
rec_newest = []  # what the newest few files hold (for a check): [{name, bytes, pictures, full, full_size, levels, notes}]


def rec_files():
    """The recordings on the drive, oldest first: [(path, name, bytes)]."""
    out = []
    try:
        days = sorted(d for d in os.listdir(REC_DIR) if re.match(r'^\d{8}$', d))
    except OSError:
        return out
    for d in days:
        folder = os.path.join(REC_DIR, d)
        try:
            names = sorted(n for n in os.listdir(folder) if REC_NAME.match(n))
        except OSError:
            continue
        for n in names:
            path = os.path.join(folder, n)
            try:
                out.append((path, n, os.path.getsize(path)))
            except OSError:
                pass
    return out


def rec_drop(path):
    try:
        os.remove(path)
        folder = os.path.dirname(path)
        if not os.listdir(folder):
            os.rmdir(folder)
        return True
    except OSError:
        return False


def rec_room(need):
    """Makes room for NEED more bytes: within REC_MAX, and the drive kept KEEP_FREE free (the oldest recordings go).
    False if there can't be room (the drive full of what the TVs play)."""
    files = rec_files()
    total = sum(f[2] for f in files)
    while files and total + need > REC_MAX:
        path, _, size = files.pop(0)
        if rec_drop(path):
            total -= size
    free, size = drive.free()
    while size and files and free - need < KEEP_FREE:
        path, _, n = files.pop(0)
        if rec_drop(path):
            free += n
    free, size = drive.free()
    return total + need <= REC_MAX and (not size or free - need >= KEEP_FREE)


def rec_scan(data):
    """What a recording file holds (its records one after another: a byte saying what, the time, then its part)."""
    k = {'pictures': 0, 'full': 0, 'full_size': '', 'levels': 0, 'looks': 0, 'notes': 0}
    i, n = 0, len(data)
    try:
        while i + 9 <= n:
            kind = data[i]
            i += 9
            if kind == ord('F'):
                ln = int.from_bytes(data[i:i + 4], 'big')
                i += 4 + ln
                k['pictures'] += 1
            elif kind == ord('G'):
                w = int.from_bytes(data[i:i + 2], 'big')
                h = int.from_bytes(data[i + 2:i + 4], 'big')
                ln = int.from_bytes(data[i + 4:i + 8], 'big')
                i += 8 + ln
                k['full'] += 1
                k['full_size'] = '%dx%d' % (w, h)
            elif kind == ord('A'):
                i += 2
                k['levels'] += 1
            elif kind == ord('S'):
                bands = data[i + 5] if i + 5 < n else 0
                i += 6 + bands
                k['looks'] += 1
            elif kind == ord('E'):
                ln = int.from_bytes(data[i:i + 2], 'big')
                i += 2 + ln
                k['notes'] += 1
            else:
                break
    except IndexError:
        pass
    k['whole'] = i == n
    return k


def rec_keep(name, data):
    """A TV's minute of recording, kept on the drive (another with the same name gets a number)."""
    m = REC_NAME.match(name or '')
    if not m:
        raise ValueError('not a recording\'s name')
    with rec_lock:
        if not rec_room(len(data)):
            return None
        folder = os.path.join(REC_DIR, m.group(1))
        os.makedirs(folder, exist_ok=True)
        base, path, k = name[:-4], os.path.join(folder, name), 1
        while os.path.exists(path) and k < 100:
            k += 1
            path = os.path.join(folder, '%s-%d.rec' % (base, k))
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, path)
        info = rec_scan(data)
        info.update({'name': os.path.basename(path), 'bytes': len(data)})
        rec_newest.append(info)
        del rec_newest[:-5]
        return info


def rec_summary():
    files = rec_files()
    with rec_lock:
        newest = list(rec_newest)
    return {'files': len(files), 'bytes': sum(f[2] for f in files), 'max': REC_MAX, 'newest': newest,
            'last': [f[1] for f in files[-5:]]}


def rec_list():
    """(1.0.8) Every recording on the drive, oldest first (its name and size), for tuning the ad AI at home."""
    files = rec_files()
    return {'files': [{'name': f[1], 'bytes': f[2]} for f in files], 'bytes': sum(f[2] for f in files)}


def rec_tidy():
    """The drive running low: recordings go first (oldest first), before anything the TVs play."""
    free, size = drive.free()
    if not size or free >= KEEP_FREE:
        return
    with rec_lock:
        for path, _, n in rec_files():
            if rec_drop(path):
                free += n
            if free >= KEEP_FREE:
                break


def forget(it, why):
    with items_lock:
        if items.get(it.id) is it:
            del items[it.id]
    it.drop()
    say('%s: removed (%s)' % (it.name, why))


# ---- On the network ----

CTYPES = {'mkv': 'video/x-matroska', 'mp4': 'video/mp4', 'm4v': 'video/mp4', 'webm': 'video/webm', 'avi': 'video/x-msvideo',
          'ts': 'video/mp2t', 'm2ts': 'video/mp2t', 'mov': 'video/quicktime'}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'HomeMedia/' + VERSION

    def log_message(self, fmt, *args):
        pass  # requests aren't logged (their paths are ids, but nothing a TV sends is kept)

    def allowed(self):
        if private(self.client_address[0]):
            return True
        self.send_error(403)
        return False

    def answer(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self.allowed():
            return
        if self.path.startswith('/files/'):  # (1.3.0) files for the TVs' own apps
            return self.files_get(head=False)
        if self.path == '/status':
            free, total = drive.free()
            with items_lock:
                files = [i.summary() for i in items.values()]
            return self.answer(200, {'version': VERSION, 'drive': {'ready': drive.ok, 'why': drive.why, 'model': drive.model,
                                                                 'free': free, 'size': total}, 'files': files})
        if self.path.startswith('/play/'):
            return self.play(head=False)
        if self.path == '/rec':
            return self.answer(200, rec_summary())
        if self.path == '/rec?all=1':
            return self.answer(200, rec_list())
        if self.path.startswith('/rec/'):
            return self.rec_file()
        if self.path.startswith('/previews/'):
            return self.previews()
        if self.path.startswith('/scene/'):  # (1.3.1) where the scene after a film's credits starts
            iid = self.path[len('/scene/'):].split('?')[0]
            with items_lock:
                it = items.get(iid)
            if it is None or it.gone:
                return self.answer(404, {'error': 'not here'})
            return self.answer(200, finder.answer(it))
        if self.path == '/tv/playing':
            return self.answer(200, gameboard.busy())
        if self.path.startswith('/gameday/'):
            return self.gameday_get()
        if self.path == '/net' or self.path.startswith('/net?'):  # (1.2.5) the home network's drops
            if 'text=1' in self.path.partition('?')[2].split('&'):
                b = netwatch.text().encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Content-Length', str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            return self.answer(200, dict(netwatch.report(), version=VERSION))
        self.answer(404, {'error': 'not here'})

    def gameday_get(self):
        """(1.2.0) Game day's board: GET /gameday/looks?game=KEY&since=N, a game's looks; GET /gameday/pic/N.jpg, one's
        picture; (1.2.4) GET /gameday/found?game=KEY, every TV's finds for a game."""
        path, _, query = self.path[len('/gameday/'):].partition('?')
        if path == 'looks':
            q = urllib.parse.parse_qs(query)
            try:
                return self.answer(200, gameboard.looks((q.get('game') or [''])[0], (q.get('since') or ['0'])[0]))
            except ValueError as e:
                return self.answer(400, {'error': str(e)})
        if path == 'found':  # (1.2.4) every TV's finds for a game
            q = urllib.parse.parse_qs(query)
            try:
                return self.answer(200, gameboard.found_by((q.get('game') or [''])[0]))
            except ValueError as e:
                return self.answer(400, {'error': str(e)})
        m = re.match(r'^pic/(\d{1,12})\.jpg$', path)
        b = gameboard.picture(int(m.group(1))) if m else None
        if b is None:
            return self.answer(404, {'error': 'not here'})
        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def previews(self):
        """(1.1.0) A file's picture previews: GET /previews/<id>[?near=<ms>] says their size and spacing and which are
        made (where he looks, if said, made first); GET /previews/<id>/<n>.jpg is picture n (n x 10 seconds in)."""
        path, _, query = self.path[len('/previews/'):].partition('?')
        parts = path.split('/')
        with items_lock:
            it = items.get(parts[0])
        if it is None or it.gone:
            return self.answer(404, {'error': 'not here'})
        if len(parts) == 1 or parts[1] == '':
            m = re.search(r'(?:^|&)near=(\d{1,10})(?:&|$)', query)
            p = maker.looked(it, int(m.group(1)) if m else None)
            return self.answer(200, p.answer())
        m = re.match(r'^(\d{1,6})\.jpg$', parts[1])
        b = maker.of(it).picture(int(m.group(1))) if m else None
        if b is None:
            return self.answer(404, {'error': 'not made yet'})
        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def rec_file(self):
        """(1.0.7) One recording, as it was sent (for tuning the ad AI at home)."""
        name = self.path[len('/rec/'):]
        m = REC_NAME.match(name)
        path = os.path.join(REC_DIR, m.group(1), name) if m else None
        if not path or not os.path.isfile(path):
            return self.answer(404, {'error': 'not here'})
        size = os.path.getsize(path)
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Content-Length', str(size))
        self.end_headers()
        with open(path, 'rb') as f:
            while True:
                b = f.read(BLOCK)
                if not b:
                    break
                self.wfile.write(b)

    def rec_post(self):
        """(1.0.7) A TV's minute of recording: POST /rec?name=NAME, the file as the body."""
        try:
            n = int(self.headers.get('Content-Length') or -1)
        except ValueError:
            n = -1
        if n < 0 or n > REC_BODY_MAX:
            self.close_connection = True
            return self.answer(413 if n > REC_BODY_MAX else 411, {'error': 'its length'})
        q = urllib.parse.parse_qs(self.path.partition('?')[2])
        name = (q.get('name') or [''])[0]
        data = b''
        left = n
        parts = []
        while left > 0:
            b = self.rfile.read(min(BLOCK, left))
            if not b:
                break
            parts.append(b)
            left -= len(b)
        data = b''.join(parts)
        if left:
            self.close_connection = True
            return self.answer(400, {'error': 'cut short'})
        if not drive.ok:
            return self.answer(503, {'error': 'no drive', 'why': drive.why})
        try:
            info = rec_keep(name, data)
        except ValueError as e:
            return self.answer(400, {'error': str(e)})
        except OSError as e:
            return self.answer(500, {'error': 'not written (%s)' % e.__class__.__name__})
        if info is None:
            return self.answer(507, {'error': 'no room'})
        return self.answer(200, info)

    def do_HEAD(self):
        if not self.allowed():
            return
        if self.path.startswith('/files/'):
            return self.files_get(head=True)
        if self.path.startswith('/play/'):
            return self.play(head=True)
        self.send_response(404)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_POST(self):
        if not self.allowed():
            return
        if self.path.startswith('/rec?') or self.path == '/rec':
            return self.rec_post()
        try:
            n = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            n = -1
        if n < 0 or n > 4 << 20:  # (1.2.0) a look's picture is the biggest a TV sends here
            self.close_connection = True
            return self.answer(413, {'error': 'its length'})
        try:
            body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            if not isinstance(body, dict):
                raise ValueError('not an object')
        except Exception:
            return self.answer(400, {'error': 'not JSON'})
        try:
            if self.path == '/get':
                if not drive.ok:
                    return self.answer(503, {'error': 'no drive', 'why': drive.why})
                return self.answer(200, get(body))
            if self.path == '/done':
                return self.answer(200, done(body))
            if self.path == '/moved_on':
                return self.answer(200, moved_on(body))
            if self.path == '/tv/playing':  # (1.2.0) game day's board
                return self.answer(200, gameboard.tv_playing(body))
            if self.path == '/gameday/claim':
                return self.answer(200, gameboard.claim(body))
            if self.path == '/gameday/look':
                return self.answer(200, gameboard.look(body))
            if self.path == '/gameday/found':  # (1.2.4) what a TV found for a game
                return self.answer(200, gameboard.found(body))
            if self.path == '/net/tv':  # (1.2.5) a TV's own connection dropped (told by Home once it's back)
                return self.answer(200, netwatch.tv_drop(body))
            if self.path == '/test/forget':  # (1.3.3) a check: a file's link let go, as when the app starts again
                return self.answer(200, forget_link(body))
            if self.path == '/scene':  # (1.3.1) where to look for the scene after a film's credits
                iid = str(body.get('id') or '')
                with items_lock:
                    it = items.get(iid)
                if it is None or it.gone:
                    return self.answer(404, {'error': 'not here'})
                lines = body.get('lines')
                a = finder.ask(it, lines if isinstance(lines, list) else [])
                if a is None:
                    raise ValueError('no first line to look for')
                return self.answer(200, a)
        except ValueError as e:
            return self.answer(400, {'error': str(e)})
        self.answer(404, {'error': 'not here'})

    def do_PUT(self):
        """(1.3.0) A file for one of the TVs' own apps, from the PC."""
        if not self.allowed():
            return
        app, name, full = appfiles.split(self.path) if self.path.startswith('/files/') else (None, None, None)
        if not name:
            return self.answer(404 if app is None else 400, {'error': 'not a file name this app keeps'})
        if not drive.ok:
            return self.answer(503, {'error': 'no drive'})
        try:
            length = int(self.headers.get('Content-Length') or '')
        except ValueError:
            return self.answer(411, {'error': 'no length'})
        free, _ = drive.free()
        if free is not None and free < length + (2 << 30):
            return self.answer(507, {'error': 'no room'})
        code, info = appfiles.put(app, name, full, length, self.rfile, self.headers.get('X-SHA256'))
        if code != 200:
            self.close_connection = True
        return self.answer(code, info)

    def do_DELETE(self):
        if not self.allowed():
            return
        app, name, full = appfiles.split(self.path) if self.path.startswith('/files/') else (None, None, None)
        if not name:
            return self.answer(404, {'error': 'not here'})
        return self.answer(*appfiles.delete(app, name, full))

    def files_get(self, head):
        """(1.3.0) An app's index, or one of its files (ranges work, so every jump in a film is instant)."""
        app, name, full = appfiles.split(self.path)
        if app is None:
            return self.answer(404, {'error': 'not here'})
        if not drive.ok:
            return self.answer(503, {'error': 'no drive'})
        if name is None:
            free, _ = drive.free()
            return self.answer(200, {'version': VERSION, 'free': free, 'files': appfiles.listing(app)})
        if not full or not os.path.isfile(full):
            return self.answer(404, {'error': 'not here'})
        size = os.path.getsize(full)
        start, end, partial = 0, size - 1, False
        rng = self.headers.get('Range')
        if rng and size:
            m = re.match(r'bytes=(\d*)-(\d*)', rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                else:
                    start = max(0, size - int(m.group(2)))
                partial = True
            if start >= size or start > end:
                self.send_response(416)
                self.send_header('Content-Range', 'bytes */%d' % size)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
        ext = full.rsplit('.', 1)[-1].lower() if '.' in full else ''
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type', appfilesmod.CTYPES.get(ext, 'application/octet-stream'))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1 if size else 0))
        if partial:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.end_headers()
        if head or not size:
            return
        try:
            with open(full, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    b = f.read(min(BLOCK, left))
                    if not b:
                        break
                    self.wfile.write(b)
                    left -= len(b)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def play(self, head):
        iid = self.path[len('/play/'):].split('?')[0].split('/')[0]
        with items_lock:
            it = items.get(iid)
        if it is None or it.gone:
            return self.answer(404, {'error': 'not here'})
        it.last_used = time.time()
        it.readers += 1
        if not head:
            maker.looked(it)  # (1.1.0) a TV plays it: its picture previews come first
        try:
            try:
                it.wait_size(self.client_alive)
            except (TimeoutError, Gone, BrokenPipeError):
                return self.answer(504, {'error': 'the file hasn\'t started coming in'})
            size = it.size
            start, end = 0, size - 1
            rng = self.headers.get('Range')
            partial = False
            if rng:
                m = re.match(r'bytes=(\d*)-(\d*)', rng.strip())
                if m and (m.group(1) or m.group(2)):
                    if m.group(1):
                        start = int(m.group(1))
                        if m.group(2):
                            end = min(int(m.group(2)), size - 1)
                    else:
                        start = max(0, size - int(m.group(2)))
                    partial = True
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header('Content-Range', 'bytes */%d' % size)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', CTYPES.get(it.ext, 'application/octet-stream'))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            if partial:
                self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
            self.end_headers()
            if head:
                return
            fd = os.open(it.data(), os.O_RDONLY)
            try:
                off = start
                asked = start  # (1.3.2) the drive asked for what the TV reads up to here
                while off <= end:
                    it.wait_for(off, self.client_alive)
                    if off >= asked - READ_AHEAD // 2:
                        asked = read_ahead(fd, it, off, end)
                    c_end = min(((off // CHUNK) + 1) * CHUNK, end + 1)
                    while off < c_end:
                        t0 = time.time()
                        b = os.pread(fd, min(BLOCK, c_end - off), off)
                        took = time.time() - t0
                        if took >= SLOW_READ:
                            pacer.slow(took, it)
                        if not b:
                            raise IOError('short read')
                        self.wfile.write(b)
                        off += len(b)
                    it.last_used = it.read_at = time.time()
                    it.read_pos = off
            finally:
                os.close(fd)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, Gone):
            pass
        except Exception as e:
            say('%s: playing stopped (%s)' % (it.name, type(e).__name__))
        finally:
            it.readers -= 1

    def client_alive(self):
        """(1.0.9) The TV is still there. A TV that gave up on a read hangs up; a read waiting for a part not in yet
        went on waiting for it (a minute at most), and kept the download going there."""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            if not r:
                return True
            return self.connection.recv(1, socket.MSG_PEEK) != b''
        except Exception:
            return False


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 9))  # no packet is sent: it only picks the way out
        return s.getsockname()[0]
    finally:
        s.close()


def announce():
    """On the home network as _homemedia._tcp (mDNS), so the TVs find it; again if its address changes."""
    try:
        from zeroconf import ServiceInfo, Zeroconf
    except ImportError:
        say('no mDNS library: the TVs will need its address')
        return
    zc, ip = None, None
    host = socket.gethostname().split('.')[0] or 'home-media'
    while True:
        try:
            now = lan_ip()
            if now != ip:
                if zc:
                    zc.unregister_all_services()
                    zc.close()
                    zc = None
                ip = now
                zc = Zeroconf(interfaces=[ip])
                info = ServiceInfo('_homemedia._tcp.local.', 'Home media._homemedia._tcp.local.',
                                   addresses=[socket.inet_aton(ip)], port=PORT,
                                   properties={'version': VERSION}, server=host + '.local.')
                zc.register_service(info, allow_name_change=True)
                say('announced on the network at %s:%d' % (ip, PORT))
        except Exception as e:
            say('announcing failed (%s); trying again in a minute' % type(e).__name__)
            ip = None
        time.sleep(60)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """A device hanging up partway (the watchdog does, after its check) isn't news; anything else, said briefly."""
        e = sys.exc_info()[1]
        if not isinstance(e, (ConnectionError, TimeoutError)):
            say('a request failed (%s)' % type(e).__name__)


def stopping(signum, frame):
    """Told to stop (an update, a restart): what's in each file, and what was watched, noted on the drive first (and,
    1.2.5, that it was stopped: the gap in the network's log is said as a stop, not as the Pi losing power)."""
    netwatch.stopped()
    with items_lock:
        all_items = list(items.values())
    for it in all_items:
        it.save(True)
    sys.exit(0)


def main():
    signal.signal(signal.SIGTERM, stopping)
    srv = Server(('0.0.0.0', PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    say('Home media %s, answering on port %d' % (VERSION, PORT))
    if not TEST_ROOT:
        threading.Thread(target=announce, daemon=True).start()
        threading.Thread(target=netwatch.run, name='net', daemon=True).start()  # (1.2.5) the home network's drops
    last_tidy = 0
    while True:  # never gives up: a problem is said in the log and looked at again
        try:
            if drive.check():
                load_items()
                finder.resume()  # (1.3.1) asks from before the app started again
                if time.time() - last_tidy > 600:
                    last_tidy = time.time()
                    tidy()
        except Exception as e:
            say('looking after the drive failed (%s); again in a minute' % type(e).__name__)
        time.sleep(30 if drive.ok else 60)


if __name__ == '__main__':
    main()
