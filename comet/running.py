"""One Comet, running: the one this app came with, or one unpacked in a folder of its own (images.py)."""
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time

import settings

HERE = os.path.dirname(os.path.abspath(__file__))
HEX = re.compile(r'[0-9a-fA-F]{40}')
COUNTER = re.compile(r'^comet_scraper_(requests|torrents)_total\{([^}]*)\} ([0-9.e+]+)', re.M)
SHOWN = re.compile(r'(\d{3,4}p|4k)\s*$', re.I)
UP_S, STOP_S = float(os.environ.get('KEEPER_UP_S', 180)), 12


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Comet:
    """``version``: {id, built, name} and, for one unpacked here, its folder ("folder"), command, env and cwd. ``data``:
    the folder for its database, as it sees it itself ("/data", or "/trial/..." for a try)."""

    def __init__(self, version, data='/data', log=None, nice=0):
        self.version, self.data, self.log, self.nice = version, data, log, nice
        self.root = os.path.join(version['folder'], 'root') if version.get('folder') else None
        self.outside = (self.root or '') + data
        self.process = self.port = None
        self.token, self.begun = secrets.token_hex(16), 0

    def start(self):
        os.makedirs(self.outside, exist_ok=True)
        shutil.rmtree(os.path.join(self.outside, 'counters'), ignore_errors=True)
        self.port = free_port()
        env = {k: v for k, v in os.environ.items() if k not in ('SUPERVISOR_TOKEN', 'HASSIO_TOKEN', 'PYTHONPATH')}
        command, cwd, names = [sys.executable, '-m', 'comet.main'], '/app', os.path.join(HERE, 'names')
        if self.root:
            env = dict(self.version['env'], TZ=os.environ.get('TZ', 'UTC'), HOME='/root')
            os.makedirs(self.root + '/for_home', exist_ok=True)
            for one, to in ((os.path.join(names, 'sitecustomize.py'), '/for_home/sitecustomize.py'),
                            ('/etc/resolv.conf', '/etc/resolv.conf'), ('/etc/hosts', '/etc/hosts')):
                if os.path.lexists(self.root + to):
                    os.unlink(self.root + to)
                shutil.copyfile(one, self.root + to)
            command = [sys.executable, '-I', os.path.join(HERE, 'images.py'), 'enter', self.root, self.version['cwd'],
                       *self.version['command']]
            cwd, names = '/', '/for_home'
        env.update(settings.COMET, FASTAPI_PORT=str(self.port), DATABASE_PATH=self.data + '/comet.db',
                   PUBLIC_API_TOKEN_FILE=self.data + '/public_api_token.txt', PYTHONPATH=names,
                   PROMETHEUS_MULTIPROC_DIR=self.data + '/counters', PROMETHEUS_AUTH_TOKEN=self.token)
        out = open(self.log, 'ab') if self.log else None
        nice = self.nice
        self.process = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                        stderr=subprocess.STDOUT if out else None, start_new_session=True)
        if out:
            out.close()
        if nice:
            try:
                os.setpriority(os.PRIO_PGRP, self.process.pid, nice)
            except OSError:
                pass
        self.begun = time.monotonic()
        return self

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def get(self, path, timeout=4, headers=None):
        """(code, body), or (0, b'') when it doesn't answer."""
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        try:
            c.request('GET', path, headers=headers or {})
            r = c.getresponse()
            return r.status, r.read()
        except (OSError, http.client.HTTPException):
            return 0, b''
        finally:
            c.close()

    def healthy(self, timeout=4):
        return self.get('/health', timeout)[0] == 200

    def settle(self, limit=90):
        """Waits until it's done with what it does as it starts (it reads a big list of anime episodes, for one)."""
        begin, last, calm = time.monotonic(), self.worked(), 0
        while calm < 4 and time.monotonic() - begin < limit and self.alive():
            time.sleep(1)
            now = self.worked()
            calm, last = calm + 1 if now - last < 0.15 else 0, now

    def worked(self):
        """The processor time it and its helpers have used, in seconds."""
        return sum(int(s[11]) + int(s[12]) for _, s in self.family()) / os.sysconf('SC_CLK_TCK')

    def family(self):
        """(pid, what /proc says of it) for it and its helper processes."""
        for pid in os.listdir('/proc'):
            if pid.isdigit():
                try:
                    with open('/proc/%s/stat' % pid) as f:
                        s = f.read().rsplit(')', 1)[1].split()
                except (OSError, IndexError):
                    continue
                if int(s[3]) == self.process.pid:  # its session
                    yield pid, s

    def up(self, limit=UP_S):
        """Whether it answers within this long; how long it took is in ``took``."""
        while self.alive() and time.monotonic() - self.begun < limit:
            if self.healthy(2):
                self.took = time.monotonic() - self.begun
                return True
            time.sleep(0.5)
        return False

    def ask(self, kind, title, limit=60):
        """A title's list, asked as Home asks it: (its entries, how long it took), or (None, ...) without an answer."""
        begin = time.monotonic()
        while (left := limit - (time.monotonic() - begin)) > 0:
            code, body = self.get('%s/stream/%s/%s.json' % (settings.HOME, kind, title), left)
            if code != 200:
                break
            try:
                entries = json.loads(body).get('streams')
            except (ValueError, AttributeError):
                break
            if not isinstance(entries, list):
                break
            if not any(isinstance(e, dict) and e.get('infoHash') for e in entries) and b'in progress' in body:
                time.sleep(1)  # it's still gathering this title for another ask
                continue
            return [e for e in entries if isinstance(e, dict)], time.monotonic() - begin
        return None, time.monotonic() - begin

    def counters(self):
        """{list: [asks, torrents]} since it started, from its own counters; None when they can't be read."""
        code, body = self.get('/metrics', 10, {'Authorization': 'Bearer ' + self.token})
        if code != 200:
            return None
        out = {}
        for what, labels, n in COUNTER.findall(body.decode('utf-8', 'replace')):
            m = re.search(r'scraper="([^"]*)"', labels)
            if m:
                out.setdefault(m.group(1), [0, 0])[what == 'torrents'] += int(float(n))
        return out

    def memory(self):
        """What it and its helper processes hold, in MB (shared parts split between them)."""
        total = 0
        for pid, _ in self.family():
            try:
                with open('/proc/%s/smaps_rollup' % pid) as f:
                    total += int(re.search(r'^Pss:\s+(\d+)', f.read(), re.M).group(1))
            except (OSError, AttributeError):
                continue
        return total >> 10

    def stop(self):
        if self.process is None:
            return
        if self.alive():
            self.process.terminate()
            try:
                self.process.wait(STOP_S)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)  # and whatever helper process is left
        except OSError:
            pass
        self.process.wait()


def measure(comet, titles=settings.KNOWN):
    """Its answers to the known titles: how many torrents, what each says, how long it took; and the memory it holds."""
    out = {'titles': {}, 'memory': 0}
    for kind, title in titles:
        entries, took = comet.ask(kind, title)
        hashes, says = set(), {'name': 0, 'size': 0, 'file': 0, 'resolution': 0}
        for e in entries or ():
            h = str(e.get('infoHash') or '').strip().lower()
            if not HEX.fullmatch(h) or h in hashes:
                continue
            hashes.add(h)
            hints = e.get('behaviorHints') if isinstance(e.get('behaviorHints'), dict) else {}
            says['name'] += bool(str(e.get('description') or '').strip())
            says['size'] += isinstance(hints.get('videoSize'), (int, float)) and hints['videoSize'] > 0
            says['file'] += bool(hints.get('filename'))
            says['resolution'] += bool(SHOWN.search(str(e.get('name') or '').strip()))
        n = len(hashes)
        out['titles'][title] = {'answered': entries is not None, 'n': n, 'took': round(took, 1), 'hashes': hashes,
                                'says': {k: v / n if n else 0 for k, v in says.items()}}
    out['memory'] = comet.memory()
    return out


def why_not(new, old):
    """In a few words, why the new one isn't as good as the old one; '' when it is. Both asked the same just now."""
    words = {'name': 'names', 'size': 'sizes', 'file': 'file names', 'resolution': 'resolutions'}
    both = [(new['titles'][title], o) for title, o in old['titles'].items()]
    if not all(n['answered'] for n, _ in both):
        return 'no answer'
    if not any(n['n'] for n, _ in both):
        return 'no torrents at all'
    for n, o in both:
        if n['n'] < 0.8 * o['n']:
            return 'fewer torrents (%d, was %d)' % (n['n'], o['n'])
    for n, o in both:
        if not o['n']:
            continue
        for what, share in o['says'].items():
            if n['says'][what] < share - 0.15:
                return 'its answers lack %s' % words[what]
        if o['n'] >= 10 and len(n['hashes'] & o['hashes']) < 0.4 * o['n']:
            return 'other torrents than before'
        if n['took'] > max(15, 2.5 * o['took']):
            return 'slower (%.0f s, was %.0f)' % (n['took'], o['took'])
    if new['memory'] > max(1.6 * old['memory'], old['memory'] + 200):
        return 'it takes more memory (%d MB, was %d)' % (new['memory'], old['memory'])
    return ''
