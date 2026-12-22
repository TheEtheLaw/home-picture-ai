"""Comet as its makers publish it (ghcr.io/g0ldyy/comet, "latest"): which one is the newest, and a copy of it unpacked
in a folder of its own, whole, so it runs with its own Python and libraries whatever this app came with. Every piece
is checked against its fingerprint, as Docker does.

    python images.py unpack FOLDER             its pieces, in FOLDER/parts, put together as FOLDER/root
    python images.py enter ROOT CWD COMMAND... the command, with ROOT as its whole world
"""
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime

REGISTRY = os.environ.get('COMET_REGISTRY', 'https://ghcr.io')
REPO, TAG = 'g0ldyy/comet', os.environ.get('COMET_TAG', 'latest')
CHANGES = os.environ.get('COMET_CHANGES', 'https://raw.githubusercontent.com/g0ldyy/comet')
INDEX = ('application/vnd.oci.image.index.v1+json', 'application/vnd.docker.distribution.manifest.list.v2+json')
MANIFEST = ('application/vnd.oci.image.manifest.v1+json', 'application/vnd.docker.distribution.manifest.v2+json')
ARCH = {'aarch64': 'arm64', 'x86_64': 'amd64'}.get(platform.machine(), platform.machine())
MOST = 2 << 30  # an image bigger than this isn't taken


class Bad(Exception):
    """What came isn't what it should be, in a few words."""


class _Away(urllib.request.HTTPRedirectHandler):
    """The registry hands its files out from another server, by a link of their own: its pass isn't sent there."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and new.host != req.host:
            new.remove_header('Authorization')
        return new


_open = urllib.request.build_opener(_Away).open


class Registry:
    def __init__(self):
        self.headers = {'User-Agent': 'home-comet'}
        if REGISTRY.startswith('https://ghcr.io'):
            with _open('%s/token?service=ghcr.io&scope=repository:%s:pull' % (REGISTRY, REPO), timeout=30) as r:
                self.headers['Authorization'] = 'Bearer ' + json.load(r)['token']

    def ask(self, what, accept=None):
        h = dict(self.headers)
        if accept:
            h['Accept'] = ', '.join(accept)
        return _open(urllib.request.Request('%s/v2/%s/%s' % (REGISTRY, REPO, what), headers=h), timeout=60)

    def read(self, kind, digest, accept=None):
        """A small piece (a list or settings), checked."""
        with self.ask('%s/%s' % (kind, digest), accept) as r:
            b = r.read(8 << 20)
        if digest.startswith('sha256:') and hashlib.sha256(b).hexdigest() != digest[7:]:
            raise Bad('a piece came damaged')
        return b


def when(text):
    """2026-11-18T10:37:40Z (or with parts of a second) as a time; 0 when it can't be read."""
    m = re.match(r'(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)', text or '')
    try:
        return datetime.fromisoformat('%sT%s+00:00' % m.groups()).timestamp() if m else 0
    except ValueError:
        return 0


def newest(registry=None):
    """What "latest" is now: its fingerprint, when it was made, how it's started and its pieces."""
    registry = registry or Registry()
    index = registry.read('manifests', TAG, INDEX + MANIFEST)
    top = json.loads(index)
    out = {'id': 'sha256:' + hashlib.sha256(index).hexdigest()}
    if 'manifests' in top:
        mine = [m for m in top['manifests'] if (m.get('platform') or {}).get('architecture') == ARCH
                and (m.get('platform') or {}).get('os') == 'linux']
        if not mine:
            raise Bad('not made for this Pi (%s) any more' % ARCH)
        top = json.loads(registry.read('manifests', mine[0]['digest'], MANIFEST))
    c = json.loads(registry.read('blobs', top['config']['digest']))
    run = c.get('config') or {}
    env = dict(e.split('=', 1) for e in run.get('Env') or [] if '=' in e)
    out['parts'] = [{'digest': p['digest'], 'size': p['size'], 'type': p.get('mediaType', '')} for p in top['layers']]
    out['command'] = (run.get('Entrypoint') or []) + (run.get('Cmd') or [])
    out['env'], out['cwd'] = env, run.get('WorkingDir') or '/'
    labels = run.get('Labels') or {}
    out['commit'] = env.get('COMET_COMMIT_HASH') or labels.get('org.opencontainers.image.revision') or ''
    out['built'] = when(env.get('COMET_BUILD_DATE')) or when(c.get('created'))
    if not out['command'] or not out['built']:
        raise Bad('it doesn\'t say how it\'s started, or when it was made')
    return out


def number(commit):
    """Its version's number, from its makers' list of changes at that point; '' when it can't be told."""
    if not re.fullmatch(r'[0-9a-f]{7,40}', commit or ''):
        return ''
    try:
        with _open('%s/%s/CHANGELOG.md' % (CHANGES, commit), timeout=20) as r:
            m = re.search(r'^## \[?v?(\d+\.\d+\.\d+)', r.read(4000).decode('utf-8', 'replace'), re.M)
            return m.group(1) if m else ''
    except (OSError, ValueError):
        return ''


def bring(what, folder, say=print):
    """Its pieces downloaded and put together in a new folder; the folder counts only once its "ready" file is there."""
    shutil.rmtree(folder, ignore_errors=True)
    parts = os.path.join(folder, 'parts')
    os.makedirs(parts)
    size = sum(p['size'] for p in what['parts'])
    if size > MOST:
        raise Bad('far bigger than it should be (%d MB)' % (size >> 20))
    free = shutil.disk_usage(folder).free
    if free < 5 * size + (300 << 20):  # unpacked it's about four times that
        raise Bad('not enough room on the Pi (%d MB free)' % (free >> 20))
    begin, registry = time.monotonic(), Registry()
    for i, p in enumerate(what['parts']):
        path = os.path.join(parts, '%03d' % i)
        for last in (False, False, True):
            try:
                _part(registry, p, path)
                break
            except (OSError, Bad) as e:
                if last:
                    raise
                say('piece %d of %d: %s: once more' % (i + 1, len(what['parts']), e))
                time.sleep(5)
                registry = Registry()
    say('%d MB downloaded in %.0f s' % (size >> 20, time.monotonic() - begin))
    with open(os.path.join(folder, 'parts.json'), 'w') as f:
        json.dump(what['parts'], f)
    begin = time.monotonic()
    done = subprocess.run([sys.executable, '-I', os.path.abspath(__file__), 'unpack', folder], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=1800)
    if done.returncode:
        say('  ' + '\n  '.join(done.stdout.strip().split('\n')[-5:]))
        raise Bad('it couldn\'t be unpacked')
    shutil.rmtree(parts, ignore_errors=True)
    say('unpacked in %.0f s' % (time.monotonic() - begin))
    with open(os.path.join(folder, 'version.json.new'), 'w') as f:
        json.dump({k: v for k, v in what.items() if k != 'parts'}, f)
    os.replace(os.path.join(folder, 'version.json.new'), os.path.join(folder, 'version.json'))


def _part(registry, p, path):
    h, n = hashlib.sha256(), 0
    with registry.ask('blobs/' + p['digest']) as r, open(path, 'wb') as f:
        while b := r.read(1 << 20):
            h.update(b)
            n += len(b)
            f.write(b)
    if 'sha256:' + h.hexdigest() != p['digest']:
        raise Bad('it came damaged (%d of %d bytes)' % (n, p['size']))


# ---- in a process of its own, with the new folder as its whole world: nothing in the pieces can reach outside it ----

def unpack(folder):
    try:
        os.nice(15)
    except OSError:
        pass
    with open(os.path.join(folder, 'parts.json')) as f:
        parts = json.load(f)
    files = [(p, open(os.path.join(folder, 'parts', '%03d' % i), 'rb')) for i, p in enumerate(parts)]
    zstd = _zstd() if any('zstd' in p['type'] for p in parts) else None
    root = os.path.join(folder, 'root')
    os.makedirs(root)
    os.chroot(root)
    os.chdir('/')
    os.umask(0o022)
    for p, f in files:
        kind = p['type']
        packed = zstd(f) if 'zstd' in kind else gzip.open(f) if 'gzip' in kind else f
        with tarfile.open(fileobj=packed, mode='r|') as t:
            _layer(t)
    for d, mode in (('/data', 0o755), ('/trial', 0o755), ('/for_home', 0o755), ('/proc', 0o555), ('/dev/shm', 0o1777),
                    ('/tmp', 0o1777)):
        os.makedirs(d, exist_ok=True)
        os.chmod(d, mode)
    for name, minor in (('null', 3), ('zero', 5), ('full', 7), ('random', 8), ('urandom', 9)):
        path = '/dev/' + name
        if not os.path.lexists(path):
            try:
                os.mknod(path, 0o666 | stat.S_IFCHR, os.makedev(1, minor))
            except OSError:
                if name == 'null':
                    open(path, 'w').close()  # an empty file does for reading; next to nothing is written there


def _zstd():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib'))
    try:
        import zstandard
        return lambda f: zstandard.ZstdDecompressor().stream_reader(f)
    except ImportError:
        raise SystemExit('packed in a way this app can\'t open (zstd)')


def _layer(tar):
    """One piece over the ones before it: its files, and what it takes away (.wh. names)."""
    mine = set()
    for m in tar:
        folder, base = os.path.split(os.path.normpath('/' + m.name))
        if not base:
            continue
        folder = os.path.realpath(folder)  # a link in between leads on, inside this folder's own world
        name = os.path.join(folder, base)
        if base == '.wh..wh..opq':  # what was in this folder before goes
            for one in os.listdir(folder) if os.path.isdir(folder) else ():
                if os.path.join(folder, one) not in mine:
                    _gone(os.path.join(folder, one))
            continue
        if base.startswith('.wh.'):
            _gone(os.path.join(folder, base[4:]))
            continue
        os.makedirs(folder, exist_ok=True)
        kept = m.isdir() and os.path.isdir(name) and not os.path.islink(name)
        if os.path.lexists(name) and not kept:
            _gone(name)
        while folder != '/' and folder not in mine:
            mine.add(folder)
            folder = os.path.dirname(folder)
        mine.add(name)
        if m.isdev() and not m.isfifo():
            continue
        tar.extract(m, '/', numeric_owner=True, filter='fully_trusted')


def _gone(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.unlink(path)


def enter(root, cwd, command):
    os.chroot(root)
    os.chdir(cwd)
    os.execvp(command[0], command)


if __name__ == '__main__':
    if sys.argv[1] == 'unpack':
        unpack(sys.argv[2])
    elif sys.argv[1] == 'enter':
        enter(sys.argv[2], sys.argv[3], sys.argv[4:])
