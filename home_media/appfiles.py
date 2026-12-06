"""(1.3.0) Files for the TVs' own apps: an app's films, recordings and pictures, put on this app's drive from the PC
(PUT, the home network only) and played to the TVs from there, with every jump instant (ranges), as Home's files are.
Each app has its own folder in app-files/ on the drive; each file's size and SHA-256 are kept in that folder's index,
so the PC can tell what's already here and resend only what's missing or changed. The app's own clean-ups never touch
app-files/: they look only at home-media/ and home-recordings/.

GET    /files/<app>/            the app's index: {"files": {name: {size, sha256, time}}, "free": bytes}
GET    /files/<app>/<name>      a file (Range works); HEAD the same without the body
PUT    /files/<app>/<name>      a file from the PC; an X-SHA256 header, when sent, must match what came in
DELETE /files/<app>/<name>      a file the app doesn't use any more
"""
import hashlib
import json
import os
import re
import threading
import time
import urllib.parse

SEG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._,()&'+-]{0,150}$")
APP = re.compile(r'^[a-z0-9][a-z0-9-]{0,40}$')
CTYPES = {'mp4': 'video/mp4', 'm4v': 'video/mp4', 'mp3': 'audio/mpeg', 'm4a': 'audio/mp4', 'wav': 'audio/wav',
          'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'webp': 'image/webp',
          'json': 'application/json', 'vtt': 'text/vtt; charset=utf-8', 'txt': 'text/plain; charset=utf-8',
          'pdf': 'application/pdf'}
BLOCK = 256 << 10
INDEX = '.index.json'


class AppFiles:
    def __init__(self, mount):
        self.root = os.path.join(mount, 'app-files')
        self.lock = threading.Lock()
        self.indexes = {}

    def split(self, path):
        """'/files/<app>/<name...>' -> (app, name, full path), or Nones when the name isn't allowed."""
        rest = urllib.parse.unquote(path.split('?')[0][len('/files/'):])
        parts = [p for p in rest.split('/') if p]
        if not parts or not APP.match(parts[0]):
            return None, None, None
        app, segs = parts[0], parts[1:]
        if len(segs) > 6 or any(s in ('.', '..') or not SEG.match(s) or s.endswith('.part') for s in segs):
            return None, None, None
        name = '/'.join(segs)
        return app, name or None, (os.path.join(self.root, app, *segs) if segs else None)

    def _index(self, app):
        ix = self.indexes.get(app)
        if ix is None:
            p = os.path.join(self.root, app, INDEX)
            ix = {}
            for cand in (p, p + '.bak'):
                try:
                    with open(cand) as f:
                        ix = json.load(f)
                    break
                except Exception:
                    continue
            self.indexes[app] = ix
        return ix

    def _save(self, app):
        d = os.path.join(self.root, app)
        p = os.path.join(d, INDEX)
        tmp = p + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.indexes[app], f, separators=(',', ':'))
            f.flush()
            os.fsync(f.fileno())
        if os.path.exists(p):
            os.replace(p, p + '.bak')
        os.replace(tmp, p)

    def listing(self, app):
        with self.lock:
            ix = dict(self._index(app))
        # only files that are really there (a name in the index whose file went is left out)
        return {k: v for k, v in ix.items() if os.path.isfile(os.path.join(self.root, app, *k.split('/')))}

    def put(self, app, name, full, length, rfile, want):
        os.makedirs(os.path.dirname(full), exist_ok=True)
        tmp = full + '.part'
        h = hashlib.sha256()
        left = length
        try:
            with open(tmp, 'wb') as f:
                while left > 0:
                    b = rfile.read(min(BLOCK, left))
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    left -= len(b)
                f.flush()
                os.fsync(f.fileno())
            if left:
                raise IOError('short')
            sha = h.hexdigest()
            if want and want.strip().lower() != sha:
                os.remove(tmp)
                return 422, {'error': 'the file changed on the way (SHA-256)', 'sha256': sha}
            os.replace(tmp, full)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            return 400, {'error': 'the file didn\'t all arrive'}
        with self.lock:
            self._index(app)[name] = {'size': length, 'sha256': sha, 'time': int(time.time())}
            self._save(app)
        return 200, {'ok': True, 'name': name, 'size': length, 'sha256': sha}

    def delete(self, app, name, full):
        try:
            os.remove(full)
        except FileNotFoundError:
            pass
        with self.lock:
            if self._index(app).pop(name, None) is not None:
                self._save(app)
        return 200, {'ok': True}
