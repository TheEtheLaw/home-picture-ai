"""Home TV apps: keeps Home's own program for the Samsung TV's apps running on the Pi.

The program itself isn't here (this repository is public and has nothing private in it). It comes from the home network,
signed: the first key that signs one is kept, and from then on only packages signed with that key are taken.

This part's own address is port 8770 (the TV's apps talk to the program itself, on 8769):
  GET  /status    how things are (which version runs, the key's mark, the box to seal private things for)
  GET  /log       the last lines of what happened here
  POST /install   a package (a zip), signed: it takes the place of the one that runs, once the TV isn't using it
  POST /give      something private for the program, sealed for this Pi's box and signed: handed over as it came
"""
import base64
import collections
import hashlib
import http.server
import ipaddress
import json
import os
import re
import shutil
import signal
import socketserver
import subprocess
import threading
import time
import urllib.request
import zipfile

VERSION = os.environ.get('BUILD_VERSION', 'test')
DATA = os.environ.get('TV_DATA', '/data')
PORT = int(os.environ.get('TV_RUNNER_PORT', '8770'))
APP_PORT = int(os.environ.get('TV_PORT', '8769'))
APP, NEW, OLD, HOME = (os.path.join(DATA, n) for n in ('app', 'app.new', 'app.old', 'home'))
SIGNER, BOX, BAD = os.path.join(DATA, 'signer.pem'), os.path.join(DATA, 'box.der'), os.path.join(DATA, 'bad.txt')
MOST = 200 << 20

LOG = collections.deque(maxlen=400)
LOCK = threading.Lock()
proc = None
started = 0.0
wanted = threading.Event()
quick_ends = 0
given = 0.0


def say(s):
    line = time.strftime('%m-%d %H:%M:%S ') + s
    LOG.append(line)
    print(line, flush=True)


def ram_mb():
    try:
        with open('/proc/meminfo') as f:
            return int(f.readline().split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return 2048


def version(d=APP):
    try:
        with open(os.path.join(d, 'version.txt'), encoding='utf-8') as f:
            return f.read().strip()[:60]
    except OSError:
        return None


def openssl(*a, data=None):
    return subprocess.run(['openssl', *a], input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)


def box_public():
    """The key things for this Pi are sealed with (its own half never leaves here)."""
    if not os.path.exists(BOX):
        r = openssl('genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048')
        if r.returncode or not r.stdout:
            return None
        r = openssl('pkcs8', '-topk8', '-nocrypt', '-outform', 'DER', data=r.stdout)  # (as Java reads one)
        if r.returncode or not r.stdout:
            return None
        with open(BOX + '.tmp', 'wb') as f:
            f.write(r.stdout)
        os.chmod(BOX + '.tmp', 0o600)
        os.replace(BOX + '.tmp', BOX)
    with open(BOX, 'rb') as f:
        r = openssl('pkey', '-inform', 'DER', '-pubout', '-outform', 'DER', data=f.read())
    return base64.b64encode(r.stdout).decode() if r.stdout else None


def pem(key_b64):
    raw = base64.b64decode(key_b64, validate=True)
    if not 60 <= len(raw) <= 600:
        raise ValueError('not a key')
    b = base64.b64encode(raw).decode()
    return '-----BEGIN PUBLIC KEY-----\n' + '\n'.join(b[i:i + 64] for i in range(0, len(b), 64)) + '\n-----END PUBLIC KEY-----\n'


def mark(p):
    return hashlib.sha256(p.encode()).hexdigest()[:12]


def signed(headers, path):
    """Whether this body is signed with the key that's kept (or is the first signed one: its key is kept then)."""
    try:
        key, sig = pem(headers.get('X-Key', '')), base64.b64decode(headers.get('X-Sign', ''), validate=True)
    except (ValueError, TypeError):
        return 'no signature'
    if os.path.exists(SIGNER):
        with open(SIGNER, encoding='utf-8') as f:
            if f.read() != key:
                return 'another key than the one kept here'
    kf, sf = os.path.join(DATA, 'try.pem'), os.path.join(DATA, 'try.sig')
    with open(kf, 'w', encoding='utf-8') as f:
        f.write(key)
    with open(sf, 'wb') as f:
        f.write(sig)
    try:
        if openssl('dgst', '-sha256', '-verify', kf, '-signature', sf, path).returncode:
            return 'the signature is wrong'
        if not os.path.exists(SIGNER):
            os.replace(kf, SIGNER)
            say('the key that signs what comes here is kept: ' + mark(key))
        return None
    finally:
        for x in (kf, sf):
            if os.path.exists(x):
                os.remove(x)


def bad():
    """The version that kept ending here, if one did (not taken again by itself)."""
    try:
        with open(BAD, encoding='utf-8') as f:
            return f.read().strip()
    except OSError:
        return None


def unpack(path, asked):
    """The package opened beside the one that runs; an error's words, or None."""
    shutil.rmtree(NEW, ignore_errors=True)
    with zipfile.ZipFile(path) as z:
        total = 0
        for i in z.infolist():
            n = i.filename
            if n.startswith('/') or '\\' in n or '..' in n.split('/'):
                return 'a file outside its own place'
            total += i.file_size
        if total > 600 << 20:
            return 'too big'
        z.extractall(NEW)
    if not os.path.exists(os.path.join(NEW, 'lib', 'android-tv.jar')) or not version(NEW):
        shutil.rmtree(NEW, ignore_errors=True)
        return "not Home's program"
    v = version(NEW)
    if not asked and v in (bad(), version()):
        shutil.rmtree(NEW, ignore_errors=True)
        return 'that version runs already' if v == version() else 'that version kept ending here'
    return None


def in_use():
    """The TV has one of the apps on its screen now."""
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d/status' % APP_PORT, timeout=3) as r:
            return bool(json.load(r).get('on'))
    except Exception:
        return False


def stop():
    p = proc
    if p is None or p.poll() is not None:
        return
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(12)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(5)


def swapper():
    """A new package goes in when the TV isn't using the one that runs (at once when it's asked to)."""
    again = False
    while True:
        wanted.wait(20)
        now = wanted.is_set()
        wanted.clear()
        if not os.path.isdir(NEW) or not version(NEW):
            # The one that runs went in at once, without its ready-made classes: made now, and used from a start of its own.
            again = os.path.isdir(APP) and ready_made(APP) or again
            if again and time.time() - max(started, given) > 90 and not in_use():  # (not while it takes in what the PC gave)
                again = False
                say('started again with its classes ready made')
                with LOCK:
                    stop()
            continue
        if not now:
            ready_made(NEW)
            if in_use():
                continue
        with LOCK:
            v = version(NEW)
            stop()
            shutil.rmtree(OLD, ignore_errors=True)
            if os.path.isdir(APP):
                os.replace(APP, OLD)
            os.replace(NEW, APP)
            say('version %s is in' % v)


def heap(ram):
    """What the program's own memory may grow to: it lives in about a tenth of it; the rest of the Pi is others'."""
    return max(420, min(760, ram * 30 // 100))


def java(d, *more):
    """Java for the program in d, with what every run of it (and its ready-made classes) must have the same."""
    first = 'android-tv.jar'
    jars = [first] + sorted(n for n in os.listdir(os.path.join(d, 'lib')) if n.endswith('.jar') and n != first)
    return ['java', *more, '-XX:+UseG1GC', '--add-opens', 'java.base/java.lang=ALL-UNNAMED', '-cp', ':'.join('lib/' + n for n in jars)]


def ready_made(d):
    """The program's classes, read and checked once and kept beside it in a file Java maps as it is: a start, and every
    screen's first time, take a good part less. Made with what the Pi has to spare; without it all works the same."""
    names, out, new = (os.path.join(d, n) for n in ('classes.lst', 'start.jsa', 'new.jsa'))
    if not os.path.exists(names) or os.path.exists(out):
        return False
    t = time.time()
    try:
        r = subprocess.run(['nice', '-n', '19'] + java(d, '-Xmx420m', '-Xshare:dump', '-XX:SharedClassListFile=classes.lst', '-XX:SharedArchiveFile=new.jsa'),
                           cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1200)
        ok = r.returncode == 0 and os.path.exists(new)
        if ok:
            os.replace(new, out)
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    if not ok:
        os.replace(names, names + '.no')  # (not tried again for this version)
    say('version %s: its classes %s (%d s)' % (version(d), 'are ready made' if ok else 'could not be ready made', time.time() - t))
    return ok


def runner():
    """The program, started again whenever it ends; one that keeps ending right after it went in gives way to the last."""
    global proc, started, quick_ends
    os.makedirs(HOME, exist_ok=True)
    told = False
    while True:
        with LOCK:
            v = version()
            if v:
                ram = ram_mb()
                made = os.path.exists(os.path.join(APP, 'start.jsa'))
                cmd = java(APP, '-Xss4m', '-Xms96m', '-Xmx%dm' % heap(ram), '-XX:MaxGCPauseMillis=40', '-XX:+ExitOnOutOfMemoryError',
                           '-XX:G1PeriodicGCInterval=180000', '-XX:MinHeapFreeRatio=10', '-XX:MaxHeapFreeRatio=40',  # (what it doesn't use goes back to the Pi)
                           *(['-XX:SharedArchiveFile=start.jsa'] if made else []), '-Xlog:cds=off', '-Xlog:cds+dynamic=off',
                           '-Djava.awt.headless=true', '-Dtv.box=' + BOX) + ['com.ethan.tv.Main', '.', HOME, str(APP_PORT)]
                proc = subprocess.Popen(cmd, cwd=APP, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=dict(os.environ, MALLOC_ARENA_MAX='2'))
                started = time.time()
                p = proc
                threading.Thread(target=errors, args=(p,), daemon=True).start()
                say('version %s starts (memory up to %d MB of %d)' % (v, heap(ram), ram))
        if not v:
            if not told:
                told = True
                say("waiting for Home's program (it comes from the PC)")
            time.sleep(2)
            continue
        told = False
        code = p.wait()
        ran = time.time() - started
        say('version %s ended (%s) after %d s' % (v, code, ran))
        quick_ends = quick_ends + 1 if ran < 60 and code not in (0, 143, -15) else 0
        if quick_ends >= 3 and os.path.isdir(OLD) and version(OLD):
            with LOCK:
                say('it keeps ending: back to version %s' % version(OLD))
                with open(BAD, 'w', encoding='utf-8') as f:
                    f.write(v)
                gone = os.path.join(DATA, 'app.bad')
                shutil.rmtree(gone, ignore_errors=True)
                os.replace(APP, gone)
                os.replace(OLD, APP)
                quick_ends = 0
        time.sleep(1 if ran > 60 else 3)


def errors(p):
    for b in p.stderr:
        s = b.decode('utf-8', 'replace').rstrip()
        if s and 'Picked up' not in s:
            say('java: ' + s[:300])


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def parse_request(self):
        # Only the home network's own devices are answered.
        a = ipaddress.ip_address(self.client_address[0].split('%')[0])
        a = getattr(a, 'ipv4_mapped', None) or a
        if not (a.is_private or a.is_loopback or a.is_link_local):
            self.close_connection = True
            return False
        return super().parse_request()

    def answer(self, code, body, kind='application/json'):
        b = body if isinstance(body, bytes) else (json.dumps(body) if not isinstance(body, str) else body).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(b)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        p = self.path.split('?')[0]
        if p == '/status':
            key = None
            if os.path.exists(SIGNER):
                with open(SIGNER, encoding='utf-8') as f:
                    key = mark(f.read())
            self.answer(200, {'runner': VERSION, 'app': version(), 'waiting': version(NEW), 'running': proc is not None and proc.poll() is None,
                              'up_s': int(time.time() - started) if proc is not None else 0, 'signer': key, 'box': box_public(), 'ram_mb': ram_mb(), 'cpus': os.cpu_count()})
        elif p == '/log':
            self.answer(200, '\n'.join(LOG) + '\n', 'text/plain; charset=utf-8')
        elif p == '/':
            self.answer(200, 'Home TV apps: version %s runs.\n' % version() if version() else "Home TV apps: waiting for Home's program from the PC.\n", 'text/plain; charset=utf-8')
        else:
            self.answer(404, {'error': 'not here'})

    def do_POST(self):
        global given
        p, _, q = self.path.partition('?')
        n = int(self.headers.get('Content-Length') or 0)
        if p not in ('/install', '/give') or not 0 < n <= (MOST if p == '/install' else 1 << 20):
            self.close_connection = True
            self.answer(404, {'error': 'not taken'})
            return
        path = os.path.join(DATA, 'in-%d' % threading.get_ident())
        try:
            with open(path, 'wb') as f:
                left = n
                while left:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b:
                        raise OSError('cut short')
                    f.write(b)
                    left -= len(b)
            why = signed(self.headers, path)
            if why is None and p == '/install':
                asked = bool(re.search(r'\bnow=1\b', q))
                why = unpack(path, asked)
                if why is None:
                    say('version %s came' % version(NEW))
                    if asked or not version():
                        wanted.set()
            elif why is None:
                os.makedirs(HOME, exist_ok=True)
                os.replace(path, os.path.join(HOME, 'give.bin'))
                given = time.time()
                say('something for the program came, sealed')
            if why:
                say('%s refused: %s' % (p, why))
                self.answer(403, {'error': why})
            else:
                self.answer(200, {'ok': True, 'version': version(NEW) or version()})
        except (OSError, zipfile.BadZipFile) as e:
            self.close_connection = True
            say('%s: %s' % (p, e))
            self.answer(400, {'error': str(e)[:200]})
        finally:
            if os.path.exists(path):
                os.remove(path)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    os.makedirs(DATA, exist_ok=True)
    say('Home TV apps %s' % VERSION)
    if not os.path.isdir(APP) and os.path.isdir(OLD):
        os.replace(OLD, APP)  # (a stop in the middle of putting one in)
    box_public()
    threading.Thread(target=runner, daemon=True).start()
    threading.Thread(target=swapper, daemon=True).start()

    def bye(*_):
        stop()
        os._exit(0)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    Server(('0.0.0.0', PORT), Handler).serve_forever()


if __name__ == '__main__':
    main()
