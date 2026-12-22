"""The one address the TVs ask. It hands each ask to the Comet that's running (another version can take over between two
asks, with nothing lost), and answers /updates itself (keeper.py)."""
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOP = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization', 'te', 'trailer', 'transfer-encoding',
       'upgrade'}
START_S, ANSWER_S = 18, 60  # an ask waits this long for a Comet that's just starting (Home waits 20); for an answer


class Front:
    def __init__(self, port, own):
        self.own = own  # own(path, query, method, headers): (code, what) for this app's own answers, or None
        self.port = None  # where the running Comet answers
        self.last = 0  # when a TV last asked for a title
        self.asked = self.failed = 0
        self.bad_row = 0  # how many of the last asks for a title failed, one after another
        self.down = time.monotonic()  # since when nothing runs behind it (None: something does)
        self.up, self.wake = threading.Event(), threading.Event()  # one runs; it couldn't be reached just now
        front = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version, timeout = 'HTTP/1.1', 75

            def log_message(self, *a):
                pass

            def ask(self):
                try:
                    front.answer(self)
                except (OSError, ValueError, http.client.HTTPException):
                    self.close_connection = True  # the TV left, or half an answer came: no more on this connection

            do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_PATCH = ask

        ThreadingHTTPServer.daemon_threads = True
        ThreadingHTTPServer.request_queue_size = 64
        self.server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True, name='front').start()

    def to(self, port):
        """From now on asks go there (None: nothing runs at the moment)."""
        self.port, self.bad_row = port, 0
        self.down = None if port else self.down or time.monotonic()
        (self.up.set if port else self.up.clear)()

    @staticmethod
    def say(h, code, what):
        text = isinstance(what, str)
        b = (what if text else json.dumps(what, ensure_ascii=False)).encode()
        h.send_response(code)
        h.send_header('Content-Type', ('text/plain' if text else 'application/json') + '; charset=utf-8')
        h.send_header('Content-Length', str(len(b)))
        h.end_headers()
        if h.command != 'HEAD':
            h.wfile.write(b)

    def answer(self, h):
        if h.headers.get('Transfer-Encoding'):
            h.close_connection = True
            return self.say(h, 411, 'say how long it is')
        body = h.rfile.read(int(h.headers.get('Content-Length') or 0)) or None
        at = urlsplit(h.path)
        own = self.own(at.path, {k: v[0] for k, v in parse_qs(at.query).items()}, h.command, h.headers)
        if own:
            return self.say(h, *own)
        title, begin = '/stream/' in at.path, time.monotonic()
        if title:
            self.last = time.time()
            self.asked += 1
        headers = {k: v for k, v in h.headers.items() if k.lower() not in HOP}
        while True:
            port, r = self.port, None
            c = http.client.HTTPConnection('127.0.0.1', port or 1, timeout=ANSWER_S)
            try:
                if port:
                    c.request(h.command, h.path, body, headers)
                    r = c.getresponse()
                    break
            except (OSError, http.client.HTTPException):
                self.wake.set()
            c.close()
            # It's starting, or another one is taking over: a moment, then once more.
            if h.command not in ('GET', 'HEAD') or at.path == '/health' or time.monotonic() - begin > START_S:
                break
            time.sleep(0.3)
            self.up.wait(1)
        if title:
            bad = r is None or r.status >= 500
            self.failed += bad
            self.bad_row = self.bad_row + 1 if bad else 0
        if r is None:
            return self.say(h, 503, {'detail': 'Comet isn\'t answering at the moment'})
        try:
            self.hand_over(h, r)
        finally:
            c.close()

    @staticmethod
    def hand_over(h, r):
        h.send_response_only(r.status, r.reason)
        for k, v in r.getheaders():
            if k.lower() not in HOP and k.lower() != 'content-length':
                h.send_header(k, v)
        length, none = r.getheader('Content-Length'), h.command == 'HEAD' or r.status in (204, 304) or r.status < 200
        pieces = length is None and not none
        if length is not None:
            h.send_header('Content-Length', length)
        elif pieces and h.request_version == 'HTTP/1.1':
            h.send_header('Transfer-Encoding', 'chunked')
        elif pieces:
            h.close_connection = True
        h.end_headers()
        chunked = pieces and h.request_version == 'HTTP/1.1'
        while not none and (b := r.read1(65536)):
            h.wfile.write(b'%x\r\n%s\r\n' % (len(b), b) if chunked else b)
        if chunked:
            h.wfile.write(b'0\r\n\r\n')
