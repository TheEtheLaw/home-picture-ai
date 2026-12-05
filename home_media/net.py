"""
(1.2.5) The home network's drops, told apart. A router's own log starts over when it restarts, so it can't say why the
internet went out; the Pi, always on, can. Every 10 seconds it looks at three things, in order:

  its own connection   the way out its default route takes (cable or Wi-Fi): up or down;
  the router           the address that route goes through: does it answer (a ping)?
  the internet         two well-known addresses outside, by number (no name to look up): does either answer?

and, when the router's UPnP answers, when the router's internet connection began (GetStatusInfo's uptime), every ten
minutes and after every drop: it starts over when the router restarts, or when its connection to the modem does.

Each drop is one line, said in the app's log and kept in /data/net.json (the last 120 days):
  the router didn't answer: it restarted (its internet connection began anew in the meantime), or it stayed on (then
      the Wi-Fi between them stopped working, or the router was busy or stuck);
  the internet was out with the router answering: the router's connection to the modem started over (the modem
      restarted, or the cable between them), or it didn't (the modem's line, or the provider);
  the router's internet connection started over with no drop seen here (back within 20 seconds);
  this Pi's own connection was down;
  a TV's own connection was down (POST /net/tv, told by Home once it's back), and whether the router answered the Pi
      all the while (then it was that TV's link) or was out too;
  the app wasn't running for a while (stopped for an update or a restart, or without warning: the Pi lost power).

  GET  /net          what's watched now, and the drops, newest first ({"now", "drops", "events"});
  GET  /net?text=1   the same as lines of text;
  POST /net/tv       {tv, name, kind: "wifi"|"cable", lost, back (ms since 1970), why}: a TV's own drop.

Only whether things answered is kept: no address of the home network or outside, and no device's hardware address.
"""
import json
import os
import re
import socket
import struct
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

STEP = 10                  # seconds between looks
MISSES = 2                 # looks in a row without an answer before it counts as a drop (from the first)
OUTSIDE = (('1.1.1.1', 443), ('8.8.8.8', 443))  # two well-known addresses outside, by number
UPNP_EVERY = 600           # the router's internet connection's start read this often
UPNP_WAIT = 300            # after a drop, its UPnP is asked for this long (it starts after the rest of the router)
MOVED = 30                 # the connection's start this much later than last read: it started over
KEEP_DAYS = 120
KEEP_MAX = 5000
SEEN_EVERY = 60            # the app notes it's running this often (a longer gap is said when it starts again)
GAP = 150
TV = re.compile(r'^[A-Za-z0-9._-]{1,60}$')
NAME = re.compile(r"^[A-Za-z0-9 ()'.,_-]{1,40}$")
WHY = re.compile(r'^[A-Za-z0-9 :._-]{0,60}$')
ROUTE = '/proc/net/route'
SYS_NET = '/sys/class/net'


# ---- Words ----

def clock_text(t):
    return time.strftime('%H:%M:%S', time.localtime(t))


def day_text(t):
    return time.strftime('%a %b %d', time.localtime(t))


def length(s):
    s = int(round(max(0, s)))
    if s < 60:
        return '%d s' % s
    if s < 3600:
        return '%d min %d s' % (s // 60, s % 60)
    return '%d h %d min' % (s // 3600, (s % 3600) // 60)


def words(e):
    """The line a drop is said and kept as."""
    k, a, b = e['kind'], e['from'], e.get('to', e['from'])
    when = '%s %s to %s' % (day_text(a), clock_text(a), clock_text(b)) if day_text(a) == day_text(b) else \
        '%s %s to %s %s' % (day_text(a), clock_text(a), day_text(b), clock_text(b))
    n = length(b - a)
    began = e.get('began')
    if k == 'router':
        if e.get('restarted') is True:
            return '%s: the router didn\'t answer for %s: it restarted (its internet connection began again at %s)' % (
                when, n, clock_text(began))
        if e.get('restarted') is False:
            side = 'the Wi-Fi between this Pi and the router stopped working' if e.get('way') == 'Wi-Fi' else \
                'it stayed on but stopped answering (busy or stuck)'
            return '%s: the router didn\'t answer for %s, without restarting (connected since %s %s): %s' % (
                when, n, day_text(began), clock_text(began), side)
        return '%s: the router didn\'t answer for %s (whether it restarted isn\'t known: its UPnP didn\'t answer)' % (
            when, n)
    if k == 'internet':
        if e.get('reconnected') is True:
            return ('%s: the internet was out for %s with the router on: its connection to the modem started over at %s '
                    '(the modem restarted, or the cable between them)') % (when, n, clock_text(began))
        if e.get('reconnected') is False:
            return ('%s: the internet was out for %s with the router on and still connected to the modem: the modem\'s '
                    'line or the provider') % (when, n)
        return '%s: the internet was out for %s with the router on' % (when, n)
    if k == 'wan':
        return ('%s %s: the router\'s internet connection started over (no drop seen here: it was back within %d s)'
                % (day_text(a), clock_text(a), STEP * MISSES))
    if k == 'pi':
        return '%s: this Pi\'s own connection (%s) was down for %s' % (when, e.get('way') or 'its network', n)
    if k == 'tv':
        router = 'the router was out then too' if e.get('router') == 'out' else \
            'the router answered the Pi all the while: the TV\'s own link'
        why = (', ' + e['why']) if e.get('why') else ''
        return '%s: %s\'s own connection (%s%s) was down for %s (%s)' % (when, e.get('name') or e.get('tv'), e.get('way'),
                                                                        why, n, router)
    if k == 'gap':
        how = 'it was stopped (an update, or Home Assistant restarting)' if e.get('stopped') else \
            'it stopped without warning (the Pi lost power or restarted)'
        return '%s: the app wasn\'t running for %s, so drops then weren\'t seen: %s' % (when, n, how)
    return '%s: %s' % (when, k)


# ---- What the Pi looks at ----

def checksum(b):
    if len(b) % 2:
        b += b'\0'
    s = sum(struct.unpack('!%dH' % (len(b) // 2), b))
    s = (s >> 16) + (s & 0xFFFF)
    s += s >> 16
    return ~s & 0xFFFF


def tcp_answers(host, port, timeout, refused=True):
    """Whether a device answers a connection: taken counts; turned away counts when asked of the device itself (it's
    there), not when asked of the outside (something on the way could have turned it away); nothing in time doesn't."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect((host, port))
        return True
    except ConnectionRefusedError:
        return refused
    except OSError:
        return False
    finally:
        s.close()


def default_route(path=ROUTE):
    """(way out, router's address) of the default route with the lowest metric, from the kernel's table; (None, None)."""
    best = None
    try:
        with open(path) as f:
            next(f, None)
            for line in f:
                p = line.split()
                if len(p) < 7 or p[1] != '00000000':
                    continue
                flags = int(p[3], 16)
                if not (flags & 1 and flags & 2):  # up, through a gateway
                    continue
                gw = socket.inet_ntoa(struct.pack('<I', int(p[2], 16)))
                metric = int(p[6])
                if best is None or metric < best[0]:
                    best = (metric, p[0], gw)
    except (OSError, ValueError):
        pass
    return (best[1], best[2]) if best else (None, None)


class Probes:
    """The real looks (the tests give the watcher their own)."""

    def __init__(self, route=ROUTE, sys_net=SYS_NET):
        self.route_path = route
        self.sys_net = sys_net
        self.raw = None        # whether a ping can be sent (found out on first use); without, a knock on port 53
        self.seq = 0
        self.turn = 0
        self.control = None    # (router, control link, service) of its UPnP
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def route(self):
        return default_route(self.route_path)

    def link(self, iface):
        """True up, False down, None can't tell."""
        try:
            with open(os.path.join(self.sys_net, iface, 'operstate')) as f:
                st = f.read().strip()
            if st == 'up':
                return True
            if st == 'unknown':
                with open(os.path.join(self.sys_net, iface, 'carrier')) as f:
                    return f.read().strip() == '1'
            return False
        except OSError:
            return None

    def wireless(self, iface):
        return os.path.isdir(os.path.join(self.sys_net, iface, 'wireless'))

    def router(self, gw):
        if self.raw is not False:
            try:
                ok = self.ping(gw, 1.5) or self.ping(gw, 1.5)
                self.raw = True
                return ok
            except PermissionError:
                self.raw = False
            except OSError:
                return False
        return tcp_answers(gw, 53, 2) or tcp_answers(gw, 53, 2)

    def ping(self, host, timeout):
        s = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)
        try:
            ident = (os.getpid() * 7919 + id(self)) & 0xFFFF
            self.seq = (self.seq + 1) & 0xFFFF
            body = b'home-media'
            ck = checksum(struct.pack('!BBHHH', 8, 0, 0, ident, self.seq) + body)
            s.sendto(struct.pack('!BBHHH', 8, 0, ck, ident, self.seq) + body, (host, 0))
            end = time.monotonic() + timeout
            while True:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                s.settimeout(left)
                try:
                    data, addr = s.recvfrom(2048)
                except socket.timeout:
                    return False
                if addr[0] != host or len(data) < 28:
                    continue
                ihl = (data[0] & 0x0F) * 4
                t, _, _, rid, rseq = struct.unpack('!BBHHH', data[ihl:ihl + 8])
                if t == 0 and rid == ident and rseq == self.seq:
                    return True
        finally:
            s.close()

    def outside(self):
        self.turn ^= 1
        for host, port in (OUTSIDE if self.turn else OUTSIDE[::-1]):
            if tcp_answers(host, port, 3, refused=False):
                return True
        return False

    def uptime(self, gw):
        """Seconds the router's internet connection has been up (its UPnP), or None."""
        for _ in (0, 1):
            if self.control is None or self.control[0] != gw:
                self.control = self.find(gw)
                if self.control is None:
                    return None
            try:
                up = self.status(self.control[1], self.control[2])
                if up is not None:
                    return up
            except Exception:
                pass
            self.control = None  # looked for again (its port can change when it restarts)
        return None

    def find(self, gw):
        """The router's UPnP: its description's link from a search on the network (only the router's own answer)."""
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        loc = None
        try:
            s.settimeout(1)
            for to, host in ((('239.255.255.250', 1900), '239.255.255.250:1900'), ((gw, 1900), gw + ':1900')):
                msg = ('M-SEARCH * HTTP/1.1\r\nHOST: %s\r\nMAN: "ssdp:discover"\r\nMX: 1\r\nST: upnp:rootdevice\r\n\r\n'
                       % host).encode()
                try:
                    s.sendto(msg, to)
                except OSError:
                    pass
            end = time.monotonic() + 3
            while loc is None and time.monotonic() < end:
                try:
                    data, addr = s.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if addr[0] != gw:
                    continue
                m = re.search(rb'(?im)^location:\s*(\S+)', data)
                if m:
                    link = m.group(1).decode('ascii', 'replace')
                    if urllib.parse.urlsplit(link).hostname == gw:
                        loc = link
        finally:
            s.close()
        if loc is None:
            return None
        ctl = self.description(loc, gw)
        return (gw,) + ctl if ctl else None

    def description(self, loc, gw):
        """(control link, service) of the router's WAN connection service, from its UPnP description; None."""
        with self.opener.open(loc, timeout=4) as r:
            x = r.read(262144)
        root = ET.fromstring(x)
        base = loc
        for el in root.iter():
            if el.tag.endswith('URLBase') and (el.text or '').strip():
                base = el.text.strip()
        for svc in root.iter():
            if not svc.tag.endswith('}service') and svc.tag != 'service':
                continue
            kind = ctl = None
            for c in svc:
                if c.tag.endswith('serviceType'):
                    kind = (c.text or '').strip()
                elif c.tag.endswith('controlURL'):
                    ctl = (c.text or '').strip()
            if kind and ctl and ('WANIPConnection' in kind or 'WANPPPConnection' in kind):
                link = urllib.parse.urljoin(base, ctl)
                if urllib.parse.urlsplit(link).hostname == gw:
                    return link, kind
        return None

    def status(self, link, kind):
        body = ('<?xml version="1.0"?>\r\n<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" '
                's:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/"><s:Body><u:GetStatusInfo xmlns:u="%s">'
                '</u:GetStatusInfo></s:Body></s:Envelope>' % kind).encode()
        req = urllib.request.Request(link, data=body, method='POST', headers={
            'Content-Type': 'text/xml; charset="utf-8"', 'SOAPAction': '"%s#GetStatusInfo"' % kind})
        with self.opener.open(req, timeout=4) as r:
            x = r.read(65536)
        m = re.search(rb'<NewUptime>\s*(\d+)\s*</NewUptime>', x)
        return int(m.group(1)) if m else None


# ---- The watch ----

def _ms(v, what):
    try:
        t = float(v) / 1000.0
    except (TypeError, ValueError):
        raise ValueError('its ' + what)
    if t != t or t <= 0:
        raise ValueError('its ' + what)
    return t


class Watcher:
    def __init__(self, data_dir, say, clock=time.time, probes=None):
        self.path = os.path.join(data_dir, 'net.json')
        self.seen_path = os.path.join(data_dir, 'net-seen.json')
        self.say = say
        self.clock = clock
        self.p = probes or Probes()
        self.lock = threading.Lock()
        self.events = self._load()
        self.iface = self.gw = None
        self.way = None
        self.pi_down = None                     # since when this Pi's own connection is down
        self.r_miss, self.r_first, self.r_down = 0, None, None   # the router
        self.n_miss, self.n_first, self.n_down = 0, None, None   # the internet
        self.began = None                       # when the router's internet connection began, last read
        self.read_at = None                     # when that was read
        self.waiting = []                       # drops waiting on its UPnP: [event, until]
        self.seen_saved = 0
        self.failed = set()

    # -- kept on the Pi --

    def _load(self):
        try:
            with open(self.path) as f:
                ev = json.load(f)
            return [e for e in ev if isinstance(e, dict) and 'kind' in e and 'from' in e]
        except Exception:
            return []

    def _save(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.events, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def _keep(self, e):
        e['words'] = words(e)
        with self.lock:
            self.events.append(e)
            self.events.sort(key=lambda x: x.get('to', x['from']))
            old = self.clock() - KEEP_DAYS * 86400
            self.events = [x for x in self.events if x.get('to', x['from']) >= old][-KEEP_MAX:]
            try:
                self._save()
            except OSError as ex:
                self.say('net: its list couldn\'t be kept (%s)' % type(ex).__name__)
        self.say('net: ' + e['words'])

    def started(self):
        """When the app starts: a gap since it was last running, said (and whether it was stopped or just ended)."""
        now = self.clock()
        try:
            with open(self.seen_path) as f:
                seen = json.load(f)
            last = float(seen.get('seen'))
            if now - last > GAP:
                self._keep({'kind': 'gap', 'from': last, 'to': now, 'stopped': bool(seen.get('stopped'))})
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        self._seen(False)
        self.say('net: watching this Pi\'s connection, the router and the internet every %d s' % STEP)

    def stopped(self):
        """Told to stop (an update, a restart): noted, so the gap is said as a stop and not as the Pi losing power."""
        self._seen(True)

    def _seen(self, stopped):
        self.seen_saved = self.clock()
        try:
            tmp = self.seen_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'seen': self.seen_saved, 'stopped': stopped}, f)
            os.replace(tmp, self.seen_path)
        except OSError:
            pass

    # -- one look --

    def step(self):
        now = self.clock()
        iface, gw = self.p.route()
        if iface:
            self.iface = iface
        if gw:
            self.gw = gw
        up = self.p.link(self.iface) if self.iface else None
        if self.iface:
            self.way = 'Wi-Fi' if self.p.wireless(self.iface) else 'cable'
        if up is None and iface is None:
            up = False  # no way out at all
        if up is False:
            if self.pi_down is None:
                self.pi_down = now
                self.say('net: this Pi\'s own connection (%s) is down' % (self.way or 'its network'))
            self._upnp(now)  # what waits on the router's UPnP gives up in time
            return
        if self.pi_down is not None:
            self._keep({'kind': 'pi', 'from': self.pi_down, 'to': now, 'way': self.way})
            self.pi_down = None
            self.r_miss = self.n_miss = 0
        # The router.
        r_ok = bool(self.gw) and self.p.router(self.gw)
        if r_ok:
            self.r_miss = 0
            if self.r_down is not None:
                e = {'kind': 'router', 'from': self.r_down, 'to': now, 'way': self.way}
                self.r_down = None
                self.waiting.append([e, now + UPNP_WAIT])
                self.say('net: the router answers again after %s; whether it restarted: asking it' % length(now - e['from']))
        else:
            self.r_miss += 1
            if self.r_miss == 1:
                self.r_first = now
            if self.r_miss >= MISSES and self.r_down is None:
                self.r_down = self.r_first
                self.say('net: the router isn\'t answering')
                if self.n_down is not None:  # the internet's drop ends where the router's begins
                    self._internet_back(self.r_down)
            self.n_miss = 0
        # The internet, judged while the router answers.
        if r_ok:
            if self.p.outside():
                self.n_miss = 0
                if self.n_down is not None:
                    self._internet_back(now)
            else:
                self.n_miss += 1
                if self.n_miss == 1:
                    self.n_first = now
                if self.n_miss >= MISSES and self.n_down is None:
                    self.n_down = self.n_first
                    self.say('net: the internet is out (the router answering)')
        self._upnp(now)
        if now - self.seen_saved >= SEEN_EVERY:
            self._seen(False)

    def _internet_back(self, at):
        e = {'kind': 'internet', 'from': self.n_down, 'to': at}
        self.n_down = None
        self.waiting.append([e, at + UPNP_WAIT])

    def _upnp(self, now):
        """When the router's internet connection began: read every UPNP_EVERY, and each look while a drop waits on it."""
        due = self.read_at is None or now - self.read_at >= UPNP_EVERY
        if not (self.waiting or due) or self.r_down is not None or self.pi_down is not None or not self.gw:
            self._give_up(now)
            return
        try:
            up = self.p.uptime(self.gw)
        except Exception as ex:
            up = None
            if type(ex).__name__ not in self.failed:
                self.failed.add(type(ex).__name__)
                self.say('net: the router\'s UPnP couldn\'t be read (%s)' % type(ex).__name__)
        if up is None:
            if due:
                self.read_at = now  # asked again in ten minutes (sooner while a drop waits)
            self._give_up(now)
            return
        began = now - up
        if self.began is not None and began - self.began > MOVED:
            # Started over since it was last read: a drop seen here says so itself; none seen, its own line.
            seen = any(began >= e['from'] - 5 for e, _ in self.waiting)
            if not seen and self.r_down is None and self.n_down is None:
                self._keep({'kind': 'wan', 'from': began, 'to': began})
        self.began, self.read_at = began, now
        for e, _ in self.waiting:
            e['began'] = began
            if e['kind'] == 'router':
                e['restarted'] = began >= e['from'] - 5
            else:
                e['reconnected'] = e['from'] - 5 <= began <= e['to'] + 5
            self._keep(e)
        self.waiting = []

    def _give_up(self, now):
        for w in list(self.waiting):
            if now >= w[1]:
                self.waiting.remove(w)
                self._keep(w[0])

    def run(self):
        self.started()
        while True:
            t0 = time.monotonic()
            try:
                self.step()
            except Exception as ex:
                if type(ex).__name__ not in self.failed:
                    self.failed.add(type(ex).__name__)
                    self.say('net: a look failed (%s); it goes on' % type(ex).__name__)
            time.sleep(max(1.0, STEP - (time.monotonic() - t0)))

    # -- what the TVs tell it, and what it says --

    def tv_drop(self, body):
        tv = body.get('tv')
        if not isinstance(tv, str) or not TV.match(tv):
            raise ValueError('its tv')
        name = body.get('name') or tv
        if not isinstance(name, str) or not NAME.match(name):
            raise ValueError('its name')
        kind = body.get('kind')
        if kind not in ('wifi', 'cable'):
            raise ValueError('its kind')
        why = body.get('why') or ''
        if not isinstance(why, str) or not WHY.match(why):
            raise ValueError('its why')
        lost, back = _ms(body.get('lost'), 'lost'), _ms(body.get('back'), 'back')
        now = self.clock()
        if not 0 < back - lost <= 7 * 86400 or back > now + 120 or lost < now - KEEP_DAYS * 86400:
            raise ValueError('its times')
        with self.lock:
            if any(x['kind'] == 'tv' and x.get('tv') == tv and abs(x['from'] - lost) < 3 for x in self.events):
                return {'ok': True, 'kept': False}  # told twice
            out = any(x['kind'] == 'router' and x['from'] < back and x.get('to', x['from']) > lost for x in self.events)
        out = out or any(w[0]['kind'] == 'router' and w[0]['from'] < back and w[0]['to'] > lost for w in self.waiting)
        out = out or (self.r_down is not None and self.r_down < back)
        self._keep({'kind': 'tv', 'from': lost, 'to': back, 'tv': tv, 'name': name,
                    'way': 'Wi-Fi' if kind == 'wifi' else 'cable', 'why': why, 'router': 'out' if out else 'answering'})
        return {'ok': True, 'kept': True}

    def report(self, n=300):
        now = self.clock()
        with self.lock:
            ev = list(self.events[-n:])[::-1]
        state = {
            'way': self.way,
            'this Pi': 'down since ' + clock_text(self.pi_down) if self.pi_down else 'up',
            'router': 'not answering since ' + clock_text(self.r_down) if self.r_down else 'answering',
            'internet': 'out since ' + clock_text(self.n_down) if self.n_down else 'up',
            'router connected since': (day_text(self.began) + ' ' + clock_text(self.began)) if self.began else None,
            'at': day_text(now) + ' ' + clock_text(now),
        }
        return {'now': state, 'drops': [e['words'] for e in ev], 'events': ev}

    def text(self):
        r = self.report()
        s = r['now']
        lines = ['Now (%s): this Pi %s (%s); the router %s; the internet %s%s' % (
            s['at'], s['this Pi'], s['way'] or 'its network', s['router'], s['internet'],
            ('; the router connected since ' + s['router connected since']) if s['router connected since'] else '')]
        lines += r['drops'] or ['No drops seen yet.']
        return '\n'.join(lines) + '\n'
