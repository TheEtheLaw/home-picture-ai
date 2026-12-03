"""
(1.2.0) Game day's board, shared by the TVs. Before a followed team's game, Home looks at the pictures of the channels
that may carry it (opening each channel's stream for a moment). With the board, one TV's look does for every TV, and no
look opens a provider's stream while a TV plays from that provider (a provider can turn a TV's stream away while
another TV opens its channels).

  POST /tv/playing  {tv, name, accts, ttl}: the providers a TV plays from now (it says so as it changes, and every
                    minute while it plays); the answer is every provider some TV plays from.
  GET  /tv/playing  the same answer.
  POST /gameday/claim {tv, name, acct, game, cand}: may this TV look at one of the provider's channels now? Not while
                    a TV plays from it ("playing"), nor while another TV looks at one of its channels ("looking"): one
                    look at a provider's channels at a time, among all the TVs.
  POST /gameday/look {tv, name, game, cand, at, code, why, w, h, fps, read, tvread, lines, secs, pic}: a look's
                    answer (its hold on the provider ends); pic, the picture in base64, only when it showed the game.
  GET  /gameday/looks?game=KEY&since=N: the game's looks after N (every TV's), and this board's own id (a new one
                    after a restart: the TVs ask from the start again).
  GET  /gameday/pic/N.jpg: look N's picture.
  POST /gameday/found {tv, name, game, chans: [{cand, why, order, same, net, show, ss, se}]}: (1.2.4) what a TV found
                    for a game (each channel by its key, why it's the game's, its place among the game channels, the
                    broadcaster it's a copy of, the guide's show), its latest in place of its last; none: its list goes.
  GET  /gameday/found?game=KEY: every TV's latest finds for a game, so a TV turned on mid-game (or one that restarted)
                    has them at once instead of reading every provider's whole guide again (a couple of minutes).

Kept in memory only: a restart starts it empty, and the TVs say again what they play within a minute (and what they
found, at their next look for a game's channels). Only keys: a provider's account id, a channel's id, a game's key (and
why a channel is the game's, the guide's show); never a link, a channel's name or a sign-in.
"""
import base64
import os
import re
import threading
import time
from collections import OrderedDict

PLAYING_MAX = 180          # a TV's word on what it plays holds this long at most (it says again every minute)
CLAIM_MAX = 90             # a look's hold on its provider ends with its answer, or after this long
LOOKS_PER = 12             # kept for each channel of a game (the latest)
GAME_KEEP = 18 * 3600      # a game's looks kept this long after its last
PIC_MAX = 48               # pictures kept (each a channel showing the game), the oldest going first
PIC_BYTES = 2 << 20        # one picture at most
FOUND_MAX = 3000           # (1.2.4) one TV's finds for a game at most
KEY = re.compile(r'^[A-Za-z0-9:._|+-]{1,120}$')
TV = re.compile(r'^[A-Za-z0-9._-]{1,60}$')


def _key(v, what):
    v = '' if v is None else str(v)
    if not KEY.match(v):
        raise ValueError('its ' + what)
    return v


def _tv(v):
    v = '' if v is None else str(v)
    if not TV.match(v):
        raise ValueError('its tv')
    return v


def _name(v):
    v = '' if v is None else str(v)
    v = re.sub(r'[^A-Za-z0-9 ._()\'-]', '', v)[:40].strip()
    return v or 'a TV'


def _text(v, most=80):
    v = '' if v is None else str(v)
    if '://' in v or '@' in v:
        return ''
    return re.sub(r'[\x00-\x1f]', ' ', v)[:most]


def _int(v, lo, hi, default=0):
    try:
        x = int(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def _num(v, lo, hi, default=0.0):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x != x:
        return default
    return max(lo, min(hi, x))


class Board:
    def __init__(self, say, clock=time.time):
        self.say = say
        self.clock = clock
        self.lock = threading.Lock()
        self.boot = os.urandom(6).hex()
        self.playing = {}        # tv -> {'name', 'accts': set, 'until'}
        self.claims = {}         # acct -> {'tv', 'name', 'until', 'game', 'cand'}
        self.games = {}          # game -> {'last': t, 'looks': [look...]}
        self.pics = OrderedDict()  # n -> jpeg bytes
        self.serial = 0

    # ---- What the TVs play ----

    def _busy(self, now):
        out = {}
        for tv, p in list(self.playing.items()):
            if p['until'] <= now:
                del self.playing[tv]
                continue
            for a in p['accts']:
                out.setdefault(a, []).append(p['name'])
        return {a: sorted(v) for a, v in out.items()}

    def tv_playing(self, body):
        tv = _tv(body.get('tv'))
        name = _name(body.get('name'))
        accts = body.get('accts') or []
        if not isinstance(accts, list) or len(accts) > 20:
            raise ValueError('its accts')
        accts = set(_key(a, 'acct') for a in accts)
        ttl = _int(body.get('ttl'), 10, PLAYING_MAX, PLAYING_MAX)
        now = self.clock()
        with self.lock:
            was = self.playing.get(tv)
            had = set(was['accts']) if was and was['until'] > now else set()
            if accts:
                self.playing[tv] = {'name': name, 'accts': accts, 'until': now + ttl}
            else:
                self.playing.pop(tv, None)
            busy = self._busy(now)
        if accts != had:
            self.say('game day: %s plays from %s' % (name, ', '.join(sorted(accts)) if accts else 'nothing now'))
        return {'busy': busy}

    def busy(self):
        with self.lock:
            return {'busy': self._busy(self.clock())}

    # ---- Looks ----

    def claim(self, body):
        tv = _tv(body.get('tv'))
        name = _name(body.get('name'))
        acct = _key(body.get('acct'), 'acct')
        game = _key(body.get('game'), 'game')
        cand = _key(body.get('cand'), 'cand')
        now = self.clock()
        with self.lock:
            busy = self._busy(now)
            if acct in busy:
                return {'ok': False, 'why': 'playing', 'by': busy[acct]}
            c = self.claims.get(acct)
            if c and c['until'] > now and c['tv'] != tv:
                return {'ok': False, 'why': 'looking', 'by': [c['name']]}
            self.claims[acct] = {'tv': tv, 'name': name, 'until': now + CLAIM_MAX, 'game': game, 'cand': cand}
        return {'ok': True}

    def look(self, body):
        tv = _tv(body.get('tv'))
        name = _name(body.get('name'))
        game = _key(body.get('game'), 'game')
        cand = _key(body.get('cand'), 'cand')
        acct = cand.split(':', 1)[0]
        pic = None
        if body.get('pic'):
            try:
                pic = base64.b64decode(str(body.get('pic')), validate=True)
            except Exception:
                raise ValueError('its pic')
            if len(pic) > PIC_BYTES or pic[:2] != b'\xff\xd8':
                raise ValueError('its pic')
        now = self.clock()
        k = {'tv': tv, 'name': name, 'game': game, 'cand': cand,
             'at': _int(body.get('at'), 0, 1 << 62), 'code': _int(body.get('code'), -9, 99),
             'why': _text(body.get('why')), 'w': _int(body.get('w'), 0, 16384), 'h': _int(body.get('h'), 0, 16384),
             'fps': _num(body.get('fps'), 0, 1000), 'read': _int(body.get('read'), -1, 9, -1),
             'tvread': _text(body.get('tvread'), 40), 'lines': _int(body.get('lines'), -1, 999, -1),
             'secs': _num(body.get('secs'), 0, 3600), 'pic': pic is not None}
        with self.lock:
            self.serial += 1
            k['n'] = self.serial
            g = self.games.setdefault(game, {'last': now, 'looks': []})
            g['last'] = now
            g['looks'].append(k)
            mine = [x for x in g['looks'] if x['cand'] == cand]
            if len(mine) > LOOKS_PER:
                drop = set(id(x) for x in mine[:len(mine) - LOOKS_PER])
                g['looks'] = [x for x in g['looks'] if id(x) not in drop]
            if pic is not None:
                self.pics[k['n']] = pic
                while len(self.pics) > PIC_MAX:
                    self.pics.popitem(last=False)
            c = self.claims.get(acct)
            if c and c['tv'] == tv:
                del self.claims[acct]
            for key in [x for x, v in self.games.items() if now - v['last'] > GAME_KEEP]:
                del self.games[key]
        return {'n': k['n']}

    def looks(self, game, since):
        game = _key(game, 'game')
        since = _int(since, 0, 1 << 62)
        with self.lock:
            g = self.games.get(game)
            out = [dict(x) for x in (g['looks'] if g else []) if x['n'] > since]
            last = self.serial
        out.sort(key=lambda x: x['n'])
        for x in out:
            x.pop('game', None)
        return {'board': self.boot, 'last': last, 'looks': out}

    def picture(self, n):
        with self.lock:
            return self.pics.get(n)

    # ---- (1.2.4) Finds: what each TV found for a game ----

    def found(self, body):
        tv = _tv(body.get('tv'))
        name = _name(body.get('name'))
        game = _key(body.get('game'), 'game')
        chans = body.get('chans')
        if chans is None:
            chans = []
        if not isinstance(chans, list) or len(chans) > FOUND_MAX:
            raise ValueError('its chans')
        out = []
        for c in chans:
            if not isinstance(c, dict):
                raise ValueError('its chans')
            x = {'cand': _key(c.get('cand'), 'cand'), 'why': _int(c.get('why'), 0, (1 << 16) - 1)}
            if c.get('order') is not None:
                x['order'] = _int(c.get('order'), 0, 999, 999)
            for k in ('same', 'net'):
                if c.get(k):
                    x[k] = _key(c.get(k), k)
            show = _text(c.get('show'))
            if show:
                x['show'] = show
                x['ss'] = _int(c.get('ss'), 0, 1 << 62)
                x['se'] = _int(c.get('se'), 0, 1 << 62)
            if x['why']:
                out.append(x)
        now = self.clock()
        with self.lock:
            g = self.games.setdefault(game, {'last': now, 'looks': []})
            g['last'] = now
            f = g.setdefault('found', {})
            had = len(f[tv]['chans']) if tv in f else -1
            if out:
                f[tv] = {'tv': tv, 'name': name, 'at': now, 'chans': out}
            else:
                f.pop(tv, None)
            for key in [k for k, v in self.games.items() if now - v['last'] > GAME_KEEP]:
                del self.games[key]
        if len(out) != had:
            self.say('game day: %s found %d channels for %s' % (name, len(out), game))
        return {'n': len(out)}

    def found_by(self, game):
        game = _key(game, 'game')
        with self.lock:
            g = self.games.get(game)
            lists = [dict(v, chans=[dict(c) for c in v['chans']]) for v in (g.get('found', {}).values() if g else [])]
        lists.sort(key=lambda v: v['at'])
        return {'board': self.boot, 'lists': lists}
