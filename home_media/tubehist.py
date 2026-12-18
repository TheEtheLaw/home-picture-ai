"""(1.3.6) Tube's history, kept for the TVs: every video and short he plays in Home's Tube, on his own devices only
(YouTube's own history is paused and deleted, and stays off). Each TV sends what changed on it and gets back what changed
on the others since it last asked (a revision number); a copy merged the same way whichever comes first (Home's
TubeBook does the same). One taken out (Remove from history) stays as a mark for a while, so a TV's older copy can't
bring it back; Clear history is a time; Pause history is on or off with when. Kept on the Pi's storage
(tube-history.json in the app's data). Nothing of it is ever logged but how many."""

import json
import os
import re
import secrets
import threading
import time

ID = re.compile(r'^[A-Za-z0-9_-]{11}$')
CHANNEL = re.compile(r'^UC[A-Za-z0-9_-]{22}$')
TV = re.compile(r'^[A-Za-z0-9._-]{1,60}$')
MOST = 20000  # entries kept (the one played longest ago goes first)
GONE_KEEP_MS = 90 * 24 * 3600 * 1000  # a removed one's mark kept this long
SEND_MOST = 2000  # at most this many to or from a TV at once
TEXT = 300
BIG = 1 << 60


def _num(o, k, hi=BIG):
    v = o.get(k, 0)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0
    v = int(v)
    return 0 if v < 0 else min(v, hi)


def _text(v):
    if not isinstance(v, str):
        return ''
    t = re.sub(r'[\x00-\x1f]', ' ', v).strip()
    return t[:TEXT]


def parse(o):
    """An entry from a TV, its fields checked; None: not one."""
    if not isinstance(o, dict):
        return None
    vid = o.get('id')
    if not isinstance(vid, str) or not ID.match(vid):
        return None
    e = {'id': vid, 't': _text(o.get('t')), 'c': _text(o.get('c')), 'ci': '', 's': 1 if o.get('s') == 1 else 0,
         'd': 1 if o.get('d') == 1 else 0}
    ci = o.get('ci')
    if isinstance(ci, str) and CHANNEL.match(ci):
        e['ci'] = ci
    month_s = 30 * 24 * 3600
    for k, hi in (('len', month_s), ('pos', month_s), ('max', month_s), ('n', 1000000), ('f', BIG), ('l', BIG),
                  ('a', BIG), ('g', BIG)):
        e[k] = _num(o, k, hi)
    if e['l'] == 0 and e['g'] == 0:
        return None
    if gone(e):
        return {'id': vid, 'g': e['g']}
    return e


def gone(e):
    return e.get('g', 0) > 0 and e.get('g', 0) >= e.get('l', 0)


def _f(e, k):
    return e.get(k, 0)


def _newer(x, y):
    """Which copy's words to take (above 0: x's): its latest play, then told last, then its words themselves."""
    for k in ('l', 'a'):
        if _f(x, k) != _f(y, k):
            return 1 if _f(x, k) > _f(y, k) else -1
    for k in ('t', 'c', 'ci'):
        a, b = x.get(k, ''), y.get(k, '')
        if a != b:
            return 1 if a > b else -1
    if x.get('s', 0) != y.get('s', 0):
        return 1 if x.get('s', 0) else -1
    return 0


def merge(a, b):
    """Two copies of one video's entry as one: the same whichever comes first (as Home's TubeBook.merge)."""
    if a is None:
        return dict(b)
    if b is None:
        return dict(a)
    e = {'id': a['id'], 'g': max(_f(a, 'g'), _f(b, 'g')), 'l': max(_f(a, 'l'), _f(b, 'l')),
         'n': max(_f(a, 'n'), _f(b, 'n')), 'max': max(_f(a, 'max'), _f(b, 'max')), 'len': max(_f(a, 'len'), _f(b, 'len'))}
    fa, fb = _f(a, 'f'), _f(b, 'f')
    e['f'] = fb if fa == 0 else fa if fb == 0 else min(fa, fb)
    if _f(a, 'a') != _f(b, 'a'):
        w = a if _f(a, 'a') > _f(b, 'a') else b
    elif _f(a, 'pos') != _f(b, 'pos'):
        w = a if _f(a, 'pos') > _f(b, 'pos') else b
    else:
        w = None
    e['a'] = max(_f(a, 'a'), _f(b, 'a'))
    e['pos'] = w['pos'] if w is not None else _f(a, 'pos')
    e['d'] = w.get('d', 0) if w is not None else (1 if a.get('d', 0) or b.get('d', 0) else 0)
    k = a if _newer(a, b) >= 0 else b
    o = b if k is a else a
    for f in ('t', 'c', 'ci'):
        e[f] = k.get(f, '') or o.get(f, '')
    e['s'] = k.get('s', 0)
    if gone(e):
        return {'id': e['id'], 'g': e['g']}
    return e


def _out(e):
    """An entry as the TVs read it (zeros and empties left out)."""
    if gone(e):
        return {'id': e['id'], 'g': e['g']}
    return {k: v for k, v in e.items() if k != 'r' and v not in (0, '')}


class History:
    def __init__(self, path, say, clock=time.time):
        self.path = path
        self.say = say
        self.clock = clock
        self.lock = threading.Lock()
        self.m = {}  # id -> entry (with 'r', its revision)
        self.rev = 0
        self.cleared = 0
        self.paused = {'on': False, 'at': 0}
        self.book = secrets.token_hex(8)
        self._load()

    # ---- Kept on the Pi ----

    def _load(self):
        if not self.path:
            return
        try:
            with open(self.path, encoding='utf-8') as f:
                kept = json.load(f)
        except FileNotFoundError:
            return
        except Exception as e:
            self.say('tube history: the kept one couldn\'t be read (%s): a new one' % type(e).__name__)
            return
        if not isinstance(kept, dict):
            return
        b = kept.get('book')
        if isinstance(b, str) and re.match(r'^[0-9a-f]{16}$', b):
            self.book = b
        self.rev = _num(kept, 'rev')
        self.cleared = _num(kept, 'cleared')
        p = kept.get('paused')
        if isinstance(p, dict):
            self.paused = {'on': p.get('on') is True, 'at': _num(p, 'at')}
        for o in kept.get('e') or []:
            e = parse(o)
            if e is None:
                continue
            e['r'] = min(_num(o, 'r'), self.rev)
            self.m[e['id']] = e
        n = self.counts()
        self.say('tube history: %d videos, %d shorts, %d taken out (kept on the drive)' % (n['videos'], n['shorts'], n['gone']))

    def _save(self):
        """Under the lock: onto the Pi's storage (a whole new file, then put in place)."""
        if not self.path:
            return
        try:
            tmp = self.path + '.new'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'book': self.book, 'rev': self.rev, 'cleared': self.cleared, 'paused': self.paused,
                           'e': [dict(_out(e), r=e.get('r', 0)) for e in self.m.values()]}, f)
            os.replace(tmp, self.path)
        except Exception as e:
            self.say('tube history: not kept on the drive (%s)' % type(e).__name__)

    # ---- A TV's changes in, the others' back ----

    def tell(self, body):
        """POST /tube/history: {tv, since, items, cleared, paused: {on, at}} in; {book, rev, items, more, cleared, paused} back."""
        tv = body.get('tv')
        if not isinstance(tv, str) or not TV.match(tv):
            raise ValueError('its tv')
        items = body.get('items') or []
        if not isinstance(items, list) or len(items) > SEND_MOST:
            raise ValueError('its items')
        since = _num(body, 'since')
        now = int(self.clock() * 1000)
        changed = 0
        with self.lock:
            c = _num(body, 'cleared')
            if c > self.cleared:
                self.cleared = c
                for k in [k for k, e in self.m.items() if _f(e, 'l') <= c and _f(e, 'g') <= c]:
                    del self.m[k]
                changed += 1
            p = body.get('paused')
            if isinstance(p, dict) and _num(p, 'at') > self.paused['at']:
                self.paused = {'on': p.get('on') is True, 'at': _num(p, 'at')}
                changed += 1
            for o in items:
                e = parse(o)
                if e is None:
                    continue
                if self.cleared and _f(e, 'l') <= self.cleared and _f(e, 'g') <= self.cleared:
                    continue
                had = self.m.get(e['id'])
                new = merge(had, e)
                if had is not None and _out(had) == _out(new):
                    continue
                self.rev += 1
                new['r'] = self.rev
                self.m[e['id']] = new
                changed += 1
            if changed:
                self._trim(now)
                self._save()
            if since > self.rev:  # this TV knew a later revision than there is: everything again
                since = 0
            newer = sorted((e for e in self.m.values() if e.get('r', 0) > since), key=lambda e: e['r'])
            more = len(newer) > SEND_MOST
            newer = newer[:SEND_MOST]
            rev = newer[-1]['r'] if more else self.rev
            answer = {'book': self.book, 'rev': rev, 'more': more, 'items': [_out(e) for e in newer],
                      'cleared': self.cleared, 'paused': dict(self.paused)}
        if changed or newer:
            self.say('tube history: %s sent %d, got %d back (revision %d)' % (tv, len(items), len(answer['items']), rev))
        return answer

    def _trim(self, now):
        """Under the lock: old marks let go; past MOST, the ones played longest ago."""
        for k in [k for k, e in self.m.items() if gone(e) and now - _f(e, 'g') > GONE_KEEP_MS]:
            del self.m[k]
        live = [e for e in self.m.values() if not gone(e)]
        if len(live) > MOST:
            live.sort(key=lambda e: _f(e, 'l'))
            for e in live[:len(live) - MOST]:
                del self.m[e['id']]

    def counts(self):
        v = s = g = 0
        for e in self.m.values():
            if gone(e):
                g += 1
            elif e.get('s'):
                s += 1
            else:
                v += 1
        return {'videos': v, 'shorts': s, 'gone': g}

    def stats(self):
        """GET /tube/history/stats: how many, never a title (for a check)."""
        with self.lock:
            return dict(self.counts(), rev=self.rev, cleared=self.cleared > 0, paused=self.paused['on'])
