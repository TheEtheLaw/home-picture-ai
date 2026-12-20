"""(1.3.8) Home's health checks' reports, kept for every TV (Home 4.13): each TV's last nightly and monthly report and
what needs Ethan there, so they can be read in one place (Claude reads them when he asks). Plain words only: the TVs
never send a key, a link or an address (their Health's rule). Kept on the Pi's storage (health.json in the app's data);
`GET /health` answers every TV's, `GET /health?text=1` the same in lines."""

import json
import os
import threading
import time

KINDS = ('report', 'monthReport')
MAX_ITEMS = 200
MAX_TEXT = 300


def _s(v, n=MAX_TEXT):
    return str(v if v is not None else '')[:n]


def _num(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _when(ms):
    ms = _num(ms)
    if ms <= 0:
        return 'never'
    return time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(ms / 1000))


class Reports:
    def __init__(self, path, say, clock=time.time):
        self.path = path
        self.say = say
        self.clock = clock
        self.lock = threading.Lock()
        self.tvs = {}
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
            self.say('health: the kept reports couldn\'t be read (%s): none' % type(e).__name__)
            return
        if isinstance(kept, dict) and isinstance(kept.get('tvs'), dict):
            self.tvs = kept['tvs']
            self.say('health: %d TVs\' reports kept' % len(self.tvs))

    def _save(self):
        """Under the lock: onto the Pi's storage (a whole new file, then put in place)."""
        if not self.path:
            return
        try:
            tmp = self.path + '.new'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'tvs': self.tvs}, f)
            os.replace(tmp, self.path)
        except Exception as e:
            self.say('health: not kept on the drive (%s)' % type(e).__name__)

    # ---- A TV's report in ----

    def tell(self, body):
        """POST /health: a TV's report (its kind: the whole check's, "report", or the monthly one's, "monthReport")."""
        tv = _s(body.get('tv'), 80).strip()
        if not tv:
            raise ValueError('no tv')
        kind = body.get('kind')
        if kind not in KINDS:
            raise ValueError('its kind')
        items = body.get('items')
        if not isinstance(items, list):
            raise ValueError('no items')
        rep = {'at': _num(body.get('at')), 'why': _s(body.get('why'), 60), 'sum': _s(body.get('sum'), 200),
               'items': [{'what': _s(i.get('what'), 120), 'state': _s(i.get('state'), 20), 'detail': _s(i.get('detail'))}
                         for i in items[:MAX_ITEMS] if isinstance(i, dict)]}
        needs = body.get('needs')
        needs = [_s(x, 200) for x in needs[:50]] if isinstance(needs, list) else []
        with self.lock:
            t = self.tvs.setdefault(tv, {})
            t[kind] = rep
            t['needs'] = needs
            t['home'] = _s(body.get('home'), 20)
            t['model'] = _s(body.get('model'), 80)
            t['seen'] = int(self.clock() * 1000)
            self._save()
        self.say('health: %s\'s %s kept (%s)' % (tv, 'monthly report' if kind == 'monthReport' else 'report', rep['sum']))
        return {'ok': True}

    # ---- Read ----

    def all(self):
        """GET /health: every TV's reports and what needs him there."""
        with self.lock:
            return {'tvs': json.loads(json.dumps(self.tvs))}

    def text(self):
        """GET /health?text=1: the same, in lines."""
        lines = []
        with self.lock:
            tvs = json.loads(json.dumps(self.tvs))
        if not tvs:
            return 'no TV has sent a report yet\n'
        for tv in sorted(tvs):
            t = tvs[tv]
            lines.append('%s (%s, Home %s), last heard %s' % (tv, t.get('model', '?'), t.get('home', '?'), _when(t.get('seen'))))
            needs = t.get('needs') or []
            lines.append('  needs him: ' + (' | '.join(needs) if needs else 'nothing'))
            for kind, label in (('report', 'nightly'), ('monthReport', 'monthly')):
                r = t.get(kind)
                if not isinstance(r, dict):
                    continue
                lines.append('  %s, %s (%s): %s' % (label, _when(r.get('at')), r.get('why', ''), r.get('sum', '')))
                for i in r.get('items') or []:
                    d = i.get('detail') or ''
                    lines.append('    %s: %s%s' % (i.get('what', ''), i.get('state', ''), (' (%s)' % d) if d else ''))
        return '\n'.join(lines) + '\n'
