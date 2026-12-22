"""Keeps Comet running, and new, by itself.

Every night (when no TV has asked for a while) it asks its lists for two titles they have all had for years, and says
which list gave what. Then it looks whether Comet's makers have published a newer one. A newer one is tried a week
after it came out (one that needs mending is usually replaced sooner): it's unpacked in a folder of its own, and both
versions, one after the other and each with an empty database, are asked the same titles. Only when the new one finds
as much, says as much about it, is about as quick and holds about as much memory does it take over, with a copy of
the titles found so far; the asks move to it between two asks. One that isn't as good is tried once more the next
night, and then every two weeks while it's the newest. If one that took over keeps stopping or failing, the one
before it takes over again, and that version isn't tried again. The version this app came with is always there.

GET /updates says all that; Home's own nightly check (the TVs) reads its "rows".
"""
import errno
import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.error

import images
import running
import settings

DATA = os.environ.get('KEEPER_DATA', '/data')
FOLDERS, STATE = os.path.join(DATA, 'versions'), os.path.join(DATA, 'keeper.json')
HOUR, DAY = 3600, 86400
WAIT_S = float(os.environ.get('KEEPER_WAIT_S', 7 * DAY))  # how long a new one has been out before it's tried
DUE_S, QUIET_S = 20 * HOUR, 2 * HOUR  # the night's check: this long after the last, with no TV asking for this long
LATE_S, LATE_QUIET_S = 30 * HOUR, 5 * 60  # and if that didn't come: at the next quiet moment
AGAIN_S = 14 * DAY  # one that didn't pass two nights running: tried again after this
FALLS, FALLS_S = 3, 20 * 60  # it stopped this often in this time: something else is tried
SILENT_S = 55  # running, but without an answer for this long: started again
STUCK_S = 15 * 60  # nothing has run, or this app hasn't looked, for this long: Home Assistant restarts the whole app
ROOM_MB = 600  # the memory that must be free for a second one beside the running one
OK, NEEDS, NO_ANSWER = 'ok', 'needs you', 'no answer'  # as Home's health check says it


def day(t):
    return time.strftime('%b %e', time.localtime(t)).replace('  ', ' ')


def plain(e):
    """What went wrong, in plain words (an address or a path is never said to the TVs)."""
    if isinstance(e, images.Bad):
        return str(e)
    if isinstance(e, urllib.error.HTTPError):
        return 'its makers\' server answered %d' % e.code
    if isinstance(e, subprocess.TimeoutExpired):
        return 'unpacking it took too long'
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        return 'no room left on the Pi'
    if isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return 'no answer from its makers\' server'
    return 'an answer this app can\'t read' if isinstance(e, (ValueError, KeyError, TypeError)) else type(e).__name__


TROUBLE = (OSError, ValueError, KeyError, TypeError, images.Bad, subprocess.TimeoutExpired)


def copy_database(old, new):
    """The titles found so far, copied while the old one runs; False when they couldn't be (a new one starts empty)."""
    for end in ('', '-wal', '-shm', '-journal', '.new'):
        if os.path.exists(new + end):
            os.unlink(new + end)
    if not os.path.exists(old):
        return False
    try:
        a = sqlite3.connect('file:%s?mode=ro' % old, uri=True, timeout=30)
        b = sqlite3.connect(new + '.new')
        with a, b:
            a.backup(b, pages=2000, sleep=0.01)
        a.close()
        b.close()
        os.replace(new + '.new', new)
        return True
    except sqlite3.Error:
        return False


def free_memory():
    try:
        with open('/proc/meminfo') as f:
            return next(int(line.split()[1]) >> 10 for line in f if line.startswith('MemAvailable'))
    except (OSError, StopIteration):
        return ROOM_MB


class Keeper:
    def __init__(self, front, came, say=None):
        self.front, self.came = front, dict(came, key='came', folder=None)
        self.say = say or (lambda line: print('updates: ' + line, flush=True))
        self.now = self.trying = None  # the running Comet; the one being tried
        self.lock = threading.RLock()  # held while the running one changes
        self.falls, self.silent, self.doing, self.want = [], None, '', None  # silent: since when
        self.began, self.closing = time.time(), threading.Event()
        self.looked = time.monotonic()  # when it last looked after Comet
        self.well = 0  # when Comet last said it's well
        self.state = {}
        try:
            with open(STATE) as f:
                kept = json.load(f)
            self.state = kept if isinstance(kept, dict) else {}
        except (OSError, ValueError):
            pass
        for k, v in (('running', 'came'), ('before', None), ('since', self.began), ('newest', None), ('looked', 0),
                     ('look_why', ''), ('night', 0), ('nights', []), ('tried', []), ('bad', {}), ('heard', {}),
                     ('held', None)):
            self.state.setdefault(k, v)

    def save(self):
        try:
            with open(STATE + '.new', 'w') as f:
                json.dump(self.state, f)
            os.replace(STATE + '.new', STATE)
        except OSError as e:
            self.say('its notes couldn\'t be kept: %s' % e)

    # ---- the versions that are here ----

    def versions(self):
        out = {'came': self.came}
        for key in sorted(os.listdir(FOLDERS)) if os.path.isdir(FOLDERS) else ():
            folder = os.path.join(FOLDERS, key)
            try:
                with open(os.path.join(folder, 'version.json')) as f:
                    out[key] = dict(json.load(f), key=key, folder=folder)
            except (OSError, ValueError):
                continue
        return out

    @staticmethod
    def called(v):
        """2.59.0 of Nov 18."""
        return ((v.get('name') or 'the one') + ' of ' + day(v['built'])) if v else 'none'

    def tidy(self):
        """Folders that are neither the running one's nor the one before it: gone (a half unpacked one too)."""
        keep = {self.state['running'], self.state['before']} & set(self.versions())
        for key in os.listdir(FOLDERS) if os.path.isdir(FOLDERS) else ():
            if key not in keep:
                shutil.rmtree(os.path.join(FOLDERS, key), ignore_errors=True)
        shutil.rmtree(os.path.join(DATA, 'trial'), ignore_errors=True)

    # ---- keeping one running ----

    def begin(self):
        """The version that ran last, or the one this app came with when that's as new (this app was updated)."""
        have = self.versions()
        last = have.get(self.state['running'])
        v = last or self.came
        if last and last['key'] != 'came' and self.came['built'] >= last['built']:
            self.say('this app came with %s: that one from now on' % self.called(self.came))
            copy_database(self.database(last), self.database(self.came))
            v = self.came
        if v['key'] != self.state['running']:
            self.state.update(running=v['key'], before=None, since=time.time())
        self.save()
        self.tidy()
        self.run(v)

    @staticmethod
    def database(v):
        return os.path.join(running.Comet(v, DATA if not v.get('folder') else '/data').outside, 'comet.db')

    def make(self, v, trial=False, **more):
        if v.get('folder'):
            return running.Comet(v, '/trial' if trial else '/data', **more)
        return running.Comet(v, os.path.join(DATA, 'trial') if trial else DATA, **more)

    def run(self, v):
        with self.lock:
            self.silent = None
            self.now = c = self.make(v)
            try:
                c.start()
            except OSError as e:
                self.say('%s couldn\'t be started: %s' % (self.called(v), e))
                return False
        if not c.up():
            return False
        with self.lock:
            if self.now is not c:  # another one took over meanwhile
                c.stop()
                return False
            self.front.to(c.port)
            self.say('%s is running (ready in %.0f s)' % (self.called(v), c.took))
        # Its first answer after a start takes the Pi 7 seconds (a helper process starts): not a TV's, then.
        threading.Thread(target=c.ask, args=settings.KNOWN[0], daemon=True).start()
        return True

    def tick(self):
        """Every 15 seconds, and when an ask couldn't reach it: is it there (and every minute, does it answer).
        Stopped, silent for a minute, or 5 failed asks in a row: started again."""
        with self.lock:
            c = self.now
            why = ''
            if c is None or not c.alive():
                why = 'it stopped'
            elif self.front.bad_row >= 5 and not c.ask(*settings.KNOWN[0], 30)[0]:  # not just the title he's at
                why = 'its answers failed'
            elif not self.silent and self.front.port == c.port and time.monotonic() - self.well < 55:
                return  # it was well less than a minute ago (each look is a line in its log)
            elif c.healthy():
                self.silent, self.front.bad_row, self.well = None, 0, time.monotonic()
                if self.front.port != c.port:
                    self.front.to(c.port)
            else:
                self.silent = self.silent or time.monotonic()
                if time.monotonic() - self.silent >= SILENT_S:
                    why = 'it didn\'t answer for a minute'
            if not why:
                return
            self.front.to(None)
            v = c.version if c else self.came
            if c:
                c.stop()
            now = time.time()
            self.falls = [t for t in self.falls if 0 <= now - t < FALLS_S] + [now]
            self.say('%s: %s (%d in %d minutes)' % (self.called(v), why, len(self.falls), FALLS_S // 60))
            if len(self.falls) >= FALLS:
                self.falls = []
                if v['key'] != 'came':
                    return self.back('it kept stopping' if why == 'it stopped' else why)
                put_aside(self.database(v), self.say)
        self.run(v)

    def back(self, why, bad=True):
        """The one before the running one takes over again, with its own database."""
        with self.lock:
            gone = self.now.version if self.now else self.came
            have = self.versions()
            v = have.get(self.state['before']) or self.came
            if v['key'] == gone['key']:
                v = self.came
            if v['key'] == gone['key']:
                return
            self.say('back to %s: %s' % (self.called(v), why))
            if bad:
                self.state['bad'][gone['id']] = {'why': why, 'again': None}
                self.note(gone, False, why)
            self.state.update(running=v['key'], before=None, since=time.time())
            self.save()
            old = self.now
            new = self.make(v)
        # While the old one still answers, it does so until the other is up.
        try:
            new.start()
            up = new.up()
        except OSError:
            up = False
        with self.lock:
            self.now = new
            self.front.to(new.port if up else None)
        if old:
            if old.alive() and up:
                self.closing.wait(10)  # what it's still answering
            old.stop()

    # ---- every night ----

    def due(self):
        now = time.time()
        since, quiet = now - self.state['night'], now - max(self.front.last, self.began)
        if now - self.began < 600 or not self.now or not self.front.port:
            return False
        return since < -DAY or (since > DUE_S and quiet > QUIET_S) or (since > LATE_S and quiet > LATE_QUIET_S)

    def night(self, practice=False):
        self.state['night'] = time.time()
        self.save()
        try:
            self.doing = 'asking its lists'
            self.lists()
            self.doing = 'looking for a newer one'
            self.look()
            self.consider(practice)
        finally:
            self.doing = ''
            with self.lock:
                self.save()
            self.tidy()

    def lists(self):
        """The known titles asked, and what each list gave for them (asked behind the answer: a moment later)."""
        c = self.now
        before, got = c.counters(), running.measure(c)
        asked = None
        if before is not None:
            begin, last, still = time.monotonic(), None, time.monotonic()
            while time.monotonic() - begin < 80:
                after = c.counters() or {}
                asked = {k: [n - o for n, o in zip(v, before.get(k, [0, 0]))] for k, v in after.items()}
                if asked != last:
                    last, still = asked, time.monotonic()
                done = [asked.get(k, [0])[0] for k in settings.LISTS]
                if min(done) >= len(settings.KNOWN) or time.monotonic() - still > (35 if any(done) else 8):
                    break
                time.sleep(1)
        now = time.time()
        gave = {k: asked[k][1] if k in asked else 0 for k in settings.LISTS} if asked and any(
            asked.get(k, [0])[0] for k in settings.LISTS) else None
        for k, n in (gave or {}).items():
            if n > 0 or k not in self.state['heard']:
                self.state['heard'][k] = now
        titles = {t: v['n'] for t, v in got['titles'].items()}
        self.state['nights'] = self.state['nights'][-13:] + [
            {'at': now, 'titles': titles, 'lists': gave, 'known': before is not None, 'memory': got['memory']}]
        by = ', '.join('%s %d' % (settings.LISTS[k], n) for k, n in gave.items()) if gave else \
            'not asked just now' if before is not None else 'can\'t tell with this version'
        self.say('two known titles: %s torrents; its lists: %s; %d MB' % (
            ' and '.join(str(n) for n in titles.values()), by, got['memory']))

    def look(self):
        """What the newest published one is."""
        try:
            new = images.newest()
        except TROUBLE as e:
            self.state['look_why'] = plain(e)
            self.say('couldn\'t look for a newer one: %s (%s)' % (plain(e), str(e)[:200]))
            return
        kept = self.state['newest'] or {}
        if kept.get('id') != new['id'] or not kept.get('name'):
            name = self.came['name'] if new['id'] == self.came['id'] else images.number(new['commit'])
            kept = {'id': new['id'], 'built': new['built'], 'name': name}
        self.state.update(newest=kept, looked=time.time(), look_why='')
        run = self.now.version
        if kept['id'] == run['id']:
            self.state['held'] = None
            self.say('%s is the newest' % self.called(run))
        else:
            self.say('%s is out (running: %s)' % (self.called(kept), self.called(run)))

    def ill(self):
        """Two nights running with hardly anything: at most one list gave something."""
        two = [n for n in self.state['nights'] if n.get('lists')][-2:]
        return len(two) == 2 and all(sum(1 for v in n['lists'].values() if v > 0) <= 1 for n in two)

    def consider(self, practice=False):
        """Whether another version is to be tried now, and what came of it."""
        new, run, now = self.state['newest'], self.now.version, time.time()
        if self.state['look_why'] and practice:
            return self.hold(self.state['look_why'])
        ill, bad = self.ill(), self.state['bad'].get(new['id']) if new else None
        rest = bad and (not bad['again'] or now < bad['again'])
        if new and new['id'] != run['id'] and new['built'] > run['built'] and (practice or not rest):
            out, behind = now - new['built'], now - max(self.state['since'], run['built'])
            if practice or ill or out >= WAIT_S or (behind > 30 * DAY and out >= 2 * DAY):
                return self.attempt(new)
            return self.say('it\'s tried on %s, a week after it came out' % day(new['built'] + WAIT_S))
        if practice and new:
            return self.attempt(new)
        if ill:  # nothing newer: perhaps an older one still finds something
            for v in self.versions().values():
                if v['key'] != run['key'] and v['id'] != run['id']:
                    why = self.trial(v, run, better=True)
                    if not why and not self.take(v):
                        return self.note(v, True, '')

    def hold(self, why):
        """Something other than the new version itself is in the way."""
        self.say('not tonight: ' + why)
        since = (self.state['held'] or {}).get('since') or time.time()
        self.state['held'] = {'why': why, 'since': since}

    def attempt(self, new):
        free = free_memory()
        if free < ROOM_MB:
            return self.hold('not enough memory free on the Pi (%d MB)' % free)
        key = new['id'][7:19] + '-%d' % (time.time() // 60 % 100000)
        folder = os.path.join(FOLDERS, key)
        self.doing = 'unpacking ' + self.called(new)
        self.say('trying %s' % self.called(new))
        try:
            what = images.newest()
            if what['id'] != new['id']:
                return self.hold('another one came out just now')
            images.bring(dict(what, name=new['name']), folder, self.say)
        except TROUBLE as e:
            shutil.rmtree(folder, ignore_errors=True)
            self.say('it didn\'t get here: %s' % str(e)[:300])
            return self.hold(plain(e))
        self.state['held'] = None
        v = self.versions()[key]
        why = self.trial(v, self.now.version)
        if why is None:
            return self.hold('the lists gave nothing to compare with')
        if not why:
            self.doing = 'handing over to ' + self.called(v)
            why = self.take(v)
        self.note(v, not why, why)
        if why:
            if sum(t['id'] == v['id'] and not t['passed'] for t in self.state['tried']) >= 2:
                self.state['bad'] = {v['id']: {'why': why, 'again': time.time() + AGAIN_S}}
            stays = self.called(self.now.version)
            self.say('%s didn\'t pass: %s; staying with %s' % (self.called(v), why, stays))

    def note(self, v, passed, why):
        one = {'id': v['id'], 'name': v.get('name', ''), 'built': v['built'], 'at': time.time(), 'passed': passed,
               'why': why}
        self.state['tried'] = self.state['tried'][-9:] + [one]

    def trial(self, new, old, better=False):
        """Both, one after the other, each with an empty database, asked the same: '' when the new one is as good
        (``better``: clearly better), or why not; None when there's nothing to compare. A second go when it isn't."""
        why = ''
        for go in (1, 2):
            self.doing = 'trying %s beside %s' % (self.called(new), self.called(old))
            a, b = self.fresh(old), self.fresh(new)
            if isinstance(b, str):
                why = b
                continue
            if isinstance(a, str):
                return None
            for v, m in ((old, a), (new, b)):
                found = ', '.join('%d torrents in %.1f s' % (t['n'], t['took']) for t in m['titles'].values())
                self.say('%s: %s; %d MB' % (self.called(v), found, m['memory']))
            most = [sum(t['n'] for t in m['titles'].values()) for m in (a, b)]
            if not any(most):
                return None
            why = running.why_not(b, a)
            if better and not why and most[1] < 2 * most[0] + 10:
                return 'no better'
            if not why:
                return ''
            self.say('not as good (%s)%s' % (why, ': both once more' if go == 1 else ''))
        return why

    def fresh(self, v):
        """One of them with an empty database: what it answers, or in words why it doesn't."""
        c = self.make(v, trial=True, log=os.path.join(DATA, 'trial.log'), nice=10)
        shutil.rmtree(c.outside, ignore_errors=True)
        if os.path.exists(c.log):
            os.unlink(c.log)
        self.trying = c
        try:
            c.start()
            if not c.up():
                why = 'it didn\'t start' if c.alive() else 'it stopped as it started'
                self.say('%s: %s; its last words:' % (self.called(v), why))
                with open(c.log, 'rb') as f:
                    f.seek(max(0, os.path.getsize(c.log) - 1500))
                    words = [line for line in f.read().decode('utf-8', 'replace').split('\n') if line.strip()]
                for line in words[-8:]:
                    self.say('  ' + line[:300])
                return why
            c.settle()
            return running.measure(c)
        except OSError as e:
            self.say('%s: %s' % (self.called(v), e))
            return 'it couldn\'t be started'
        finally:
            c.stop()
            self.trying = None
            shutil.rmtree(c.outside, ignore_errors=True)

    def take(self, v):
        """It takes over: with a copy of what was found so far, or (if it can't read that) empty. '' or why not."""
        old, c = self.now, self.make(v)
        copied = copy_database(os.path.join(old.outside, 'comet.db'), os.path.join(c.outside, 'comet.db'))
        while True:
            self.trying = c
            try:
                c.start()
                got = running.measure(c) if c.up() else None
            except OSError:
                got = None
            if got and any(t['n'] for t in got['titles'].values()):
                break
            c.stop()
            self.trying = None
            if not copied:
                return 'it didn\'t work once it was to take over'
            copied = False
            self.say('it couldn\'t go on with the titles found so far: once more, empty')
            put_aside(os.path.join(c.outside, 'comet.db'), self.say)
            c = self.make(v)
        with self.lock:
            self.now, self.trying, self.silent, self.falls = c, None, None, []
            self.front.to(c.port)
            self.state.update(running=v['key'], before=old.version['key'], since=time.time())
            self.save()
        self.say('%s has taken over%s' % (self.called(v), '' if copied else ' (its list of titles starts anew)'))
        self.closing.wait(30)  # what the old one is still answering
        old.stop()
        return ''

    # ---- what it says ----

    def rows(self):
        """[[what, state, words]], in the terms of Home's health check. What's wrong comes first: a TV shows a line."""
        s, now, run = self.state, time.time(), (self.now.version if self.now else self.came)
        here, new, held, since = self.called(run), s['newest'], s['held'], max(s['night'], self.began)
        state, words = OK, here + ', the newest'
        if now - since > 3 * DAY:
            state, words = NO_ANSWER, 'its nightly check hasn\'t run since %s; running %s' % (day(since), here)
        elif s['look_why']:
            state = NO_ANSWER
            words = 'couldn\'t look for a newer one%s; running %s' % (
                ' since ' + day(s['looked']) if s['looked'] else '', here)
        elif not new:
            words = here + '; it hasn\'t looked for a newer one yet'
        elif new['id'] != run['id'] and new['built'] > run['built']:
            bad, that = s['bad'].get(new['id']), self.called(new)
            failed = [t for t in s['tried'] if t['id'] == new['id'] and not t['passed']]
            if held and now - held['since'] > 14 * DAY:
                state = NEEDS
                words = 'no newer version since %s: %s; running %s' % (day(held['since']), held['why'], here)
            elif bad or failed:
                why = bad['why'] if bad else failed[-1]['why']
                first = min([t['at'] for t in s['tried'] if not t['passed'] and t['built'] > run['built']] or [now])
                words = '%s; %s didn\'t pass its checks (%s)' % (here, that, why)
                if now - first > 45 * DAY:
                    state = NEEDS
                    words = 'its app needs an update: newer versions haven\'t passed since %s (%s); running %s' % (
                        day(first), why, here)
            elif held:
                words = '%s; %s is waiting: %s' % (here, that, held['why'])
            else:
                words = '%s; %s is tried on %s' % (here, that, day(max(now, new['built'] + WAIT_S)))
        out = [['Comet\'s version', state, words]]
        nights = [n for n in s['nights'] if n.get('lists')]
        if nights:
            last = nights[-1]['lists']
            gone = [k for k in settings.LISTS if not last.get(k)]
            gave = ', '.join('%s %d' % (n, last[k]) for k, n in settings.LISTS.items() if last.get(k)) + ' torrents'
            none = 'nothing from ' + ' and '.join(
                '%s since %s' % (settings.LISTS[k], day(s['heard'].get(k, now))) for k in gone)
            if len(gone) == len(settings.LISTS):
                out.append(['Comet\'s lists', NO_ANSWER, 'nothing from any of them since %s' % day(
                    max([s['heard'].get(k, 0) for k in gone]) or now)])
            elif len(gone) >= 2 or any(now - s['heard'].get(k, now) > 7 * DAY for k in gone):
                out.append(['Comet\'s lists', NO_ANSWER, none + '; ' + gave])
            else:
                out.append(['Comet\'s lists', OK, gave + ('; ' + none if gone else '')])
        elif s['nights'] and not s['nights'][-1]['known']:
            out.append(['Comet\'s lists', OK, 'which gave what can\'t be told with this version'])
        return out

    def report(self):
        def short(v):
            return v and {'name': v.get('name', ''), 'built': day(v['built']), 'id': v['id'][7:19]}
        s, run = self.state, (self.now.version if self.now else self.came)
        night = s['nights'][-1] if s['nights'] else None
        return {
            'app': os.environ.get('APP_VERSION', ''), 'rows': self.rows(), 'doing': self.doing,
            'running': dict(short(run), since=day(s['since']), came=run['key'] == 'came'),
            'before': s['before'], 'newest': short(s['newest']),
            'tried': [dict(short(t), at=day(t['at']), passed=t['passed'], why=t['why']) for t in s['tried']],
            'night': night and dict(night, at=day(night['at']) + time.strftime(', %H:%M', time.localtime(night['at']))),
            'asked': self.front.asked, 'failed': self.front.failed, 'free_mb': free_memory()}

    def own(self, path, query, method, headers):
        """/updates (?text=1 in lines). /updates/night, /updates/try (the newest now, even if it's the same) and
        /updates/back start something: only when asked with the header X-Home, which a web page can't send here."""
        if path == '/alive':  # Home Assistant's watchdog asks this one
            now = time.monotonic()
            stuck = now - self.looked > STUCK_S or (self.front.down and now - self.front.down > STUCK_S)
            return (503, 'stuck') if stuck else (200, 'looking after Comet')
        if path.rstrip('/') == '/updates' and method in ('GET', 'HEAD'):
            r = self.report()
            if not query.get('text'):
                return 200, r
            return 200, '\n'.join(['%s: %s, %s' % tuple(row) for row in r['rows']] + ['%s: %s' % (
                k, json.dumps(v, ensure_ascii=False)) for k, v in r.items() if k != 'rows']) + '\n'
        if path in ('/updates/night', '/updates/try', '/updates/back'):
            if method != 'POST' or not headers.get('X-Home'):
                return 403, {'detail': 'not this way'}
            if self.doing or self.want:
                return 409, {'detail': self.doing or 'already asked'}
            self.want = path.rsplit('/', 1)[1]
            return 202, {'started': self.want}
        return None

    # ---- its two loops ----

    def nights(self):
        while not self.closing.wait(2 if self.want else 5):
            want = self.want
            try:
                if want == 'back':
                    self.doing = 'going back'
                    self.back('asked to', bad=False)
                elif want or self.due():
                    self.night(practice=want == 'try')
            except Exception as e:  # the night's work must never take the app down with it
                self.say('the night\'s check stopped: %s: %s' % (type(e).__name__, e))
            finally:
                if want:
                    self.want = None
                self.doing = ''

    def keep(self):
        while not self.closing.is_set():
            if self.front.wake.wait(15):
                self.front.wake.clear()
                self.well = 0  # an ask couldn't reach it: looked at now
            if self.closing.wait(0.5):
                break
            self.looked = time.monotonic()
            try:
                self.tick()
            except Exception as e:
                self.say('looking after it: %s: %s' % (type(e).__name__, e))

    def close(self):
        self.closing.set()
        self.front.wake.set()
        for c in (self.trying, self.now):
            if c:
                c.stop()


def put_aside(db, say):
    """A database (and its journal) to .broken, in place of an older one put aside: all in it can be found again."""
    say('a new database')
    for end in ('', '-wal', '-shm', '-journal'):
        if os.path.exists(db + end):
            try:
                os.replace(db + end, db + '.broken' + end)
            except OSError as e:
                say('could not put aside %s: %s' % (db + end, e))
