"""(1.3.7) IMDb's own ratings for the TVs, from IMDb's daily files.

IMDb puts every title's rating (title.ratings.tsv.gz) and every episode's show, season and number
(title.episode.tsv.gz) on datasets.imdbws.com, made new once a day, for personal use. The TVs read IMDb's own pages
first; when IMDb's site turns a TV away (its check asked the Shield for a picture puzzle, Dec 18 2026), they ask here:
a title's rating, or every rated episode of a show. Looked for every 6 hours; downloaded and read only when IMDb has
made new ones (about 65 MB), into an SQLite file in the app's data (about 90 MB), swapped in whole when it's ready.
"""

import array
import bisect
import gzip
import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
from email.utils import parsedate_to_datetime

SOURCE = 'https://datasets.imdbws.com/'
RATINGS, EPISODES = 'title.ratings.tsv.gz', 'title.episode.tsv.gz'
LOOK_S = 6 * 3600  # how often it looks for new files
AGAIN_S = 600  # after a failure
ID = re.compile(r'^tt\d{5,10}$')
AGENT = 'HomeMedia/1.3.7 (personal TV app)'


def _num(tt):
    """'tt0068646' as 68646; -1 if it isn't an IMDb id."""
    return int(tt[2:]) if tt.startswith('tt') and tt[2:].isdigit() else -1


class Daily:
    def __init__(self, folder, say, source=SOURCE):
        self.folder = folder
        self.say = say
        self.source = source
        os.makedirs(folder, exist_ok=True)
        self.db = os.path.join(folder, 'imdb.sqlite')
        self.state_file = os.path.join(folder, 'state.json')
        self.lock = threading.Lock()
        self.local = threading.local()
        self.gen = 0  # a new file swapped in: each thread's connection opened again
        self.looking = False
        self.state = self._load()

    # ---- Kept ----

    def _load(self):
        try:
            with open(self.state_file, encoding='utf-8') as f:
                s = json.load(f)
            if not os.path.isfile(self.db):
                s.pop('day', None)
            return s
        except Exception:
            return {}

    def _save(self):
        tmp = self.state_file + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.state, f)
        os.replace(tmp, self.state_file)

    # ---- Looking for new files (its own thread) ----

    def run(self):
        while True:
            wait = LOOK_S
            try:
                if self.waiting():
                    self.update()
            except Exception as e:
                self.say('IMDb daily files: not read (%s); looked at again in 10 minutes' % type(e).__name__)
                wait = AGAIN_S
            time.sleep(wait)

    def _modified(self, name):
        req = urllib.request.Request(self.source + name, method='HEAD', headers={'User-Agent': AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.headers.get('Last-Modified') or ''

    def waiting(self):
        """Whether IMDb has made files newer than the ones read here (or none have been read yet)."""
        had = self.state.get('lm') or {}
        if 'day' not in self.state:
            return True
        return any(self._modified(n) != had.get(n, '') for n in (RATINGS, EPISODES))

    def _download(self, name):
        dest = os.path.join(self.folder, name)
        req = urllib.request.Request(self.source + name, headers={'User-Agent': AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest + '.part', 'wb') as f:
            lm = r.headers.get('Last-Modified') or ''
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(dest + '.part', dest)
        return dest, lm

    def update(self):
        self.looking = True
        try:
            t0 = time.time()
            rp, rlm = self._download(RATINGS)
            ep, elm = self._download(EPISODES)
            got = build(rp, ep, self.db + '.new')
            os.replace(self.db + '.new', self.db)
            with self.lock:
                self.gen += 1
            try:
                day = parsedate_to_datetime(rlm).strftime('%Y-%m-%d')
            except Exception:
                day = time.strftime('%Y-%m-%d', time.gmtime())
            self.state = {'day': day, 'lm': {RATINGS: rlm, EPISODES: elm}, 'titles': got[0], 'episodes': got[1],
                          'shows': got[2], 'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'took_s': round(time.time() - t0)}
            self._save()
            for p in (rp, ep):
                try:
                    os.remove(p)
                except OSError:
                    pass
            self.say('IMDb daily files of %s: %d titles rated, %d rated episodes of %d shows, read in %d s'
                     % (day, got[0], got[1], got[2], self.state['took_s']))
        finally:
            self.looking = False

    # ---- Asked by the TVs ----

    def _con(self):
        c = getattr(self.local, 'con', None)
        if c is not None and getattr(self.local, 'gen', -1) == self.gen:
            return c
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
        c = sqlite3.connect('file:%s?mode=ro' % self.db, uri=True, timeout=5)
        self.local.con = c
        self.local.gen = self.gen
        return c

    def ready(self):
        return 'day' in self.state and os.path.isfile(self.db)

    def title(self, tt):
        """(code, answer) for a title: its rating and votes as IMDb's daily file has them."""
        if not ID.match(tt or ''):
            return 400, {'error': 'not an IMDb id'}
        if not self.ready():
            return 503, {'ready': False, 'looking': self.looking}
        row = self._con().execute('SELECT r, v FROM t WHERE id=?', (_num(tt),)).fetchone()
        if row is None:
            return 404, {'id': tt, 'none': True, 'day': self.state['day']}
        return 200, {'id': tt, 'r': row[0] / 10.0, 'v': row[1], 'day': self.state['day']}

    def episodes(self, tt):
        """(code, answer) for a show: every rated episode, by season and number."""
        if not ID.match(tt or ''):
            return 400, {'error': 'not an IMDb id'}
        if not self.ready():
            return 503, {'ready': False, 'looking': self.looking}
        seasons = {}
        for s, e, r in self._con().execute('SELECT s, e, r FROM e WHERE show=? ORDER BY s, e', (_num(tt),)):
            seasons.setdefault(str(s), {})[str(e)] = r / 10.0
        if not seasons:
            return 404, {'id': tt, 'none': True, 'day': self.state['day']}
        return 200, {'id': tt, 'day': self.state['day'], 's': seasons}

    def status(self):
        s = {k: self.state.get(k) for k in ('day', 'titles', 'episodes', 'shows', 'built', 'took_s')}
        s['ready'] = self.ready()
        s['looking'] = self.looking
        return s


def build(ratings_gz, episodes_gz, out):
    """IMDb's two daily files read into an SQLite file: t (every rated title) and e (every rated episode, by its show).
    Returns (titles, episodes, shows). Light on memory: the ratings as two arrays, the episodes streamed."""
    packed = []
    with gzip.open(ratings_gz, 'rt', encoding='utf-8', newline='') as f:
        f.readline()  # tconst, averageRating, numVotes
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 3:
                continue
            i = _num(p[0])
            try:
                r10 = int(round(float(p[1]) * 10))
                v = min(int(p[2]), (1 << 24) - 1)
            except ValueError:
                continue
            if i < 0 or not 0 <= r10 <= 100:
                continue
            packed.append(i << 32 | r10 << 24 | v)
    packed.sort()
    ids = array.array('q', (x >> 32 for x in packed))
    vals = array.array('q', (x & 0xFFFFFFFF for x in packed))
    del packed
    if os.path.exists(out):
        os.remove(out)
    con = sqlite3.connect(out)
    con.execute('PRAGMA journal_mode=OFF')
    con.execute('PRAGMA synchronous=OFF')
    con.execute('CREATE TABLE t (id INTEGER PRIMARY KEY, r INTEGER, v INTEGER)')
    con.executemany('INSERT INTO t VALUES (?,?,?)', ((ids[k], vals[k] >> 24, vals[k] & 0xFFFFFF) for k in range(len(ids))))
    con.execute('CREATE TABLE e (show INTEGER, s INTEGER, e INTEGER, id INTEGER, r INTEGER)')
    n = 0
    shows = set()
    batch = []
    with gzip.open(episodes_gz, 'rt', encoding='utf-8', newline='') as f:
        f.readline()  # tconst, parentTconst, seasonNumber, episodeNumber
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 4 or p[2] == '\\N' or p[3] == '\\N':
                continue
            i = _num(p[0])
            k = bisect.bisect_left(ids, i)
            if k >= len(ids) or ids[k] != i:
                continue  # not rated
            show = _num(p[1])
            try:
                s, e = int(p[2]), int(p[3])
            except ValueError:
                continue
            if show < 0:
                continue
            batch.append((show, s, e, i, vals[k] >> 24))
            shows.add(show)
            if len(batch) >= 50000:
                con.executemany('INSERT INTO e VALUES (?,?,?,?,?)', batch)
                n += len(batch)
                batch = []
    if batch:
        con.executemany('INSERT INTO e VALUES (?,?,?,?,?)', batch)
        n += len(batch)
    con.execute('CREATE INDEX e_show ON e (show)')
    con.commit()
    con.close()
    return len(ids), n, len(shows)
