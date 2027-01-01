#!/usr/bin/env python3
"""
(1.4.0) The video behind a link from a phone: X, TikTok, Instagram, Reddit, Facebook and some 1,700 other sites, as something a TV's own player
can play. yt-dlp reads them (free, in the public domain, kept up by many people as the sites change), and this keeps yt-dlp itself up: once a day
it asks PyPI for the newest one, puts it in a folder of its own, tries it, and uses it from then on. The one before stays, for the day a new one is
broken. When a site's page can't be made sense of any more, the newest is asked for right away (at most every 6 hours).

  POST /link         {url, any}: {ok: true, site, by, title, videos: [{title, seconds, live, picture, sources: [{url, type, audio, width,
                     height, rate, video, headers}]}]}, its sources best first; or {ok: false, why, site, url}. why: "unknown" (no site yt-dlp
                     knows: a page, url is where the link leads; {any: true} looks for a video in any page), "page" (a person's or a list's
                     page, not one post), "none" (a post with no video), "signin" (only for people signed in there), "offline" (a live channel
                     that isn't live now), "locked" (a streaming service's own), "geo", "gone", "slow", "odd" (the site changed, maybe);
  GET  /link/status  the yt-dlp in use, when a newer one was last looked for, how many links were read and how many not.

Links are read in a process of their own (kept for a while, so the next one takes a second or two), ended when one takes too long. They're kept
in memory only: never logged, never written down; the log says the site and how long it took. Addresses on the home network are never read.
"""
import http.cookiejar
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

BUILT_IN = os.environ.get('HOME_MEDIA_YTDLP', '/opt/ytdlp')  # the one this app came with
PYPI = 'https://pypi.org/pypi/yt-dlp/json'
LOOK_EVERY = 24 * 3600
SOONER = 6 * 3600          # a site's page not understood: the newest looked for before its day
TAKES = 30                 # seconds for one link, at most
IDLE = 20 * 60             # the process that reads is let go after this long without a link
MOST = 10                  # videos of one post
UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36'
# Pages of a person, a list or a search: for the TV's page viewer, not a video to play.
LISTS = re.compile(r'(user|channel|playlist|search|profile|feed|category|hashtag|sound|effect|music|album|collection|season|series|shows?|tag|topic|explore|home|'
                   r'recommended|subscriptions|group|likes|favou?rites|history|liststream|following|podcasts?|story|stories|tab)(ie)?$|^TwitchVideos|^RedditSub', re.I)
SITES = {'Twitter': 'X', 'TwitterBroadcast': 'X', 'TwitterSpaces': 'X', 'TwitterCard': 'X', 'TwitterAmplify': 'X', 'TwitterShortener': 'X', 'TikTokVM': 'TikTok',
         'TikTokLive': 'TikTok', 'InstagramIOS': 'Instagram', 'FacebookReel': 'Facebook', 'FacebookRedirectURL': 'Facebook', 'FacebookPluginsVideo': 'Facebook',
         'FacebookAds': 'Facebook', 'TwitchClips': 'Twitch', 'TwitchStream': 'Twitch', 'TwitchVod': 'Twitch', 'KickClip': 'Kick', 'KickVOD': 'Kick'}


# ---- What yt-dlp says, as what a TV needs ----

def site_name(key):
    key = key or ''
    return SITES.get(key, re.sub(r'(Embed|Video|Clip|Article|Post)$', '', key) or key)


def header_names(h, cookie):
    """What the site's server wants to see with each ask (as yt-dlp would send it), its cookies too."""
    out = {}
    for k in ('User-Agent', 'Referer', 'Origin'):
        v = (h or {}).get(k)
        if v:
            out[k] = v
    if cookie:
        out['Cookie'] = cookie
    return out


def family(codec):
    """A picture's kind, whatever its maker calls it."""
    c = (codec or '').lower()
    for name, starts in (('h264', ('avc', 'h264', 'x264')), ('h265', ('hev', 'hvc', 'h265', 'bytevc1', 'dvh')), ('vp9', ('vp9', 'vp09')), ('av1', ('av01', 'av1'))):
        if c.startswith(starts):
            return name
    return '' if c in ('', 'none') else c.split('.')[0]


def sources(info, cookie_for=lambda url: None):
    """One video's ways to be played, best first: a whole file, an HLS or a DASH list, or its picture and its sound as two files."""
    found, lists, pictures, sound = [], {}, {}, None
    formats = info.get('formats') or ([info] if info.get('url') else [])
    for n, f in enumerate(formats):  # (yt-dlp has them in order, the best last)
        url, proto = f.get('url') or '', f.get('protocol') or ''
        v, a = f.get('vcodec'), f.get('acodec')
        if not url.startswith('http') or f.get('has_drm') or f.get('ext') == 'mhtml' or 'storyboard' in (f.get('format_note') or ''):
            continue
        if re.match(r'(bytevc2|h266|vvc)', v or ''):  # no TV plays it yet
            continue
        w, h = f.get('width') or 0, f.get('height') or 0
        one = {'url': url, 'width': w, 'height': h, 'rate': int(f.get('tbr') or f.get('vbr') or 0), 'video': family(v),
               'headers': header_names(f.get('http_headers') or info.get('http_headers'), cookie_for(url))}
        size = min(w, h) or h or w
        if proto.startswith('m3u8') or proto == 'http_dash_segments':
            kind, at = ('hls' if proto.startswith('m3u8') else 'dash'), f.get('manifest_url') or url
            if v == 'none' or kind == 'dash' and not f.get('manifest_url'):
                continue
            if at not in lists or (size, one['rate']) > lists[at][:2]:
                lists[at] = (size, one['rate'], n, dict(one, url=at, type=kind, headers=header_names(f.get('http_headers') or info.get('http_headers'), cookie_for(at))))
        elif proto in ('http', 'https', ''):
            if v != 'none' and a != 'none':
                found.append((size, 3, one['rate'], n, dict(one, type='file')))
            elif v != 'none':  # its picture alone: the sharpest of each kind (not every TV can play each kind)
                if one['video'] not in pictures or (size, one['rate'], n) > pictures[one['video']][:3]:
                    pictures[one['video']] = (size, one['rate'], n, one)
            elif a != 'none' and (sound is None or (f.get('abr') or f.get('tbr') or 0) >= sound[0]):
                sound = (f.get('abr') or f.get('tbr') or 0, url)
    found += [(size, 2, r, n, o) for size, r, n, o in lists.values()]
    for size, r, n, o in pictures.values():  # (no sound anywhere: a silent video)
        found.append((size, 1, r, n, dict(o, type='pair', audio=sound[1]) if sound else dict(o, type='file')))
    # The sharpest first; of two about as sharp, a whole file before a list, a list before two files.
    found.sort(key=lambda x: (round(x[0] / 100), x[1], x[2], x[3]), reverse=True)
    out, seen = [], set()
    for x in found:
        o = x[-1]
        if o['url'] in seen or len(out) >= 8 or sum(1 for y in out if (y['type'], y['width'], y['height'], y['video']) == (o['type'], o['width'], o['height'], o['video']) and y['width']) >= 2:
            continue
        seen.add(o['url'])
        out.append(o)
    return out


def words(s, most=300):
    s = re.sub(r'https?://t\.co/\w+', ' ', s or '')  # (X puts a link to the video itself at the end)
    s = re.sub(r'\s+', ' ', s).strip()
    return s if len(s) <= most else s[:most].rsplit(' ', 1)[0] + '\u2026'


def video(info, cookie_for):
    return {'title': words(info.get('description') if info.get('extractor_key') in ('Twitter', 'TikTok', 'Instagram', 'Facebook') and info.get('description') else info.get('title')),
            'seconds': int(info.get('duration') or 0), 'live': bool(info.get('is_live')), 'picture': info.get('thumbnail') or '', 'sources': sources(info, cookie_for)}


def answer(info, cookie_for=lambda url: None):
    """yt-dlp's whole answer for a link."""
    entries = [e for e in (info.get('entries') or []) if e] if info.get('_type') in ('playlist', 'multi_video') else [info]
    videos = [v for v in (video(e, cookie_for) for e in entries[:MOST]) if v['sources']]
    first = entries[0] if entries else info
    key = first.get('extractor_key') or info.get('extractor_key')
    if not videos:
        return {'ok': False, 'why': 'none', 'site': site_name(key)}
    by = first.get('uploader') or first.get('channel') or first.get('uploader_id') or info.get('uploader') or ''
    return {'ok': True, 'site': site_name(key) if key != 'Generic' else host_name(info.get('webpage_url') or ''), 'by': words(by, 60),
            'title': words(info.get('title')) if len(videos) > 1 and info.get('title') else videos[0]['title'], 'videos': videos}


def why_not(kind, said):
    """Why a link gave nothing, from yt-dlp's own words."""
    s = (said or '').lower()
    if kind == 'UserNotLive':
        return 'offline'
    if kind == 'GeoRestrictedError' or 'not available from your location' in s or 'in your country' in s or 'in your region' in s:
        return 'geo'
    if re.search(r'no video|not a video|no media|no formats|without (a )?video|does not have any video|no downloadable', s):
        return 'none'
    if re.search(r'log[ -]?in|logged|sign[ -]?in|cookies|registered|private|protected|age[- ]restrict|nsfw|only available for|authenticat|not authorized|authoriz|permission|account|members|subscri', s):
        return 'signin'
    if re.search(r'unavailable|not available|no longer|removed|deleted|does ?n.t exist|not exist|not found|404|410|suspended|ended|expired', s):
        return 'gone'
    if re.search(r'timed? ?out|unable to connect|connection|resolve|network', s):
        return 'slow'
    return 'odd'


def host_name(url):
    h = (urllib.parse.urlsplit(url).hostname or '').lower()
    return re.sub(r'^(www|m|mobile|old|new|amp)\.', '', h)


# ---- The process that reads (this file, run by itself with yt-dlp's folder) ----

def outside(url):
    """An address on the internet, not on the home network (or this Pi)."""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ('http', 'https') or not u.hostname:
        return False
    try:
        found = {a[4][0] for a in socket.getaddrinfo(u.hostname, None)}
    except OSError:
        return True  # (it can't be reached anyway: said as such)
    return all(ipaddress.ip_address(a.split('%')[0]).is_global for a in found)


class Outside(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not outside(newurl):
            raise urllib.error.URLError('not on the internet')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def leads_to(url):
    """Where a short link leads, and what's there ("video/mp4")."""
    op = urllib.request.build_opener(Outside, urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    r = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'text/html,*/*;q=0.8', 'Accept-Language': 'en-US,en;q=0.9'})
    try:
        with op.open(r, timeout=10) as x:
            return x.geturl(), (x.headers.get_content_type() or '').lower()
    except urllib.error.HTTPError as e:
        return e.geturl() or url, ''
    except (OSError, ValueError):
        return url, ''


def reddit_file(url):
    """A video at Reddit's own store (v.redd.it), by its two lists; None for any other link. (Its posts are read by the TV: Reddit turns programs away.)"""
    at = re.match(r'https?://v\.redd\.it/([\w-]+)', url)
    if not at:
        return None
    one = {'width': 0, 'height': 0, 'rate': 0, 'video': '', 'headers': {}}
    return {'ok': True, 'site': 'Reddit', 'by': '', 'title': 'A video on Reddit', 'videos': [{'title': 'A video on Reddit', 'seconds': 0, 'live': False, 'picture': '', 'sources': [
        dict(one, url='https://v.redd.it/%s/HLSPlaylist.m3u8' % at[1], type='hls'), dict(one, url='https://v.redd.it/%s/DASHPlaylist.mpd' % at[1], type='dash')]}]}


class Silent:
    def debug(self, m): pass
    def info(self, m): pass
    def warning(self, m): pass
    def error(self, m): pass


def knows(yt_dlp, url):
    """yt-dlp's own reader for this site (never the one that looks through any page), or None."""
    for ie in yt_dlp.extractor.gen_extractor_classes():
        if ie.suitable(url):
            return None if ie.ie_key() == 'Generic' else ie.ie_key()
    return None


def read(yt_dlp, url, anything):
    if not outside(url):
        return {'ok': False, 'why': 'unknown', 'site': '', 'url': url}
    if reddit_file(url):
        return reddit_file(url)
    key, kind = knows(yt_dlp, url), ''
    if key is None:
        to, kind = leads_to(url)
        if to != url and outside(to):
            url, key = to, knows(yt_dlp, to)
    if key is None and kind in ('application/vnd.apple.mpegurl', 'application/x-mpegurl', 'application/dash+xml') or kind.startswith('video/'):
        name = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit('/', 1)[-1])
        how = 'file' if kind.startswith('video/') and 'mpegurl' not in kind else 'dash' if 'dash' in kind else 'hls'
        return {'ok': True, 'site': host_name(url), 'by': '', 'title': name, 'videos': [{'title': name, 'seconds': 0, 'live': False, 'sources': [
            {'url': url, 'type': how, 'width': 0, 'height': 0, 'rate': 0, 'video': '', 'headers': {'User-Agent': UA}}]}]}
    if key is None and not anything:
        return {'ok': False, 'why': 'unknown', 'site': host_name(url), 'url': url}
    if key == 'KnownDRM':  # Netflix, Hulu, Disney+...: locked, each to its own app
        return {'ok': False, 'why': 'locked', 'site': host_name(url), 'url': url}
    if key is not None and LISTS.search(key):
        return {'ok': False, 'why': 'page', 'site': site_name(key), 'url': url}
    opts = {'quiet': True, 'no_warnings': True, 'noprogress': True, 'skip_download': True, 'simulate': True, 'logger': Silent(), 'socket_timeout': 10, 'retries': 1,
            'extractor_retries': 1, 'playlist_items': '1-%d' % MOST, 'ignore_no_formats_error': False, 'cachedir': False, 'format': 'bestvideo*+bestaudio/best',
            'check_formats': False, 'noplaylist': True}
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(url, download=False)
            a = answer(info or {}, y.cookiejar.get_cookie_header)
    except yt_dlp.utils.DownloadError as e:
        inner = e.exc_info[1] if e.exc_info and len(e.exc_info) > 1 else None
        said = getattr(inner, 'orig_msg', None) or getattr(inner, 'msg', None) or str(inner or e)
        a = {'ok': False, 'why': why_not(type(inner).__name__, str(said)), 'site': site_name(key) if key else host_name(url),
             'said': type(inner).__name__ + ('' if getattr(inner, 'expected', False) else ', not expected')}
    if not a['ok']:
        a['url'] = url
    return a


def worker(folder):
    sys.path.insert(0, folder)
    import yt_dlp
    n = sum(1 for _ in yt_dlp.extractor.gen_extractor_classes())
    out = sys.stdout
    sys.stdout = sys.stderr  # (nothing but the answers goes to the app)
    print(json.dumps({'version': yt_dlp.version.__version__, 'sites': n}), file=out, flush=True)
    for line in sys.stdin:
        try:
            ask = json.loads(line)
            a = read(yt_dlp, ask['url'], bool(ask.get('any')))
        except Exception as e:  # its own mistake, not the site's: the yt-dlp before it is tried
            a = {'ok': False, 'why': 'odd', 'site': '', 'crash': type(e).__name__}
        print(json.dumps(a), file=out, flush=True)


# ---- In the app ----

def newer(a, b):
    """Whether version a is after b ("2026.12.30", "2026.12.31.232840.dev0")."""
    n = lambda v: [int(x) for x in re.findall(r'\d+', re.sub(r'\.?dev\d*$', '', v or ''))] or [0]
    return n(a) > n(b)


class Reader:
    """One process with one yt-dlp."""

    def __init__(self, folder):
        self.p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), '--worker', folder], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        hello = self.line(60)
        self.version, self.sites = (hello or {}).get('version', ''), (hello or {}).get('sites', 0)
        self.used = time.time()
        if not self.version or self.sites < 500:
            self.end()
            raise OSError('this yt-dlp does not start')

    def line(self, seconds):
        got = []
        t = threading.Thread(target=lambda: got.append(self.p.stdout.readline()), daemon=True)
        t.start()
        t.join(seconds)
        if not got or not got[0]:
            return None
        try:
            return json.loads(got[0])
        except ValueError:
            return None

    def ask(self, url, anything, seconds):
        self.used = time.time()
        try:
            self.p.stdin.write(json.dumps({'url': url, 'any': anything}) + '\n')
            self.p.stdin.flush()
        except OSError:
            return None
        a = self.line(seconds)
        self.used = time.time()
        return a

    def end(self):
        try:
            self.p.kill()
            self.p.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            pass


class Links:
    def __init__(self, data, log=print):
        self.dir, self.log = os.path.join(data, 'ytdlp'), log
        self.lock = threading.Lock()       # one link at a time
        self.looking = threading.Lock()
        self.reader, self.looked, self.said = None, 0, ''
        self.read_ok = self.read_not = 0
        self.by_site = {}

    # ---- Which yt-dlp ----

    def folders(self):
        """The ones here, newest first (the one this app came with too)."""
        out = []
        try:
            for v in os.listdir(self.dir):
                if re.fullmatch(r'[\d.]+(\.dev\d+)?', v) and os.path.isdir(os.path.join(self.dir, v, 'yt_dlp')):
                    out.append((v, os.path.join(self.dir, v)))
        except OSError:
            pass
        try:
            with open(os.path.join(BUILT_IN, 'yt_dlp', 'version.py'), encoding='utf-8') as f:
                m = re.search(r"__version__ = '([^']+)'", f.read())
            if m:
                out.append((m.group(1), BUILT_IN))
        except OSError:
            pass
        out.sort(key=lambda x: [int(n) for n in re.findall(r'\d+', re.sub(r'\.?dev\d*$', '', x[0]))], reverse=True)
        return out

    def start(self, skip=''):
        """A reader with the newest one that starts."""
        for v, folder in self.folders():
            if v == skip:
                continue
            try:
                return Reader(folder)
            except OSError as e:
                self.log('links: yt-dlp %s: %s' % (v, e))
        return None

    # ---- Reading ----

    def get(self, url, anything=False):
        t = time.time()
        if not isinstance(url, str) or len(url) > 4000 or not re.match(r'https?://[^\s]+$', url):
            return {'ok': False, 'why': 'unknown', 'site': '', 'url': ''}
        with self.lock:
            if self.reader is None or self.reader.p.poll() is not None:
                self.reader = self.start()
            if self.reader is None:
                return {'ok': False, 'why': 'odd', 'site': ''}
            a = self.reader.ask(url, anything, TAKES)
            if a is None:  # too slow, or it ended: another next time
                self.reader.end()
                self.reader = None
                a = {'ok': False, 'why': 'slow', 'site': host_name(url), 'url': url}
            elif a.get('crash'):
                before = self.start(skip=self.reader.version)
                if before is not None:
                    self.log('links: yt-dlp %s stumbled (%s): once more with %s' % (self.reader.version, a['crash'], before.version))
                    a = before.ask(url, anything, TAKES) or a
                    before.end()
        if a['ok']:
            self.read_ok += 1
        elif a['why'] != 'unknown':
            self.read_not += 1
        took = time.time() - t
        if a['ok']:
            v = a['videos'][0]
            s = v['sources'][0]
            what = '%d video%s, the first %s, %sx%s %s' % (len(a['videos']), '' if len(a['videos']) == 1 else 's', 'live' if v['live'] else '%d s' % v['seconds'], s['width'], s['height'], s['type'])
        else:
            what = a['why'] + (' (' + a['said'] + ')' if a.get('said') else '') + (' (' + a['crash'] + ')' if a.get('crash') else '')
        self.by_site[a.get('site') or '?'] = self.said = '%s: %s, in %.1f s' % (a.get('site') or 'a page', what, took)
        self.log('links: ' + self.said)
        if a.get('why') == 'odd' and time.time() - self.looked > SOONER:
            threading.Thread(target=self.look, daemon=True).start()
        for k in ('said', 'crash'):
            a.pop(k, None)
        return a

    def status(self):
        f = self.folders()
        return {'yt-dlp': self.reader.version if self.reader else f[0][0] if f else '', 'here': [v for v, _ in f], 'looked': int(self.looked), 'read': self.read_ok,
                'not': self.read_not, 'last': self.said, 'sites': dict(list(self.by_site.items())[-20:])}

    # ---- Keeping yt-dlp up ----

    def run(self):
        """From then on: the newest looked for once a day, a reader nobody used for a while let go."""
        time.sleep(90)
        while True:
            try:
                if time.time() - self.looked > LOOK_EVERY:
                    self.look()
                with self.lock:
                    if self.reader is not None and time.time() - self.reader.used > IDLE:
                        self.reader.end()
                        self.reader = None
            except Exception as e:
                self.log('links: %s' % type(e).__name__)
            time.sleep(300)

    def newest(self):
        with urllib.request.urlopen(urllib.request.Request(PYPI, headers={'User-Agent': 'HomeMedia'}), timeout=30) as r:
            o = json.load(r)
        best = ''
        for v, files in (o.get('releases') or {}).items():  # (its daily builds too: the ones its makers say to use, as sites change)
            if re.fullmatch(r'20\d\d\.\d+\.\d+(\.\d+)?(\.dev\d+)?', v) and any(f.get('packagetype') == 'bdist_wheel' and not f.get('yanked') for f in files) and newer(v, best):
                best = v
        return best

    def look(self):
        """A newer yt-dlp, if there is one: in a folder of its own, used once it has started and knows its sites."""
        if not self.looking.acquire(blocking=False):
            return ''
        try:
            self.looked = time.time()
            have = self.folders()
            try:
                v = self.newest()
            except (OSError, ValueError) as e:
                self.log('links: PyPI not reached (%s)' % type(e).__name__)
                self.looked = time.time() - LOOK_EVERY + 3600  # again in an hour
                return ''
            if not v or have and not newer(v, have[0][0]):
                self.log('links: yt-dlp %s is the newest' % (have[0][0] if have else '?'))
                return ''
            new = os.path.join(self.dir, v)
            tmp = os.path.join(self.dir, 'new')
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', '--only-binary=:all:', '--no-cache-dir', '--disable-pip-version-check', '--root-user-action=ignore',
                                '--target', tmp, 'yt-dlp==' + v], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
            if r.returncode != 0:
                self.log('links: yt-dlp %s did not go in' % v)
                shutil.rmtree(tmp, ignore_errors=True)
                return ''
            try:
                x = Reader(tmp)
                x.end()
            except OSError as e:
                self.log('links: yt-dlp %s left out: %s' % (v, e))
                shutil.rmtree(tmp, ignore_errors=True)
                return ''
            shutil.rmtree(new, ignore_errors=True)
            os.rename(tmp, new)
            with self.lock:
                if self.reader is not None:
                    self.reader.end()
                self.reader = None
            for old, folder in self.folders()[2:]:
                if folder != BUILT_IN:
                    shutil.rmtree(folder, ignore_errors=True)
            self.log('links: yt-dlp %s is in use from now on%s' % (v, ', after ' + have[0][0] if have else ''))
            return v
        finally:
            self.looking.release()


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == '--worker':
    worker(sys.argv[2])
