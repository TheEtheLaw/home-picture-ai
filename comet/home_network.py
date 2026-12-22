"""The network as this app finds it when it starts: it waits until names can be looked up (right after an app starts,
the Pi can take half a minute), then says in the log how each server it needs answers."""
import socket
import threading
import time

NEEDED = ('api.themoviedb.org', 'v3-cinemeta.strem.io', 'comet.feels.legal', 'stremthru.13377001.xyz', 'torrentsdb.com',
          'peerflix.mov', 'ghcr.io', 'pkg-containers.githubusercontent.com')
FIRST = ('api.themoviedb.org', 'github.com')
WAIT_S, CONNECT_S = 60, 4


def say(line):
    print('network: ' + line, flush=True)


def look(host, family=socket.AF_INET):
    """Its addresses, or why there are none."""
    try:
        return [a[4][0] for a in socket.getaddrinfo(host, 443, family, socket.SOCK_STREAM)], None
    except OSError as e:
        return [], e.strerror or str(e)


def wait(limit=WAIT_S, sleep=time.sleep, clock=time.monotonic):
    """Until both names are found, at most a minute; true when they were."""
    begin, tries, why = clock(), 0, None
    while True:
        tries += 1
        missing = [(h, w) for h, (a, w) in ((h, look(h)) for h in FIRST) if not a]
        took = clock() - begin
        if not missing:
            if tries > 1 or took > 3:
                say('names could be looked up after %.0f s (try %d; before that: %s)' % (took, tries, why))
            return True
        why = '; '.join('%s: %s' % m for m in missing)
        if took >= limit:
            say('names still can\'t be looked up after %.0f s, starting anyway (%s)' % (took, why))
            return False
        sleep(1)


def reach(host, family):
    """How one server answers over IPv4 or IPv6, in a few words."""
    t = time.monotonic()
    found, why = look(host, family)
    looked = (time.monotonic() - t) * 1000
    if not found:
        return 'not found (%s, %.0f ms)' % (why, looked)
    t = time.monotonic()
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(CONNECT_S)
            s.connect((found[0], 443))
        return 'answers in %.0f ms (looked up in %.0f)' % ((time.monotonic() - t) * 1000, looked)
    except OSError as e:
        return 'no answer (%s after %.1f s; looked up in %.0f ms)' % (e.strerror or e, time.monotonic() - t, looked)


def report(hosts=NEEDED):
    lines = {}

    def one(host):
        lines[host] = 'IPv4 %s; IPv6 %s' % (reach(host, socket.AF_INET), reach(host, socket.AF_INET6))

    threads = [threading.Thread(target=one, args=(h,), daemon=True) for h in hosts]
    for t in threads:
        t.start()
    end = time.monotonic() + 3 * CONNECT_S
    for t in threads:
        t.join(max(0, end - time.monotonic()))
    for h in hosts:
        say('%s: %s' % (h, lines.get(h, 'took too long')))
