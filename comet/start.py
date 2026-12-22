"""Starts Comet for Home, once names can be looked up. When it has had to start again and again (Home Assistant's
watchdog restarts it when it stops answering), its database is put aside and it begins with a new one: everything in it
can be found again."""
import json
import os
import sys
import time

import home_network

DB = os.environ.get('DATABASE_PATH', '/data/comet.db')
STARTS = os.path.join(os.path.dirname(DB), 'starts.json')
AGAIN, WITHIN_S = 4, 20 * 60


def recent(now):
    try:
        with open(STARTS) as f:
            return [t for t in json.load(f) if isinstance(t, (int, float)) and 0 <= now - t < WITHIN_S]
    except (OSError, ValueError, TypeError):
        return []


def put_aside():
    """The database (and its journal) to .broken, in place of an older one put aside; what couldn't be moved is said."""
    for end in ('', '-wal', '-shm', '-journal'):
        if os.path.exists(DB + end):
            try:
                os.replace(DB + end, DB + '.broken' + end)
            except OSError as e:
                print('start: could not put aside %s: %s' % (DB + end, e), flush=True)


def main():
    now = time.time()
    starts = recent(now) + [now]
    if len(starts) >= AGAIN:
        print('start: started %d times in %d minutes: a new database' % (len(starts), WITHIN_S // 60), flush=True)
        put_aside()
        starts = [now]
    try:
        with open(STARTS + '.tmp', 'w') as f:
            json.dump(starts, f)
        os.replace(STARTS + '.tmp', STARTS)
    except OSError as e:
        print('start: could not keep the start times: %s' % e, flush=True)
    if '--check' in sys.argv:
        return
    try:
        if home_network.wait():
            home_network.report()
    except Exception as e:  # only words for the log: Comet starts either way
        print('start: the network check failed: %s' % e, flush=True)
    os.execv(sys.executable, [sys.executable, '-m', 'comet.main'])


if __name__ == '__main__':
    main()
