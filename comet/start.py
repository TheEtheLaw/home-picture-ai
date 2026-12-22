"""Starts this app: the one address the TVs ask (front.py), then Comet behind it, kept running and new (keeper.py)."""
import json
import os
import signal
import sys
import threading
import time

import front
import home_network
import images
import keeper

PORT = int(os.environ.get('PORT', 8768))
STARTS = os.path.join(keeper.DATA, 'starts.json')
AGAIN, WITHIN_S = 4, 20 * 60


def often(now):
    """Has this whole app had to start again and again (Home Assistant's watchdog restarts it when it's silent)?"""
    try:
        with open(STARTS) as f:
            starts = [t for t in json.load(f) if isinstance(t, (int, float)) and 0 <= now - t < WITHIN_S] + [now]
    except (OSError, ValueError, TypeError):
        starts = [now]
    too = len(starts) >= AGAIN
    if too:
        print('start: started %d times in %d minutes' % (len(starts), WITHIN_S // 60), flush=True)
        starts = [now]
    try:
        with open(STARTS + '.tmp', 'w') as f:
            json.dump(starts, f)
        os.replace(STARTS + '.tmp', STARTS)
    except OSError as e:
        print('start: could not keep the start times: %s' % e, flush=True)
    return too


def network():
    try:
        home_network.report()
    except Exception as e:  # only words for the log
        print('start: the network check failed: %s' % e, flush=True)


def main():
    came = {'id': os.environ['CAME_ID'], 'name': os.environ['CAME_NAME'],
            'built': images.when(os.environ['COMET_BUILD_DATE'])}
    own = []
    door = front.Front(PORT, lambda *a: own[0].own(*a) if own else None)
    keep = keeper.Keeper(door, came)
    own.append(keep)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: sys.exit(0))
    try:
        if often(time.time()):  # back to what this app came with, and a new database: all in it can be found again
            keep.state.update(running='came', before=None)
            keeper.put_aside(os.path.join(keeper.DATA, 'comet.db'), keep.say)
        if home_network.wait():
            threading.Thread(target=network, daemon=True).start()
        keep.begin()
        threading.Thread(target=keep.nights, daemon=True, name='nights').start()
        keep.keep()
    finally:
        keep.close()


if __name__ == '__main__':
    main()
