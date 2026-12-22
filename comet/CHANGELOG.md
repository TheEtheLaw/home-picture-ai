# Changelog

## 1.1.2

- Home Assistant showed the app as "Starting" for good (1.1.0 and 1.1.1 had no probe of their own): it has one again, so
  its watchdog looks after the app too.

## 1.1.1

- The first ask after a start took 7 seconds on the Pi (a helper process starts with it): the app now makes that one
  itself.
- What's wrong comes first in what `/updates` says, so it can be read on a TV. Fewer lines in the log.

## 1.1.0

- It takes newer versions of Comet by itself. One is tried a week after it came out, beside the running one: both are
  asked the same titles, and only when it finds as much, as quickly, does it take over, with the titles found so far. If
  it then fails, the one before it comes back. The version this app comes with is always there to fall back on.
- Every night it asks its lists for two known titles and keeps which list gave what, so one that went quiet shows.
  `/updates` says that, and which version runs; Home's nightly check (4.32) reads it.
- Fixed: a title seen before was never asked for again. Its list stayed as it was the first time, for up to 90 days,
  so what came out later didn't show. Now an answer older than 6 hours is given at once and the lists are asked again
  behind it, as was meant.
- When Comet stops or hangs, it's started again at once, and an ask in between waits for it.

## 1.0.1

- Right after it was installed, the Pi couldn't look up names for half a minute. One lookup (TMDB's, which gives a
  film's other titles) came back with its IPv6 half only, Comet kept that for 5 minutes, and every new title took 16
  seconds in that time. Now it starts only once names can be looked up (it waits a minute at most), it uses IPv4 first,
  and a half answer counts as none and is asked for again.
- At each start its log says how each server it needs answers.

## 1.0.0

- The first version (Home 4.27): Comet, as its makers publish it (version 2.59.0, November 2026), set up for one home.
  It asks four public lists about a title at once (Comet's own public one, StremThru's, TorrentsDB's and Peerflix's),
  takes out what isn't that title, puts the rest in one list and remembers it. It holds no keys and downloads nothing:
  Home, on the TV, checks and opens the copies itself.
