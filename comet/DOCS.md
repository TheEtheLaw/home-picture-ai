# Comet

More copies of films and episodes for Home, next to Torrentio's. This is [Comet](https://github.com/g0ldyy/comet)
(GPL-3.0) as its makers publish it, at a fixed version, set up light for one home.

## How it works

When a TV asks about a title, Comet asks four public lists at once: Comet's own public one, StremThru's, TorrentsDB's
and Peerflix's. It takes out what isn't that title, puts the rest in one list without repeats, and remembers it, so the
next time is answered at once. An answer older than 6 hours is still given at once, and the lists are asked again behind
it. A list that doesn't answer in 10 seconds is left out. Torrentio isn't asked here: Home asks it itself, and leaves out
what both have.

It holds no keys and has no accounts. Its answer is only a list: each torrent's fingerprint, name and size. Home, on the
TV, asks Real-Debrid and AllDebrid itself which copies are ready and opens them, so the keys never come here. It
downloads no films.

`GET /stream/movie/tt0060107.json` answers a film's copies, `GET /stream/series/tt0386676:3:5.json` an episode's, and
`GET /health` says it's running. The port is 8768.

## When it starts

It waits until names can be looked up, a minute at most (right after a start the Pi can take a while), then writes in its
log how each server it needs answers over IPv4 and IPv6 (the lines that start with `network:`). It uses IPv4, and IPv6
only for a name that has no IPv4 address.

## If it stops

Home Assistant's watchdog starts it again when it doesn't answer. If that happens 4 times in 20 minutes, its database is
put aside (`comet.db.broken`) and it starts with a new one: everything in it can be found again, so the database isn't
in Home Assistant's backups either. While it's off, Home plays from Torrentio and its other sources as before.

## Settings

None. The first start downloads Comet (about 420 MB) and a list of anime episodes it uses to match their numbers.
