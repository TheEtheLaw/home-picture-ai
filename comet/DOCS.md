# Comet

More copies of films and episodes for Home, next to Torrentio's. This is [Comet](https://github.com/g0ldyy/comet)
(GPL-3.0) as its makers publish it, set up light for one home.

## How it works

When a TV asks about a title, Comet asks four public lists at once: Comet's own public one, StremThru's, TorrentsDB's
and Peerflix's. It takes out what isn't that title, puts the rest in one list without repeats, and remembers it, so the
next time is answered at once. An answer older than 6 hours is still given at once, and the lists are asked again
behind it. A list that doesn't answer in 10 seconds is left out. Torrentio isn't asked here: Home asks it itself, and
leaves out what both have.

It holds no keys and has no accounts. Its answer is only a list: each torrent's fingerprint, name and size. Home, on the
TV, asks Real-Debrid and AllDebrid itself which copies are ready and opens them, so the keys never come here. It
downloads no films.

`GET /stream/movie/tt0060107.json` answers a film's copies, `GET /stream/series/tt0386676:3:5.json` an episode's, and
`GET /health` says it's running. The port is 8768.

## Newer versions

Every night, when no TV has asked for two hours, it looks whether Comet's makers have published a newer one (their
"latest" image on ghcr.io). A newer one is tried a week after it came out:

1. It's downloaded, each piece checked against its fingerprint, and unpacked in a folder of its own.
2. The running version and the new one are each started with an empty database and asked the same two titles.
3. The new one takes over only if it finds at least 80% as many torrents, says as much about them, is about as quick
   and holds about as much memory. It gets a copy of the titles found so far, and the asks move to it with no gap.

One that isn't as good is tried once more the next night, then every two weeks while it's the newest. If one that took
over stops three times in 20 minutes, the one before it takes over again and that version isn't tried again. The version
this app comes with is always there to fall back on.

If the lists have hardly given anything two nights running, a newer version is tried without the week's wait, and an
older one if there's none.

`GET /updates` (or `/updates?text=1`, in lines) says which version runs, which is the newest, what was tried and what
each list gave last night. Its `rows` are what Home's nightly check on the TVs shows. For a check by hand, with the
header `X-Home: 1`: `POST /updates/night` (the night's work now), `/updates/try` (the newest tried now, even if it's the
same version) and `/updates/back` (back to the one before).

## When it starts

It waits until names can be looked up, a minute at most (right after a start the Pi can take a while), then writes in
its log how each server it needs answers over IPv4 and IPv6 (the lines that start with `network:`). It uses IPv4, and
IPv6 only for a name that has no IPv4 address. Lines that start with `updates:` are about its versions and its nightly
work.

## If it stops

It's started again at once; an ask in between waits up to 18 seconds for it. If the version this app came with stops
three times in 20 minutes, its database is put aside (`comet.db.broken`) and it starts with a new one: everything in it
can be found again, so neither the database nor the unpacked versions are in Home Assistant's backups. If nothing has
run for 15 minutes all the same, Home Assistant's watchdog restarts the whole app (it asks `/alive`). While it's off,
Home plays from Torrentio and its other sources as before.

## Settings

None. The first start downloads Comet (about 420 MB) and a list of anime episodes it uses to match their numbers. A
newer version takes about 420 MB more, and at most two are kept.
