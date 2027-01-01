# Home media

The media server for Home (a TV launcher). When a TV with Home plays a film or an episode, it asks this app for the
file: the app downloads the whole file onto its own USB drive over one steady connection and plays it to the TV as it
comes in. Every jump to a part that's in is instant; a jump to a part that isn't in yet moves the download there
first, then it fills in the rest. While one plays, the next episode can come in ahead of time (after the one playing).

## Setting it up

1. Plug the drive into a powered USB hub, and the hub into one of the Pi's blue USB 3 ports. Only the media drive
   should be plugged in when the app first starts.
2. Install **Home media**, then turn **Protection mode** off on its page: using a drive needs full access to the
   Pi's hardware, and the right to mount it (the app asks for that). It only applies to this app.
3. **Start** it, and keep **Start on boot** and **Watchdog** on.

On its first start the app formats the drive for itself (Linux's ext4, named `HOMEMEDIA`): **everything on the drive
is erased**. It does this once: the **Format a new drive** setting turns itself off afterwards. To format another
drive later (a replacement), turn the setting on again.

The app never touches Home Assistant's own disk or the Pi's SD card, never formats a drive under 100 GB or one in use
on the Pi, and never formats when more than one drive is plugged in. The drive is mounted inside this app only. Unplugged, the app says so
in its log and writes nothing anywhere; the TVs play from the source as before until it's back.

## Settings

- **Format a new drive** (`format_new_drive`): format the drive on the next start if it isn't this app's yet. On
  at first; it turns itself off once it has formatted one.
- **Days to keep** (`keep_days`, 1 to 30, 8 at first): a file nobody has played for this many days goes (the next
  episode waiting for the weekend, one stopped partway, or a watched episode whose next one hasn't been played). Eight,
  so one that came in on a Saturday is still there the next Saturday evening.
- **Hours to keep a watched film** (`film_hours`, 1 to 72, 6 at first): a film that's been watched stays this long
  after it was last played, to go back to.

## Picture previews

While a TV plays a film or an episode, the app makes its picture previews (a picture every 10 seconds) from its own
copy, for Home's player to show while you skip: around where you are first, then the rest as the file comes in. They
take a few seconds of the Pi's processor each at most, one at a time, below everything else. They're kept next to the
file (a few MB for a film) and go with it. Home asks for a YouTube video's too when YouTube gives none for it (made from
the video's smallest file, which the app reads through the TV). A copy-protected file (DRM, as YouTube's films are) has
none: its pictures can't be read but by the player its owner licenses, so the app says so and doesn't try.

## The scene after a film's credits

When a film has a scene after its credits (its subtitles show a line of dialogue long after the one before it, near the
end), Home tells the app where that line is. As soon as the film is all in, the app finds where the scene starts from
the film's own pictures: it looks at its key frames going back from that line, about every 3 seconds, till the credits
show (a few dozen pictures at most, one at a time, below everything else). When the credits come, Home's card skips to
5 seconds before the scene, with nothing left to look at on the TV. What it found is kept next to the file and goes with
it.

## Game day's board

Before one of your teams' games, Home looks at the pictures of the channels that may carry it, opening each channel's
stream for a moment. The TVs share those looks through the app, so one TV's look does for all of them, and no look
opens a provider's stream while a TV plays from that provider: each TV tells the app which providers it plays from
(their account ids only), and asks before each look. One look at a provider's channels at a time, among all the TVs.
Each TV also tells it which channels it found for the game (by their keys and why, never their names), so a TV turned
on mid-game has them at once. Kept in memory only (a restart starts it empty; the TVs tell it again within a minute).

## The home network's drops

A router's own log starts over when it restarts, so it can't say why the internet went out. The app watches from the
Pi, which is always on: every 10 seconds it looks at the Pi's own connection, the router (a ping), and the internet
(two well-known addresses outside, by number). From the router's UPnP it reads when the router's internet connection
began, every ten minutes and after each drop. Each drop is one line in the app's log, kept for 120 days:

- the router didn't answer, and whether it restarted (its internet connection began again in the meantime) or stayed
  on (then the Wi-Fi between it and the Pi stopped working, or it was busy or stuck);
- the internet was out with the router on, and whether the router's connection to the modem started over (the modem
  restarted, or the cable between them) or not (the modem's line, or the provider);
- the router's internet connection started over with no drop seen (back within 20 seconds);
- the Pi's own connection was down;
- a TV's own connection was down (Home says so once it's back), and whether the router answered the Pi all the while
  (then it was that TV's own link) or was out too;
- the app wasn't running for a while: stopped (an update, Home Assistant restarting) or without warning (the Pi lost
  power).

Only whether things answered is kept: no address of the home network or outside, and no device's hardware address.
UPnP needs to be on in the router (it is by default); without it, a drop of the router is kept without whether it
restarted.

## Files for the TVs' own apps

Besides what Home plays, the drive keeps files for the TVs' own apps: the films, recordings and pictures an app plays
from here, put on the drive from the PC. Each app has its own folder, with every file's size and SHA-256 kept, so the PC
sends only what's missing or changed and the app can check what it reads. They stay until the PC takes them off: the
clean-ups above never touch them, and they count against the drive's free space like anything else.

## IMDb's own ratings

IMDb makes two files once a day for personal use: every title's rating, and every episode's show, season and number.
The app looks for new ones every 6 hours and, when IMDb has made them, downloads them (about 65 MB) and reads them
into a small file of its own (about 90 MB, in the app's data), so the TVs can ask for a title's rating
(`GET /imdb/title/ID`) or every rated episode of a show by season (`GET /imdb/episodes/ID`) without reading IMDb's
pages, which can ask a TV to solve a picture puzzle. `GET /imdb/status` says which day's files it has. The TVs ask
IMDb's own pages first and come here when IMDb turns them away.

## Home's health checks

Each TV's Home checks every night, while the TV sleeps, that what it leans on still answers (its sources, sign-ins,
accounts and keys), and the Shield once a month that each source's copy is a real video. Each TV sends its last
reports here, every part it tried with what it found, and what needs you: `GET /health` answers every TV's,
`GET /health?text=1` the same in lines. Plain words only; kept in the app's data (health.json).

## Links from a phone

A link sent from a phone to a TV (Home Remote's Send) is read here: `POST /link` answers the videos of a post on X, TikTok, Instagram, Reddit,
Facebook and some 1,700 other sites for the TV's own player, or why there's none. yt-dlp does the reading; the app keeps it up by itself, looking
for a newer one once a day. `GET /link/status` says which one is in use. Posts only for people signed in aren't read (the phone can show those
itself). The links aren't logged or kept.

## What it keeps

The files the TVs asked for, on the drive only, each with a small note of which parts are in. A watched episode goes
once a later episode of its show is a fifth of the way in (so watching it again first is instant, and a next episode
that starts by itself at the end doesn't take it away); a watched film goes the hours above after it was last played;
anything nobody has played for the days above goes; and the oldest go first when the drive has less than 50 GB free.
Files being played or coming in are never removed.

The ad watch's recordings, from a TV whose recording is turned on (for tuning the ad AI on your own channels): each
minute as the TV sends it (its pictures, the sound's levels and the watch's notes; never a link), in
`home-recordings` on the drive, 150 GB at most with the oldest going first. When the drive has less than 50 GB free,
recordings go first, before any film or episode.

Links are kept in memory only: never logged, never written to the drive or anywhere else. After a restart, a file that
wasn't all in waits until a TV asks for it again with its link. The app only answers devices on the home network
(private addresses), and its log says what comes in by name only.

## How it works

Announced on the home network as `_homemedia._tcp`, port 8766.

- `POST /get` with `{"key", "url", "name", "ext", "headers", "prefetch"}`: starts (or goes on with) that file; a
  fresh link replaces an old one. `prefetch: true` (the next episode) waits until what's playing is all in. Answers
  `{"id", "play", "size", "have", "complete", "state", "rate", ...}`.
- `GET /play/<id>`: the file, with ranges (as a player asks for it). A part that isn't in yet is sent as soon as it
  comes in (the download goes there first); a TV waits at most a minute before its connection ends and it asks again.
  One download at a time, at full speed: a file a TV is waiting on a part of, then the file a TV is playing, then its
  show's next episode, then the rest (the latest asked first); the others wait and go on from where they were. While a
  TV plays, the previews and the scene finder work on the file playing only. A file asked for to play now counts as
  playing from the ask.
- `POST /done` with `{"key"}` or `{"id"}`: it's been watched; it stops coming in (a TV asking for it again starts it
  again). An episode then waits for `/moved_on`; a film goes the hours above after it was last played.
- `POST /moved_on` with `{"show", "season", "episode"}`: that episode is a fifth of the way in; the show's watched
  episodes before it go (when no TV is reading them). `/get` takes the same three, for an episode.
  With `"why": "dropped"`: it isn't wanted any more (another copy was picked); its download stops at once, and it goes
  at once when no TV is reading it.
- `POST /rec?name=<name>` with a recording's minute as the body: kept on the drive (a name used already gets a
  number). Answers what it holds (`pictures`, `full` full-size pictures and their `full_size`, `levels`, `notes`).
- `GET /rec`: how many recordings there are, their size, and what the newest hold; `GET /rec?all=1`: every one (its
  name and size, oldest first); `GET /rec/<name>`: one of them.
- `GET /net`: the home network's drops, newest first, and what's watched now (the Pi's connection, the router, the
  internet, since when the router's internet connection is up); `GET /net?text=1`: the same as text.
- `POST /net/tv` with `{"tv", "name", "kind": "wifi"|"cable", "lost", "back", "why"}` (times in ms since 1970): a
  TV's own connection was down; kept with whether the router answered the Pi meanwhile.
- `GET /status`: the drive (ready or why not, its size and free space) and the files (size, how much is in and which
  parts, how fast it's coming in, state). The watchdog uses it; Home's player bar shows the parts.
