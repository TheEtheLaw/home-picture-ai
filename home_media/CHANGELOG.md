# Changelog

## 1.4.1

- Links: a video that comes as pictures of several kinds and its sound apart (Instagram, Facebook) is answered with the sharpest of each kind,
  since not every TV plays each; one with no sound at all is no longer taken for a post without a video. Each video's picture is in the answer.
  A video at Reddit's own store (v.redd.it) is answered by its lists.

## 1.4.0

- The video behind a link that a phone sends to a TV (Home 4.74): a post on X, TikTok, Instagram, Reddit, Facebook or some 1,700 other sites, as
  something the TV's own player can play. `POST /link` takes the link and answers the post's videos (each one's ways to be played, the sharpest
  first, with what its server wants to see), or why there's none: no video in it, only for people signed in, gone, not a site it knows. yt-dlp
  (free, in the public domain, kept up by many people) does the reading, in a process of its own. Once a day the app looks for a newer yt-dlp,
  tries it, and uses it from then on; the one before stays for the day a new one is broken, and a site that can't be made sense of has the
  newest looked for at once. `GET /link/status` says which one is in use and how many links were read. Links are kept in memory only, never
  logged; nothing on the home network is read.

## 1.3.8

- Home's health checks' reports, kept for every TV (Home 4.13): each TV's last nightly and monthly report (every part it
  tried and what it found: ok, fixed, needs you, no answer, not here) and what needs a person there, in one place.
  `POST /health` takes a TV's report; `GET /health` answers every TV's, `GET /health?text=1` the same in lines. Plain
  words only (the TVs never send a key, a link or an address). Kept on the Pi's storage (health.json in the app's data).

## 1.3.7

- IMDb's own ratings for the TVs, from IMDb's daily files (Home 3.86): every title's rating and every episode's show,
  season and number, which IMDb makes once a day for personal use. Looked for every 6 hours; downloaded (about 65 MB)
  only when IMDb has made new ones, and read into an SQLite file in the app's data (about 90 MB), swapped in whole.
  `GET /imdb/title/ID` answers a title's rating and votes; `GET /imdb/episodes/ID` every rated episode of a show, by
  season and number; `GET /imdb/status` which day's files it has and how many. The TVs read IMDb's own pages first and
  ask here when IMDb's site turns them away (its check asked the Shield for a picture puzzle).

## 1.3.6

- His Tube history, kept for the TVs (Home 3.67): every video and short he plays in Home's Tube, on his own devices only,
  since YouTube's own history stays off. `POST /tube/history` takes what changed on a TV (each video by its id, with its
  title, channel, length, where he left off, how far he got, how many plays and when) and answers what changed on the
  other TVs since that TV last asked (a revision number), the same merge whichever copy comes first. Remove from history
  stays as a mark for 90 days, so an older copy can't bring one back; Clear history and Pause history go to every TV.
  `GET /tube/history/stats` says how many, never a title. Kept on the Pi's storage (tube-history.json in the app's
  data); nothing of it is logged but how many.

## 1.3.5

- Game day's board keeps the TVs' marks on sources that came back as another channel (Home 3.66: a provider's fresh
  stream of a channel sent another channel, and he left it within a minute). `POST /gameday/marks` takes a TV's marks
  (each source by its key only, a provider's account id and the channel's id there, with how many times and when) and
  answers every TV's; `GET /gameday/marks` gives every TV's; `POST /gameday/marks/clear` lets one go (for checks). A
  source's marks last 30 days from its last. Kept on the Pi's storage (marks.json in the app's data), so a restart keeps
  them. Never a channel's name or a link.

## 1.3.4

- One download at a time, at full speed, nothing slowed. In turn: a file a TV is waiting on a part of; the file a TV
  is playing (the latest first); its show's next episode; then the rest, the latest asked first. Every other download
  waits ("waiting (one at a time)") and goes on from where it was once its turn comes; the next one starts the moment
  one is all in. The slowing of 1.3.2 and 1.3.3 (an allowance, a full-speed part reckoned in time) is gone.

## 1.3.3

- What a TV playing needs next is reckoned in time: the next 10 minutes of its file at the file's own rate (its size
  over its running time), never less than 2 GB, at full speed; a file whose running time isn't known yet is taken as
  20 MB/s (12 GB). Only beyond that is the rest of it paced, and as the TV reads on, more of it comes inside again.
- While a TV plays, the picture previews and the scene finder work on the file playing only; every other file's wait
  (before, another episode's previews were made from the drive while one played in 4K).
- A file a TV asks for to play now counts as playing from the ask: a new title right after another isn't held back
  for 30 seconds (Home, seeing nothing come in, had played it straight from the source).
- A file's link let go or replaced stops its connection at once (the download goes on with the new one).
- `POST /test/forget` with `{"id"}` (for checks): a file's link let go, as when the app starts again; Home sends it
  again while it plays.

## 1.3.2

- A TV playing comes first. While a TV plays from the Pi, what it needs next comes in at full speed (a part it's
  waiting for, or the next 2 GB of its file); then, one at a time, the rest of what's playing and its show's next
  episode, at an allowance that starts at 8 MB/s, halves whenever a read for the TV is slow (a quarter mebibyte taking
  0.25 s or more), and grows by a quarter after 10 quick seconds; anything else waits ("waiting (a TV is playing)").
  With no TV playing for 30 seconds, everything at full speed again. Before,
  three 4K episodes coming in at once (about 36 MB/s onto a portable drive) made the one playing (about 80 Mbps)
  pause on the TV.
- A download's writes go onto the drive every 32 MiB (and out of memory, when no TV reads that file), never a pile the
  drive takes all at once; a TV's next reads are asked of the drive 64 MiB at a time.
- The next episode waits only for a file a TV played in the last 15 minutes (not for one left for another).

## 1.3.1

- Where the scene after a film's credits starts, found as soon as the film is all in (`scene.py`). Home tells the app
  where a line of dialogue comes long after the one before it near the film's end (`POST /scene`: the scene's first
  line, and where the story's last one ended), from the subtitles it reads; the app looks at the film's own key frames
  (its index's, as the picture previews), going back from that first line about every 3 seconds, till the credits show
  (mostly dark, a little light in thin lines across several rows: words), twice running; the key frames between are
  looked at one by one. Home asks what was found when the credits come (`GET /scene/<id>`) and lands 5 seconds before
  the scene. A few dozen pictures at most, one at a time, below everything else on the Pi; kept beside the file
  (`<id>.scene`) and gone with it. Asks left when the app starts again are looked for as before; a file ffprobe can't
  read (twice) is said so and not looked at again.

## 1.3.0

- Files for the TVs' own apps (`appfiles.py`): an app's films, recordings and pictures, put on the drive from the PC
  (`PUT /files/<app>/<name>`; an `X-SHA256` header, when sent, must match what came in) and played to the TVs from
  there (`GET` and `HEAD`, ranges work, so every jump is instant). Each app has its own folder in `app-files/` on the
  drive, with every file's size and SHA-256 in its index (`GET /files/<app>/`), so the PC sends only what's missing or
  changed; `DELETE` takes off one an app no longer uses. The home network only, as everything else; the app's own
  clean-ups never touch these files.

## 1.2.5

- A log of the home network's drops, told apart (`GET /net`, `GET /net?text=1`). Every 10 seconds the app looks at
  the Pi's own connection, the router (a ping) and the internet (two well-known addresses outside, by number), and it
  reads when the router's internet connection began from the router's UPnP, every ten minutes and after each drop.
  Each drop is one line in its log and in `/data/net.json` (120 days): the router restarting, or not answering
  without restarting; the internet out with the router on (its connection to the modem started over, or not); the
  router's connection starting over with no drop seen; the Pi's own connection; a TV's own (`POST /net/tv`, from
  Home); and when the app wasn't running (stopped, or without warning: the Pi lost power). No addresses are kept.

## 1.2.4

- Game day's board keeps what each TV found for a game (`POST /gameday/found`, `GET /gameday/found?game=KEY`): each
  channel by its key, why it's the game's and the guide's show; never a channel's name, a link or a sign-in. A TV
  turned on mid-game has the other TVs' finds at once, instead of reading every provider's whole guide first (a couple
  of minutes).

## 1.2.3

- A copy-protected file is known whenever a TV asks for its picture previews, also one whose length and shape the app
  had noted before 1.2.2 (it looks at the file's start once each time it starts).

## 1.2.2

- Picture previews: a copy-protected file (DRM, as YouTube's films are) is known by its start (a WebM's or Matroska's
  key, an MP4's protected track) and none are tried: `GET /previews/<id>` says "not for this file: it's copy-protected
  by DRM", and its log says so once. Its pictures can't be read by anyone but the player its owner licenses.
- A file that's all in and gave no picture in its first 12 tries is given up on (none would come: ffmpeg can't read
  its pictures), with ffmpeg's reason in the log and in what a TV is told, instead of being tried picture by picture
  for as long as a TV looks at it. Tried again when the app starts again.

## 1.2.1

- Picture previews of a file whose key frames aren't pictures on their own (YouTube's VP9, where a hidden key frame is
  shown by the frame after it): when a picture doesn't come out the quick way (the key frame alone), it's decoded with
  what follows it, and the rest of that file's pictures are made that way. Its log says so.
- When a picture doesn't come out, the log has ffmpeg's line that says why (not its last, "Conversion failed!"), with
  no path in it.

## 1.2.0

- Game day's board, shared by the TVs. Before a followed team's game, Home looks at the pictures of the channels that
  may carry it (it opens each channel's stream for a moment). Now one TV's look does for every TV: each TV sends its
  looks here and takes the others' (`POST /gameday/look`, `GET /gameday/looks?game=<key>&since=<n>`, and a look's
  picture when it showed the game, `GET /gameday/pic/<n>.jpg`). And no look opens a provider's stream while a TV plays
  from that provider (a provider can turn a TV's stream away while another TV opens its channels): each TV says which
  providers it plays from (`POST /tv/playing`, every minute while it plays; `GET /tv/playing`), and a TV asks before each look
  (`POST /gameday/claim`): not while a TV plays from the provider, and one look at a provider's channels at a time
  among all the TVs. In memory only; keys only (a provider's account id, a channel's id, a game's key), never a link,
  a channel's name or a sign-in.

## 1.1.0

- Picture previews of what the TVs play, for Home's player to show while skipping (as Plex and Jellyfin make theirs,
  from the file itself): a picture every 10 seconds, 384 wide, each from the key frame at or just before its moment;
  HDR ones tone-mapped so they look as they do on the TV. Made from the app's own copy one at a time and gently (what
  the TVs play comes first): around where a TV looks first, then on to the end, then back to the start, each once its
  part of the file is in (where each moment is comes from the file's own index: a Matroska file's cues, an MP4's
  sample tables; a file of another kind gets its pictures once it's all in). Kept beside the file and gone with it.
  `GET /previews/<id>[?near=<ms>]` says their size and spacing and which are made; `GET /previews/<id>/<n>.jpg` is one.
- ffmpeg comes with the app now (from Debian), for the previews.

## 1.0.9

- Reads a TV is waiting on are served one after the other, the one waiting longest first. A film started partway in
  reads its start, its index at the end and where it plays all at once, and the download jumped between them without
  reading any of them (seven jumps in 15 seconds), while the app spun the Pi's processor.
- A connection opened for a waiting TV reads at least 4 MB before it goes anywhere else.
- A read the TV gave up on (it hung up) stops waiting at once. It used to wait up to a minute and keep the download there.
- After the source refuses, it's tried again as soon as a TV asks for the file or waits on a part, not after the whole
  pause (5 seconds, growing to 2 minutes).
- The log says when a TV waited 5 seconds or more for a part, gave up waiting, or hung up.

## 1.0.8

- `GET /rec?all=1` lists every recording on the drive (its name and size, oldest first), so the ad AI can be tuned on
  all of them at home, not only the newest few.

## 1.0.7

- Keeps the ad watch's recordings from a TV whose recording is turned on (for tuning the ad AI on your own channels):
  each minute's file as the TV sends it (`POST /rec?name=...`), in `home-recordings` on the drive, 150 GB at most, the
  oldest going first. When the drive runs low, recordings go before anything the TVs play. `GET /rec` says how many
  there are and what the newest hold.

## 1.0.6

- Each file in the list says which parts of it are in (`spans`: byte ranges, at most 32), so Home's player bar can
  show what's on the Pi, not only what the TV has loaded.

## 1.0.5

- A watched episode stays until a later episode of the show is a fifth of the way in (Home says so: `POST /moved_on`),
  so watching it again first is instant, and a next episode that starts by itself at the end doesn't take it away. Each
  file notes its show, season and episode when Home gives them.
- A watched film stays 6 hours after it was last played, to go back to (the new setting **Hours to keep a watched
  film**); it went within minutes before.

## 1.0.4

- The next episode, waiting to come in ahead of time, starts coming in the moment a TV plays it (it could wait up to 5 s).

## 1.0.3

- A file once watched stops coming in at once (it went on to the end before, alongside the next episode); played again,
  it goes on.
- The TVs' asks are answered at once while a file comes in at full speed: what's in is noted on the drive afterwards,
  not while the TV waits (one ask took 6.8 s).

## 1.0.2

- The next episode, coming in ahead of time, hands its connection over the moment one being played starts coming in, and
  goes on from where it was once that one is all in: one connection to the source at a time.
- A copy Home doesn't want any more (another copy was picked, or it plays straight from the source now) stops coming in
  at once and goes from the drive (`POST /done` with `"why": "dropped"`).

## 1.0.1

- Mounts its drive: Home Assistant now lets an app mount a drive only when it asks for that right, so it asks
  (`SYS_ADMIN`).
- Reads each drive's filesystem and label off the drive itself (an app has no copy of the Pi's device list), so it
  knows its own drive, and Home Assistant's own disk even when that starts from USB.
- Never formats a drive that's in use on the Pi, or one it has already formatted since it started. Turning
  **Format a new drive** on again now formats a replacement drive, as it should.
- The watchdog's checks no longer leave errors in the log.

## 1.0.0

- First version: formats a new drive once (ext4, `HOMEMEDIA`) and mounts it inside the app; downloads what the TVs
  ask for over one connection, playing it to them as it comes in; a jump moves the download there first; the next
  episode comes in after the one playing; files go once watched, after 8 days unused if not watched (the setting), or
  when the drive runs low.
