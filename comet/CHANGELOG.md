# Changelog

## 1.0.1

- Right after it was installed, the Pi couldn't look up names for half a minute. One lookup (TMDB's, which gives a film's
  other titles) came back with its IPv6 half only, Comet kept that for 5 minutes, and every new title took 16 seconds in
  that time. Now it starts only once names can be looked up (it waits a minute at most), it uses IPv4 first, and a half
  answer counts as none and is asked for again.
- At each start its log says how each server it needs answers.

## 1.0.0

- The first version (Home 4.27): Comet, as its makers publish it (version 2.59.0, November 2026), set up for one home. It
  asks four public lists about a title at once (Comet's own public one, StremThru's, TorrentsDB's and Peerflix's), takes
  out what isn't that title, puts the rest in one list and remembers it. It holds no keys and downloads nothing: Home,
  on the TV, checks and opens the copies itself.
