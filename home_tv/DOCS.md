# Home TV apps

Home's movies and shows, live TV and Tube as three apps on a Samsung TV. A Samsung TV doesn't run Android apps, so Home's
own program runs here, on the Home Assistant machine, and the TV's three small apps show it: they draw what it says is on
the screen, send it the remote's keys, and play its films, shows and channels on the TV's own decoders.

## How it works

This app is a keeper. Home's program isn't in this repository; it comes from a computer on the home network, signed. The
first key that signs one is kept, and from then on only packages signed with that key are taken. A new version goes in
once the TV isn't using the one that runs; one that can't keep running gives way to the last that did.

- Port 8769: Home's program, for the TV's apps.
- Port 8770: this keeper. `GET /status` says how it stands, `GET /log` what happened. `POST /install` takes a signed
  package, `POST /give` something private for the program, sealed with this app's own key (made on the first start; its
  private half never leaves here).

Only the home network's own devices are answered.

Films and channels go through here on their way to the TV, as they come: the picture isn't touched. Sound the TV doesn't
take (DTS, TrueHD) is made Dolby Digital Plus on the way.

## Starting over

Stopping the app and removing it takes everything of it away, the kept key too.
