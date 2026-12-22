"""What Comet is run with, the same for every version of it: set up light for one home, with no keys."""

COMET = {
    # One process and a database in one file: plenty for one home. The TVs ask this app (front.py), and it asks Comet.
    'ADDON_NAME': 'Comet',
    'FASTAPI_HOST': '127.0.0.1',
    'FASTAPI_WORKERS': '1',
    'USE_GUNICORN': 'False',
    'EXECUTOR_MAX_WORKERS': '1',
    'DATABASE_TYPE': 'sqlite',
    # The lists it asks. Torrentio isn't one of them: Home asks it itself. "both": when a TV asks about a title for the
    # first time, and again behind an answer that's old. (Before 1.1.0 this was "live", which left out the second: a
    # title's list stayed as it was the first time it was asked for.)
    'SCRAPE_COMET': 'both',
    'SCRAPE_STREMTHRU': 'both',
    'SCRAPE_TORRENTSDB': 'both',
    'SCRAPE_PEERFLIX': 'both',
    # Nothing is gathered on its own, and it takes no part in Comet's own network of servers.
    'BACKGROUND_SCRAPER_ENABLED': 'False',
    'COMETNET_ENABLED': 'False',
    # A list that's slow is left out after 10 seconds (30 behind an answer). A title seen before is answered at once
    # from the database; if that's more than 6 hours old, the lists are asked again behind it. What was found is kept
    # 90 days after it was last seen.
    'LIVE_SCRAPE_TIMEOUT': '10',
    'BACKGROUND_SCRAPE_TIMEOUT': '30',
    'LIVE_TORRENT_CACHE_TTL': '21600',
    'TORRENT_CACHE_TTL': '7776000',
    # Its own counters: how many torrents each list gave (only this app can read them).
    'PROMETHEUS_ENABLED': 'True',
}
# The lists' names in Comet's counters, and as Home says them.
LISTS = {'comet': "Comet's own", 'stremthru': 'StremThru', 'torrentsdb': 'TorrentsDB', 'peerflix': 'Peerflix'}
# The address Home asks: its own settings (at most 60 of each size), as Home's Comet.SETTINGS.
HOME = '/eyJtYXhSZXN1bHRzUGVyUmVzb2x1dGlvbiI6NjB9'
# Titles every list has had for years (not the ones the TVs' own nightly check asks for): The Dark Knight, and Breaking
# Bad's first episode.
KNOWN = (('movie', 'tt0468569'), ('series', 'tt0903747:1:1'))
