# Comet for Home: Comet (github.com/g0ldyy/comet, GPL-3.0) as its makers publish it, unchanged, at a fixed version:
# 2.59.0, by its digest (the same image each time, for the Pi and for a PC). Set up light, with no keys. start.py starts
# it.
FROM ghcr.io/g0ldyy/comet@sha256:3dcb2b1802bcc45ea9c1f1206088985baa88a8321ab3cb3408976356bfa8bbb3

# One process and a database in one file in the app's own data: plenty for one home.
ENV ADDON_NAME=Comet \
    FASTAPI_HOST=0.0.0.0 \
    FASTAPI_PORT=8768 \
    FASTAPI_WORKERS=1 \
    USE_GUNICORN=False \
    EXECUTOR_MAX_WORKERS=1 \
    DATABASE_TYPE=sqlite \
    DATABASE_PATH=/data/comet.db \
    PUBLIC_API_TOKEN_FILE=/data/public_api_token.txt

# The lists it asks, only when a TV asks about a title. Torrentio isn't one of them: Home asks it itself. Nothing is
# gathered in the background, and it takes no part in Comet's own network of servers.
ENV SCRAPE_COMET=live \
    SCRAPE_STREMTHRU=live \
    SCRAPE_TORRENTSDB=live \
    SCRAPE_PEERFLIX=live \
    BACKGROUND_SCRAPER_ENABLED=False \
    COMETNET_ENABLED=False

# A list that's slow is left out after 10 seconds. A title seen before is answered at once from the database; if that's
# more than 6 hours old, the lists are asked again behind it. What was found is kept 90 days after it was last seen.
ENV LIVE_SCRAPE_TIMEOUT=10 \
    LIVE_TORRENT_CACHE_TTL=21600 \
    TORRENT_CACHE_TTL=7776000

# Home's own part: IPv4 first and no half answers from a name lookup (sitecustomize.py, which Python loads by itself), a
# wait at the start until names can be looked up (home_network.py), and the start itself.
ENV PYTHONPATH=/app/for_home
COPY sitecustomize.py home_network.py start.py /app/for_home/

ENTRYPOINT ["python", "-u", "/app/for_home/start.py"]
