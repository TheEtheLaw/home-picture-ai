# Comet for Home: Comet (github.com/g0ldyy/comet, GPL-3.0) as its makers publish it, unchanged: 2.59.0, by its digest
# (the same image each time, for the Pi and for a PC). It's the one this app starts with and falls back on; newer ones
# it takes by itself, tried beside the running one first (keeper.py).
ARG COMET=sha256:3dcb2b1802bcc45ea9c1f1206088985baa88a8321ab3cb3408976356bfa8bbb3
FROM ghcr.io/g0ldyy/comet@${COMET}
ARG COMET
ARG BUILD_VERSION=test
ENV CAME_ID=${COMET} \
    CAME_NAME=2.59.0 \
    APP_VERSION=${BUILD_VERSION}

# For an image packed the newer way (zstd); the usual way needs nothing.
RUN /usr/local/bin/python3 -m pip install --no-cache-dir --no-compile --root-user-action=ignore \
        --target /app/for_home/lib zstandard==0.25.0

# How Python looks names up, in every version of Comet and here (IPv4 first and no half answers): sitecustomize.py,
# which Python loads by itself. The rest is this app's own; Comet's settings are in settings.py.
ENV PYTHONPATH=/app/for_home/names
COPY sitecustomize.py /app/for_home/names/
COPY settings.py images.py running.py front.py keeper.py home_network.py start.py /app/for_home/

# Home Assistant restarts an app whose own probe fails. Comet's looks for it on a port of its own; here the app looks
# after Comet itself, and Home Assistant's watchdog asks the app (config.yaml: /alive).
HEALTHCHECK NONE

ENTRYPOINT ["python", "-u", "/app/for_home/start.py"]
