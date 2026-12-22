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

# Home Assistant shows the app as running once this probe has answered, and restarts it when it fails. Comet's own
# looks for it on another port; here the app looks after Comet itself, and is asked whether it does (as config.yaml's
# watchdog).
HEALTHCHECK --interval=30s --timeout=8s --start-period=15s --retries=4 CMD ["bash", "-c", \
    "exec 3<>/dev/tcp/127.0.0.1/8768 && echo -e 'GET /alive HTTP/1.0\\r\\n\\r' >&3 && grep -q ' 200 ' <&3"]

ENTRYPOINT ["python", "-u", "/app/for_home/start.py"]
