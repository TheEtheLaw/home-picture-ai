# Home TV apps: a small Python keeper (run.py) for Home's own program, which isn't in here: it comes signed from the home
# network. Debian has what the program runs with: Java, ffmpeg (sound a TV doesn't take, made into one it does) and what
# Java measures letters with.
FROM python:3.12-slim-trixie

ENV PYTHONUNBUFFERED=1

RUN mkdir -p /usr/share/man/man1 \
    && apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless ffmpeg fontconfig fonts-dejavu-core openssl \
    && rm -rf /var/lib/apt/lists/*

ARG BUILD_VERSION=test
ENV BUILD_VERSION=${BUILD_VERSION}

COPY run.py /app/

CMD ["python3", "-u", "/app/run.py"]
