# Home media: a small Python service. The drive's tools come from Debian (lsblk, wipefs, mount, mkfs.ext4), and so
# (1.1.0) does ffmpeg, for the picture previews; the one Python package (for being found on the network) is a ready-made
# wheel at a fixed version, as in Home picture AI. (1.4.0) yt-dlp is in a folder of its own: the app puts newer ones in its data by itself.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore

RUN apt-get update \
    && apt-get install -y --no-install-recommends util-linux mount e2fsprogs ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --only-binary=:all: zeroconf==0.154.0 ifaddr==0.2.0

RUN pip install --only-binary=:all: --no-deps --target /opt/ytdlp yt-dlp==2026.12.12

COPY server.py previews.py board.py net.py appfiles.py scene.py tubehist.py imdbdaily.py healthrep.py links.py /app/

CMD ["python3", "-u", "/app/server.py"]
