FROM ghcr.io/open-webui/open-webui:main

USER root

COPY requirements.txt /tmp/literature-requirements.txt
RUN pip install --no-cache-dir -r /tmp/literature-requirements.txt

COPY src /app/src

ENV PYTHONPATH="/app:${PYTHONPATH}"

USER 0