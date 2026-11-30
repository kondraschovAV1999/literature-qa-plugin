FROM ghcr.io/open-webui/open-webui:main

USER root

COPY requirements.txt /tmp/literature-requirements.txt
RUN pip install --no-cache-dir -r /tmp/literature-requirements.txt

COPY literature_assistant /app/literature_assistant
ENV PYTHONPATH="/app:${PYTHONPATH}"

USER 0
