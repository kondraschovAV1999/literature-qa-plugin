FROM ghcr.io/open-webui/open-webui:main

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
