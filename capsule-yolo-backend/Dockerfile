FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=9090 \
    WORKERS=1 \
    THREADS=4

RUN apt-get update \
    && apt-get install --no-install-recommends -y git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY model.py conversion.py training.py _wsgi.py ./
COPY weights/.gitkeep ./weights/.gitkeep

EXPOSE 9090
CMD ["label-studio-ml", "start", ".", "--port", "9090"]
