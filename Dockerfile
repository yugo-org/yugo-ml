FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 wget && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY core/ ./core/
COPY config/ ./config/
COPY models/ ./models/
COPY data/ ./data/

EXPOSE 8088

ENV MODELS_DIR=/app/models
ENV DATA_DIR=/app/data

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8088"]
