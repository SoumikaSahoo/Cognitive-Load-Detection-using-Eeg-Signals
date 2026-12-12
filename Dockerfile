FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-training.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-training.txt
COPY . .
ENV PORT=7860 MINDWAVE_DATA_DIR=/data
RUN mkdir -p /data/data /data/models && chmod -R 777 /data
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
