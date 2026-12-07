FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Ho_Chi_Minh

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY imou_edge_ai.py web_app.py nvr_recorder.py automation_hub.py test_camera.py yolo11s.onnx ./
COPY templates ./templates
COPY static ./static

EXPOSE 5000

CMD ["python", "-u", "web_app.py"]
