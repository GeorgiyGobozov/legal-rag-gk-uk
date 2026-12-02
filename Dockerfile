# Dockerfile for Legal RAG Assistant (GK RF & UK RF)
FROM python:3.11-slim

# Системные зависимости (включая libgomp1 для FAISS и многопоточного OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Обновление pip и настройка надежных сетевых таймаутов
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip config set global.timeout 1000 && \
    pip config set global.retries 10

# Установка PyTorch с официального зеркала download.pytorch.org (быстрый Cloudflare CDN)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124

# Копирование зависимостей и установка остальных пакетов
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование исходного кода проекта
COPY . .

# Переменные окружения для Hugging Face и PyTorch
ENV PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_ENDPOINT=https://hf-mirror.com

# Экспонируем порт 8000 (FastAPI Web App & REST API)
EXPOSE 8000

# Запуск веб-приложения на базе FastAPI (Web UI + REST API)
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
