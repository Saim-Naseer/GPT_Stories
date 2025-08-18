FROM python:3.10-slim

WORKDIR /app

# System deps (some wheels need a compiler; git helps with a few libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && \
    rm -rf /var/lib/apt/lists/*

# 1) Cache deps
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install torch==2.3.0+cpu -f https://download.pytorch.org/whl/torch_stable.html \
    && pip install --no-cache-dir --prefer-binary -r requirements.txt

# 2) App code
COPY . .

ENV PYTHONUNBUFFERED=1
ENV PORT=8080

EXPOSE 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
