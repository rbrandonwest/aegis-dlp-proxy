FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required for runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Cache dependency layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source directory code
COPY . .

# Expose the gateway proxy port
EXPOSE 8080

# Production-grade execution using fast loop loops and HTTP parsing kernels
CMD ["python3", "-m", "uvicorn", "proxy:app", "--host", "0.0.0.0", "--port", "8080", "--loop", "uvloop", "--http", "httptools", "--workers", "2"]
