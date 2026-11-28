FROM python:3.12-slim

# Create a non-root user and writable app/logs directory
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/app/logs \
    && chown -R user:user /home/user/app

# Set environment variables
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000

WORKDIR /home/user/app

# Install TensorFlow CPU first and strip C++ headers (~255 MB) to fit tight EC2 root volumes
RUN pip install --no-cache-dir tensorflow-cpu \
    && rm -rf /usr/local/lib/python3.12/site-packages/tensorflow/include \
    && find /usr/local/lib/python3.12/site-packages -name "__pycache__" -type d -exec rm -rf {} +

# Install lightweight inference & web dependencies
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt \
    && find /usr/local/lib/python3.12/site-packages -name "__pycache__" -type d -exec rm -rf {} +

# Copy application code and inference artifacts (respects .dockerignore)
COPY --chown=user:user . .

USER user

# Expose port 5000 for the Gunicorn Flask server
EXPOSE 5000

# Single worker + 4 threads avoids duplicating TensorFlow memory across processes
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 flask_app:app"]
