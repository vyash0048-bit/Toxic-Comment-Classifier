FROM python:3.12-slim

# Create a non-root user
RUN useradd -m -u 1000 user

# Set environment variables
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000

WORKDIR /home/user/app

# Install only deployment Python dependencies from pre-built wheels (lean image for EC2 disk limits)
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy application code and inference artifacts (respects .dockerignore)
COPY --chown=user:user . .

USER user

# Expose port 5000 for the Gunicorn Flask server
EXPOSE 5000

# Single worker + 4 threads avoids duplicating TensorFlow memory across processes
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 flask_app:app"]
