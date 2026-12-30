# Start from a small official Linux image that already has Python 3.14.
FROM python:3.14-slim

# Print logs at once, so the hosting service shows them without delay.
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copy the library list first. Docker keeps the result of each step, so a change in
# our code does not install the libraries again.
COPY requirements.txt .
# XGBoost brings a 200 MB library for training on several GPUs. The API never uses it.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall --yes nvidia-nccl-cu13

# Install our package. --no-deps: the libraries are already there.
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .

# The model, the encoder, the alert rule and the drift reference.
COPY models/ models/

# Do not run as the administrator (root). If someone breaks in, they can do less.
RUN useradd --create-home appuser
USER appuser

# One worker on purpose: the card history lives in the memory of one process.
# The hosting service gives the port in PORT. Without it, use 8000.
CMD ["sh", "-c", "exec uvicorn fraud_detection.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
