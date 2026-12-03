# Use the same Python patch version verified in the Codespace.
FROM python:3.14.2-slim

# Keep Python output visible in container logs and avoid bytecode files.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Store the Hugging Face cache in a known location inside the image.
ENV HF_HOME=/opt/huggingface

WORKDIR /app

# Copy dependencies first so this layer can be reused when application code changes.
COPY requirements.txt .

# Install the verified CPU build of PyTorch from its official package index.
RUN python -m pip install --no-cache-dir \
    "torch==2.15.0+cpu" \
    --index-url https://download.pytorch.org/whl/cpu

# Install the remaining pinned dependencies from the requirements file.
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy the inference docker image ls sentiment-analysis-apiapplication into the image.
COPY app/ ./app/

# Load the pinned model once during the build so its files are cached in the image.
RUN python -c "from app.model import SentimentModel; SentimentModel()"

# At runtime, load the cached model without contacting the Hugging Face Hub.
ENV HF_HUB_OFFLINE=1

# Document the port used by the API inside the container.
EXPOSE 8000

# Start the API and listen on the container's network interface.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]