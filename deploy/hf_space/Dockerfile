# Backend image for a Hugging Face Space (Docker SDK, free "CPU basic" hardware).
# Runs the FastAPI shield API on port 7860, the port Spaces expose.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# Install the package with only the runtime pieces the API needs:
# ONNX Runtime + tokenizer for the DeBERTa model, Chromium for page rendering.
COPY pyproject.toml ./
COPY src ./src
RUN pip install ".[onnx,files]" "transformers>=4.51,<5" "sentencepiece>=0.2,<1" "numpy>=2,<3" \
 && python -m playwright install --with-deps chromium

# The fine-tuned v5.1 model (stored with Git LFS in the Space repo).
COPY models ./models

# Spaces run containers as user 1000; the API writes runs to ./artifacts.
RUN useradd -m -u 1000 user \
 && mkdir -p /app/artifacts \
 && chown -R user /app /ms-playwright
USER user
ENV HOME=/home/user \
    SHIELD_NEURAL_MODEL_PATH=models/onnx/v5_1_deberta_base \
    SHIELD_ANNOTATE_THRESHOLD=0.345 \
    SHIELD_QUARANTINE_THRESHOLD=0.69 \
    BROWSING_MODE=dynamic \
    MAX_DISCOVERED_HOSTS=5 \
    MAX_PAGE_OPENS=5 \
    MAX_SEARCHES=3

EXPOSE 7860
CMD ["uvicorn", "webagent_shield.api:app", "--host", "0.0.0.0", "--port", "7860"]
