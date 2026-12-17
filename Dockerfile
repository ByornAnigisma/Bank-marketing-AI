# Python 3.12 is needed for recent scikit-learn versions (1.10 does not support 3.11)
FROM python:3.12-slim

# do not write .pyc files and show logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

# the model metadata tells us which scikit-learn version trained the model
COPY requirements-api.txt .
COPY models/model_metadata.json ./models/model_metadata.json

# install the SAME scikit-learn version as training (a pickled model must match it)
RUN pip install --no-cache-dir -r requirements-api.txt \
    "scikit-learn==$(python -c "import json; print(json.load(open('models/model_metadata.json'))['sklearn_version'])")"

# copy only what the API needs (code + trained model files)
COPY src ./src
COPY models ./models

# create the log folder and run as a normal user (safer than root)
RUN mkdir -p logs && useradd --create-home appuser && chown -R appuser /app
USER appuser

# Render sets the PORT variable; use 8000 when running locally
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT','8000') + '/health')"

CMD ["sh", "-c", "uvicorn src.bank_marketing.api:app --host 0.0.0.0 --port ${PORT:-8000}"]