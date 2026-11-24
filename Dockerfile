# Production image for the Q&A web app (M5).
#   docker build -t amazon-qa .
#   docker run -p 8000:8000 -e GEMINI_API_KEY=... -v "$PWD/data:/app/data" amazon-qa
# The data/ folder (created by the M2 notebook) is mounted, not copied, to keep the image small.
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir pandas numpy scikit-learn pyarrow rank-bm25 requests fastapi uvicorn

COPY ragqa/ ragqa/
COPY app/ app/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
