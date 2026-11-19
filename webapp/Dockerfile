# Drone SAR Mission Control: Hugging Face Space (Docker SDK) or any container host.
# Build context = the bundle written by scripts/build_space.py (code + the files the app reads + weights).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
WORKDIR /app

COPY webapp/requirements.txt /app/webapp/requirements.txt
RUN pip install --no-cache-dir -r /app/webapp/requirements.txt

COPY . /app

# Hugging Face Spaces run as user 1000 and expect port 7860
RUN useradd -m -u 1000 user && chown -R user /app
USER user
EXPOSE 7860
CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "7860"]
