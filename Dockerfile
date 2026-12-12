FROM python:3.12-slim
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 service
COPY app.py ./
COPY portfolio/ portfolio/
COPY public/ public/
USER service
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
