FROM python:3.11-slim AS base

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.app.txt .
RUN pip install --no-cache-dir -r requirements.app.txt

COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
COPY sample_traffic.csv .

# Mount trained artifacts at runtime; this keeps datasets/models out of the image.
VOLUME ["/app/data/processed"]

FROM base AS dashboard
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]

FROM base AS api
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
