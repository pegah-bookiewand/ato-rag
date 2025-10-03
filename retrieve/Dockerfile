FROM python:3.10-slim

WORKDIR /app

COPY retrieve/requirements.txt .
RUN pip install -r requirements.txt

COPY retrieve/src/ /app/src/
COPY utils/ /app/src/utils/


ENV PYTHONPATH="${PYTHONPATH}:/app/src"
#CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]