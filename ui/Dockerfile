FROM python:3.10-slim

WORKDIR /app

# Upgrade pip and install pyct with its extras
RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir pyct[cmd]

# Install build tools (including g++) and other necessary dependencies
RUN apt-get update && apt-get install -y build-essential

# (Optional) Install other system libraries needed by cartopy,
# for example, the GEOS and PROJ development libraries:
RUN apt-get install -y libgeos-dev libproj-dev

COPY ui/requirements.txt .
RUN pip install -r requirements.txt

COPY utils/ ./utils/
COPY ui/ ./ui/
COPY .streamlit/ ./.streamlit/
COPY data/ATO/ /data/ATO/
COPY paths.py ./

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]