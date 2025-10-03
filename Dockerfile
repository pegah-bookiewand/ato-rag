# Use the official Python 3.10 slim image as a base
FROM --platform=linux/amd64 python:3.10-slim

# Install required system dependencies in one layer
RUN apt-get update && \
    apt-get install -y \
    wget \
    libgl1 \
    libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy the requirements file and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create the data directory (if it doesn't already exist)
RUN mkdir -p /data

# Copy the source code into the container
COPY main.py .
COPY ingestion/ ./ingestion/
# COPY data/embedding_checkpoints/ /data/embedding_checkpoints/



# Set the default command to run your application
CMD ["python", "main.py"]
