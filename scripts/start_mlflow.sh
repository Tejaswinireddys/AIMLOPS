#!/bin/bash

# Start MLflow tracking server
# This script starts the MLflow tracking server with SQLite backend

echo "Starting MLflow tracking server..."

# Create mlruns directory if it doesn't exist
mkdir -p mlruns

# Start MLflow server
mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5000 \
    --workers 1

echo "MLflow server started at http://localhost:5000"
echo "To stop the server, press Ctrl+C"

