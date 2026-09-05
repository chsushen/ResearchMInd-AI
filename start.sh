#!/usr/bin/env bash
set -e

# Internal FastAPI backend port (default 8000)
BACKEND_PORT="${BACKEND_PORT:-8000}"

# Public port assigned by Render or local environment (default 8501)
STREAMLIT_PORT="${PORT:-8501}"

# Prevent port conflict if Render dynamically sets PORT=8000
if [ "$STREAMLIT_PORT" = "$BACKEND_PORT" ]; then
    BACKEND_PORT="8008"
fi

export BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:${BACKEND_PORT}/api}"

echo "🚀 Starting Research Mind AI Backend (FastAPI on :${BACKEND_PORT})..."
uvicorn backend.app.main:app --host 0.0.0.0 --port "${BACKEND_PORT}" &

# Wait for backend health check
echo "⏳ Waiting for FastAPI backend to be ready..."
for i in $(seq 1 30); do
    if curl -s -f "http://127.0.0.1:${BACKEND_PORT}/api/health" > /dev/null 2>&1; then
        echo "✅ Backend is healthy on :${BACKEND_PORT}!"
        break
    fi
    sleep 0.5
done

echo "✨ Starting Research Mind AI Frontend (Streamlit on :${STREAMLIT_PORT})..."
streamlit run frontend/app.py \
    --server.port "${STREAMLIT_PORT}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false &

# Wait for any background process to exit
wait -n
