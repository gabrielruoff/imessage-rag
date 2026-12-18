# Web app only: built React frontend + FastAPI. Data DBs are mounted, never baked in.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt
COPY *.py ./
COPY api/ api/
COPY query_tools/ query_tools/
COPY eval/ eval/
COPY --from=web /web/dist frontend/dist
ENV API_HOST=0.0.0.0 API_PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host $API_HOST --port $API_PORT"]
