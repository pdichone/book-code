#!/bin/bash
# Start PostgreSQL 18 with pgvector in Docker.
# WARNING: this stops and removes any existing container named "pgvector".

docker stop pgvector 2>/dev/null
docker rm pgvector 2>/dev/null

docker run -d \
  --name pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_DB=postgres \
  -p 5432:5432 \
  pgvector/pgvector:pg18 || exit 1

echo "Waiting for PostgreSQL to accept connections..."
for attempt in $(seq 1 30); do
  docker exec pgvector pg_isready -U postgres && break
  sleep 1
done

docker exec pgvector psql -U postgres -c "SELECT version();"

echo ""
echo "Connection string: postgresql://postgres:postgres@localhost:5432/postgres"
echo "To connect: psql -h localhost -U postgres"
echo "    or: docker exec -it pgvector psql -U postgres"
