# Neo4j + Milvus Setup Guide

This guide is the working flow for this project using:

- Neo4j Browser: `http://localhost:7475`
- Neo4j login: `neo4j / graph12345`

## 1. Prerequisites

- Docker Desktop is running
- Project root is `smart-menu-assistant/`
- Ports available:
  - Neo4j: `7475`, `7687`
  - Milvus: `19530`, `9091`

## 2. Environment Variables

In `.env`:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=graph12345
NEO4J_DATABASE=neo4j
```

## 3. Start Neo4j and Milvus

From repo root:

```bash
docker compose up -d
docker compose ps
```

Expected containers:

- `neo4j-db`
- `milvus-etcd`
- `milvus-minio`
- `milvus-standalone`

Health checks:

```bash
set -a; source .env; set +a
curl http://localhost:9091/healthz
docker exec -it neo4j-db cypher-shell -u neo4j -p "$NEO4J_PASSWORD" "RETURN 1;"
```

## 4. Open Neo4j Webpage

- URL: `http://localhost:7475`
- Username: `neo4j`
- Password: `graph12345`

## 5. Import Graph Data

Import file mounted in container:

- `/var/lib/neo4j/import/neo4j_import.cypher`

Optional cleanup:

```bash
docker exec -it neo4j-db cypher-shell -u neo4j -p graph12345 "MATCH (n) DETACH DELETE n;"
```

Import:

```bash
docker exec -it neo4j-db cypher-shell -u neo4j -p graph12345 \
-f /var/lib/neo4j/import/neo4j_import.cypher
```

## 6. Verify Data Loaded

### 6.1 Verify in Terminal (`cypher-shell`)

```bash
# total nodes
docker exec -it neo4j-db cypher-shell -u neo4j -p graph12345 "MATCH (n) RETURN count(n) AS total_nodes;"

# total relationships
docker exec -it neo4j-db cypher-shell -u neo4j -p graph12345 "MATCH ()-[r]->() RETURN count(r) AS total_relationships;"

# node labels breakdown
docker exec -it neo4j-db cypher-shell -u neo4j -p graph12345 "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt ORDER BY cnt DESC;"

# relationship types breakdown
docker exec -it neo4j-db cypher-shell -u neo4j -p graph12345 "MATCH ()-[r]->() RETURN type(r) AS rel_type, count(*) AS cnt ORDER BY cnt DESC;"
```

### 6.2 Verify in Neo4j Browser

Run these in `http://localhost:7475`:

```cypher
MATCH (n) RETURN count(n) AS total_nodes;
```

```cypher
MATCH ()-[r]->() RETURN count(r) AS total_relationships;
```

```cypher
MATCH (n)
RETURN labels(n)[0] AS label, count(*) AS cnt
ORDER BY cnt DESC;
```

```cypher
MATCH ()-[r]->()
RETURN type(r) AS rel_type, count(*) AS cnt
ORDER BY cnt DESC;
```

