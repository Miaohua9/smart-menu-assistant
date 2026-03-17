# Graph RAG (English Recipes)

This module runs the GraphRAG pipeline for the recipe dataset.

## Data

Graph import files are generated in:

- `code/graph/agent/ai_output_graph/`

To regenerate:

```bash
cd code/graph/agent
python3 run_ai_agent.py
```

## Neo4j Import

Run in Neo4j Browser or via `cypher-shell`:

```cypher
:source /var/lib/neo4j/import/neo4j_import.cypher
```

## Run

From `code/graph`:

```bash
python3 main.py
```

Ensure `DEEPSEEK_API_KEY` is set and Neo4j/Milvus are running.
