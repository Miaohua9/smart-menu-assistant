# Smart Menu Assistant

## Motivation

When cooking at home, people often do not know what to cook or how to combine the ingredients they have. For example, they may ask: How can I make street corn? What can I cook with onion and broccoli? Is there a simple and quick meal I can prepare? Can you recommend something healthy while I am trying to lose weight? Some of these questions are simple and direct, while others are more complex and involve relationships between ingredients, dishes, preferences, and goals. Helping users get accurate and useful answers to these kinds of questions is an important problem. This project was created to make that experience easier by providing clear, practical, and personalized meal suggestions, so choosing what to cook feels less confusing and more convenient.

## Dataset

This project uses **1337-Noms-The-Hacker-Cookbook**:

- Source: <https://github.com/pale-shadow/1337-Noms-The-Hacker-Cookbook>
- Evaluated subset in this repo: **67 recipes from 8 categories**

### Categories Used in Evaluation (67 Recipes)

| Category | Recipe Count |
| --- | ---: |
| APPETIZERS | 6 |
| BREAKFAST | 3 |
| DESSERTS | 9 |
| DRINKS | 11 |
| ENTREES | 26 |
| SAUCES | 4 |
| SIDES | 4 |
| SNACKS | 4 |

Notes:
- There is one additional `COOKWARE` file in the raw normalized folder; it is not counted as a recipe category.
- FAISS dataset path is `data/faiss/cook/dishes_normalized`.

## Repository Layout

- `code/faiss/` - FAISS-based pipeline
- `code/graph/` - GraphRAG pipeline and notebooks
- `data/` - dataset and graph import assets
- `docker-compose.yml` - local Neo4j + Milvus stack
- `docs/neo4j_milvus_setup.md` - Neo4j + Milvus setup and verification guide
- `.env.example` - environment variable template

## Prerequisites

- Python 3.10+
- Docker Desktop (or Docker Engine)
- An API key for an OpenAI-compatible LLM provider (DeepSeek, OpenRouter, local gateway, etc.)

## Environment Setup

Create conda env:

```bash
conda create -n smart_menu python=3.12.7
conda activate smart_menu
```

Install dependencies


Edit `.env`:

- Set one API key variable: `DEEPSEEK_API_KEY` or `OPENAI_API_KEY` or `LLM_API_KEY`
- Set provider endpoint in `DEEPSEEK_BASE_URL` / `OPENAI_BASE_URL` / `LLM_BASE_URL` (default: `https://api.deepseek.com`)
- Set `LLM_MODEL` to your target model name
- Set `NEO4J_USER` / `NEO4J_PASSWORD` for your local Neo4j instance

Load env vars in shell when needed:

```bash
set -a
source .env
set +a
```

## Neo4j + Milvus Setup

Check the full setup and verification guide in [docs/neo4j_milvus_setup.md](docs/neo4j_milvus_setup.md).

## Create Graph Import Files

Generate fresh graph import files from the dataset:

```bash
cd code/graph/agent
python3 run_ai_agent.py --input ../../../data/faiss/cook/dishes_normalized --output ./ai_output_graph --format neo4j --yes
```

Rebuild graph import files from existing batch outputs (no LLM/API call):

```bash
cd code/graph/agent
python3 rebuild_neo4j_exports.py --output-dir ./ai_output_graph
```

Generated files:
- `code/graph/agent/ai_output_graph/nodes.csv`
- `code/graph/agent/ai_output_graph/relationships.csv`
- `code/graph/agent/ai_output_graph/neo4j_import.cypher`

## Run FAISS

```bash
cd code/faiss
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On first run it builds `code/faiss/vector_index_faiss`.

## Run GraphRAG

```bash
cd code/graph
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Notebook Evaluation and Comparison

Run from `code/graph/`:

- `evaluate_graph_rag.ipynb`
- `compare_faiss_graph_rag.ipynb`

Reports are written to `code/graph/reports/`.

## FAISS vs GraphRAG (Retrieval Evaluation)

| System | context_precision | context_recall | context_f1 | mrr | map | hit_at_1 | hit_at_3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FAISS | 0.95 | 0.647 | 0.678 | 1.0 | 0.72 | 1.0 | 1.0 |
| GraphRAG | 1.00 | 0.685 | 0.739 | 1.0 | 0.84 | 1.0 | 1.0 |

## Acknowledgment

This project is based on the [all-in-rag](https://github.com/Miaohua9/all-in-rag/tree/main) project.
