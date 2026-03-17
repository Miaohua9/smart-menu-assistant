# AI Recipe Knowledge Graph Generator
## LLM-based recipe parsing and graph-data export

### Overview
This module parses markdown recipe files with an LLM and converts them into structured data that can be imported into Neo4j or used as CSV artifacts for downstream processing.

### Key Features
- LLM-powered extraction of recipe entities and relations
- Structured output for recipes, ingredients, steps, tools, and metadata
- Batch processing for large recipe folders
- Export targets for Neo4j import and CSV analysis
- Automatic category inference from directory structure

### Quick Start
#### 1. Install dependencies
```bash
pip install -r requirements.txt
```

#### 2. Configure API key
Use environment variables or edit `config.json`:
```bash
export OPENAI_API_KEY=your_api_key
```

#### 3. Run a parsing test
```bash
python run_ai_agent.py test
# or
python run_ai_agent.py --test
```

#### 4. Batch process a recipe directory
```bash
python run_ai_agent.py --input /path/to/data/faiss/cook/dishes_normalized --output ./ai_output_graph --yes
```

### Project Layout
```text
agent/
├── recipe_ai_agent.py
├── run_ai_agent.py
├── batch_manager.py
├── amount_normalizer.py
├── config.json
├── requirements.txt
└── ai_output_graph/
    ├── nodes.csv
    ├── relationships.csv
    └── neo4j_import.cypher
```

### Directory-aware Category Inference
The pipeline supports category inference based on folder names to reduce LLM ambiguity and improve consistency. Configure the mapping in code or `config.json`.

### Data Model
#### Node Labels
- `Recipe`
- `Ingredient`
- `CookingStep`
- `CookingTool`
- `CookingMethod`
- `Category`

#### Relationship Types
- `REQUIRES`
- `CONTAINS_STEP`
- `BELONGS_TO_CATEGORY`

### Example Cypher Queries
```cypher
MATCH (r:Recipe)-[:REQUIRES]->(i:Ingredient)
WHERE toLower(i.name) CONTAINS "eggplant"
RETURN r.name
```

```cypher
MATCH (r:Recipe)-[:BELONGS_TO_CATEGORY]->(c:Category {name: "Desserts"})
RETURN r.name
```

### Utilities
#### `batch_manager.py`
- Resume interrupted batches
- Merge partial batch outputs
- Inspect and clean progress files

#### `amount_normalizer.py`
- Normalize free-form amounts into comparable values
- Convert common textual amounts into approximate numeric ranges
- Format values for display and export

### Troubleshooting
#### Authentication or API failures
- Verify the key in environment variables
- Confirm model endpoint and provider settings

#### Timeout or network issues
- Check network access
- Increase timeout and retry settings

#### JSON parsing errors from model output
- Enable fallback parsing mode
- Log raw model responses for debugging

### Performance Notes
- Process files in batches to avoid long blocking runs
- Use retry with backoff for transient API failures
- Keep batch size moderate to balance throughput and stability
