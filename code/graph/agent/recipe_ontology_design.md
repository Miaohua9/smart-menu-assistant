# Graph Agent Ontology Design
## Dataset-aligned schema for `code/graph/agent`

### 1. Scope and Data Source
This document describes the actual schema produced by the files under `code/graph/agent/`, mainly:
- `recipe_ai_agent.py`
- `run_ai_agent.py`
- `build_heuristics_from_dataset.py`
- `config.json`

Primary dataset path:
- `data/faiss/cook/dishes_normalized`

Recipe categories used by the agent:
- `APPETIZERS`
- `BREAKFAST`
- `DESSERTS`
- `DRINKS`
- `ENTREES`
- `SAUCES`
- `SIDES`
- `SNACKS`

Additional folder handling:
- `COOKWARE` is intentionally excluded from recipe parsing.
- Other excluded folders include `.github`, `template`, `tips`, `starsystem`, `images`, and `.ipynb_checkpoints`.

### 2. Pipeline Summary
The agent pipeline works as follows:
1. Read Markdown recipes from the dataset folder.
2. Infer category from directory name when possible.
3. Parse recipe structure with LLM + fallback parsing.
4. Build graph concepts and relationships in memory.
5. Export as:
   - generic CSV (`concepts.csv`, `relationships.csv`)
   - Neo4j CSV (`nodes.csv`, `relationships.csv`, `neo4j_import.cypher`)
   - optional RF2-style files.

### 3. Recipe Extraction Model
The parsed recipe object includes:
- `name`
- `difficulty` (integer; `0` means unknown/not provided)
- `category`
- `cuisine_type`
- `prep_time`, `cook_time`, `servings`
- `ingredients[]` with:
  - `name`, `amount`, `unit`, `category`, `is_main`
- `steps[]` with:
  - `step_number`, `description`, `methods[]`, `tools[]`, `time_estimate`
- `tags[]`
- `nutrition_info` (dict)

Ingredient category heuristics:
- `produce`
- `protein`
- `dairy`
- `starch`
- `seasoning`
- fallback: `other`

### 4. Predefined Concept Nodes
`RecipeKnowledgeGraphBuilder` initializes the following fixed concept nodes:

| concept_id | concept_type | name |
| --- | --- | --- |
| `100000000` | `Root` | Culinary Concepts |
| `200000000` | `Recipe` | Recipe |
| `300000000` | `Ingredient` | Ingredient |
| `400000000` | `CookingMethod` | Cooking Method |
| `500000000` | `CookingTool` | Cooking Tool |
| `710000000` | `Category` | Appetizers |
| `720000000` | `Category` | Breakfast |
| `730000000` | `Category` | Desserts |
| `740000000` | `Category` | Drinks |
| `750000000` | `Category` | Entrees |
| `760000000` | `Category` | Sides |
| `770000000` | `Category` | Sauces |
| `780000000` | `Category` | Snacks |

### 5. Dynamic Concept ID Strategy
Dynamic concept IDs are generated from:
- `concept_id_counter = 201000000`
- each new recipe/ingredient/step increments the counter by 1.

This means recipe and entity nodes are assigned IDs such as:
- `201000001`, `201000002`, ...

### 6. Node Labels and Properties (Neo4j Export)
Neo4j node label comes from `concept_type` via `labels` column.

Common node properties:
- `nodeId`
- `name`
- `preferredTerm`
- `fsn`
- `conceptType`
- `synonyms`
- `category` (when applicable)

Type-specific properties:

For `Recipe`:
- `cuisineType`
- `prepTime`
- `cookTime`
- `servings`
- `tags`
- `filePath`

For `Ingredient`:
- `amount`
- `unit`
- `isMain`

For `CookingStep`:
- `description`
- `stepNumber`
- `methods`
- `tools`
- `timeEstimate`

### 7. Relationship Schema (Actual)
The agent uses exactly three relationship types:

| Internal key | Exported relationshipType | Meaning |
| --- | --- | --- |
| `requires` | `REQUIRES` | Recipe requires ingredient |
| `contains_step` | `CONTAINS_STEP` | Recipe contains cooking step |
| `belongs_to_category` | `BELONGS_TO_CATEGORY` | Recipe belongs to category |

Relationship properties:
- `REQUIRES`: may include `amount`, `unit`
- `CONTAINS_STEP`: includes `step_order`
- `BELONGS_TO_CATEGORY`: no extra required fields

### 8. Category Mapping Used by Builder
For `BELONGS_TO_CATEGORY`, recipe category values map to fixed IDs:

| Category | ID |
| --- | --- |
| Appetizers | `710000000` |
| Breakfast | `720000000` |
| Desserts | `730000000` |
| Drinks | `740000000` |
| Entrees | `750000000` |
| Sides | `760000000` |
| Sauces | `770000000` |
| Snacks | `780000000` |

### 9. Export Artifacts
When `output.format = neo4j`, the agent writes:
- `nodes.csv`
- `relationships.csv`
- `neo4j_import.cypher`

The import script uses:
- `apoc.create.node([row.labels], {...})`
- `apoc.create.relationship(start, row.relationshipType, {...}, end)`

Indexes created:
- `:Recipe(nodeId)`
- `:Ingredient(nodeId)`
- `:CookingStep(nodeId)`
- `:Category(nodeId)`

### 10. Important Constraints and Notes
- Difficulty relations are not currently exported as graph relationships.
- Cooking methods and tools are captured on `CookingStep` properties (`methods`, `tools`) rather than as separate dynamic nodes/edges.
- `Root`, `CookingMethod`, and `CookingTool` exist as predefined concept nodes; current builder logic does not add recipe-to-method or recipe-to-tool edges.
- Relationship names in this project are uppercase Neo4j style (`REQUIRES`, `CONTAINS_STEP`, `BELONGS_TO_CATEGORY`), not `has_ingredient` style names.

### 11. Example Queries for Current Schema
Find recipes in Desserts:
```cypher
MATCH (r:Recipe)-[:BELONGS_TO_CATEGORY]->(c:Category {name: "Desserts"})
RETURN r.name
ORDER BY r.name
```

Find recipes that require avocado:
```cypher
MATCH (r:Recipe)-[:REQUIRES]->(i:Ingredient)
WHERE toLower(i.name) CONTAINS "avocado"
RETURN DISTINCT r.name
ORDER BY r.name
```

Find steps that use a blender:
```cypher
MATCH (r:Recipe)-[:CONTAINS_STEP]->(s:CookingStep)
WHERE toLower(s.tools) CONTAINS "blender"
RETURN r.name, s.stepNumber, s.description
ORDER BY r.name, s.stepNumber
```
