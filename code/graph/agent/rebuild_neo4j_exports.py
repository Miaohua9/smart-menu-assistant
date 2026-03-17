#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rebuild Neo4j export files from existing agent outputs without LLM calls.

Input priority:
1) batch_*/concepts.csv + batch_*/relationships.csv
2) output_dir/concepts.csv + output_dir/relationships.csv

Output:
- nodes.csv
- relationships.csv
- neo4j_import.cypher
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


PREDEFINED_CONCEPTS = [
    {"concept_id": "100000000", "concept_type": "Root", "name": "Culinary Concepts", "preferred_term": "Culinary Concepts", "fsn": "Culinary Concepts (Root)"},
    {"concept_id": "200000000", "concept_type": "Recipe", "name": "Recipe", "preferred_term": "Recipe", "fsn": "Recipe (Concept)"},
    {"concept_id": "300000000", "concept_type": "Ingredient", "name": "Ingredient", "preferred_term": "Ingredient", "fsn": "Ingredient (Concept)"},
    {"concept_id": "400000000", "concept_type": "CookingMethod", "name": "Cooking Method", "preferred_term": "Cooking Method", "fsn": "Cooking Method (Concept)"},
    {"concept_id": "500000000", "concept_type": "CookingTool", "name": "Cooking Tool", "preferred_term": "Cooking Tool", "fsn": "Cooking Tool (Concept)"},
    {"concept_id": "710000000", "concept_type": "Category", "name": "Appetizers", "preferred_term": "Appetizers", "fsn": "Appetizers (Recipe Category)"},
    {"concept_id": "720000000", "concept_type": "Category", "name": "Breakfast", "preferred_term": "Breakfast", "fsn": "Breakfast (Recipe Category)"},
    {"concept_id": "730000000", "concept_type": "Category", "name": "Desserts", "preferred_term": "Desserts", "fsn": "Desserts (Recipe Category)"},
    {"concept_id": "740000000", "concept_type": "Category", "name": "Drinks", "preferred_term": "Drinks", "fsn": "Drinks (Recipe Category)"},
    {"concept_id": "750000000", "concept_type": "Category", "name": "Entrees", "preferred_term": "Entrees", "fsn": "Entrees (Recipe Category)"},
    {"concept_id": "760000000", "concept_type": "Category", "name": "Sides", "preferred_term": "Sides", "fsn": "Sides (Recipe Category)"},
    {"concept_id": "770000000", "concept_type": "Category", "name": "Sauces", "preferred_term": "Sauces", "fsn": "Sauces (Recipe Category)"},
    {"concept_id": "780000000", "concept_type": "Category", "name": "Snacks", "preferred_term": "Snacks", "fsn": "Snacks (Recipe Category)"},
]


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="", errors="ignore") as f:
        return list(csv.DictReader(f))


def clean_csv_value(val):
    if val is None:
        return ""
    if isinstance(val, (list, dict)):
        try:
            return json.dumps(val, ensure_ascii=False)
        except Exception:
            return str(val)
    if isinstance(val, str):
        v = val.replace("\r\n", "\n").replace("\r", "\n")
        v = v.replace("\n", "\\n")
        v = v.replace('"', "'")
        return v
    return val


def dedupe_by(rows: Iterable[Dict[str, str]], key: str) -> List[Dict[str, str]]:
    seen = set()
    out = []
    for row in rows:
        k = row.get(key, "")
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(row)
    return out


def collect_raw_rows(output_dir: Path) -> tuple[list[dict], list[dict]]:
    batch_dirs = sorted(
        p for p in output_dir.iterdir()
        if p.is_dir() and p.name.startswith("batch_")
    )

    concept_rows: List[Dict[str, str]] = []
    rel_rows: List[Dict[str, str]] = []

    for batch_dir in batch_dirs:
        c = batch_dir / "concepts.csv"
        r = batch_dir / "relationships.csv"
        if c.exists():
            concept_rows.extend(read_csv_rows(c))
        if r.exists():
            rel_rows.extend(read_csv_rows(r))

    if not concept_rows:
        c = output_dir / "concepts.csv"
        if c.exists():
            concept_rows.extend(read_csv_rows(c))

    if not rel_rows:
        r = output_dir / "relationships.csv"
        if r.exists():
            rel_rows.extend(read_csv_rows(r))

    return concept_rows, rel_rows


def normalize_node_rows(raw_concepts: List[Dict[str, str]]) -> List[Dict[str, str]]:
    nodes_data: List[Dict[str, str]] = []

    # Always seed predefined concepts for stable graph shape.
    for concept in PREDEFINED_CONCEPTS:
        nodes_data.append({
            "nodeId": concept["concept_id"],
            "labels": concept["concept_type"],
            "name": concept["name"],
            "preferredTerm": concept.get("preferred_term", ""),
            "fsn": concept.get("fsn", ""),
            "conceptType": concept["concept_type"],
            "synonyms": "",
        })

    for concept in raw_concepts:
        # If rows are already node-shaped, keep them.
        if "nodeId" in concept and "labels" in concept:
            nodes_data.append(dict(concept))
            continue

        concept_id = concept.get("concept_id", "")
        concept_type = concept.get("concept_type", "")
        if not concept_id or not concept_type:
            continue

        node = {
            "nodeId": concept_id,
            "labels": concept_type,
            "name": concept.get("name", ""),
            "preferredTerm": concept.get("preferred_term", ""),
            "category": concept.get("category", ""),
            "conceptType": concept_type,
            "synonyms": concept.get("synonyms", ""),
            "fsn": concept.get("fsn", ""),
        }

        if concept_type == "Recipe":
            node.update({
                "cuisineType": concept.get("cuisine_type", ""),
                "prepTime": concept.get("prep_time", ""),
                "cookTime": concept.get("cook_time", ""),
                "servings": concept.get("servings", ""),
                "tags": concept.get("tags", ""),
                "filePath": concept.get("file_path", ""),
            })
        elif concept_type == "Ingredient":
            node.update({
                "amount": concept.get("amount", ""),
                "unit": concept.get("unit", ""),
                "isMain": concept.get("is_main", ""),
            })
        elif concept_type == "CookingStep":
            node.update({
                "description": concept.get("description", ""),
                "stepNumber": concept.get("step_number", ""),
                "methods": concept.get("methods", ""),
                "tools": concept.get("tools", ""),
                "timeEstimate": concept.get("time_estimate", ""),
            })

        nodes_data.append(node)

    nodes_data = [{k: clean_csv_value(v) for k, v in row.items()} for row in nodes_data]
    return dedupe_by(nodes_data, "nodeId")


def normalize_relationship_rows(raw_relationships: List[Dict[str, str]]) -> List[Dict[str, str]]:
    rels = []
    for rel in raw_relationships:
        if "startNodeId" in rel and "endNodeId" in rel:
            entry = dict(rel)
            if not entry.get("relationshipId") and rel.get("relationship_id"):
                entry["relationshipId"] = rel.get("relationship_id", "")
            if not entry.get("relationshipType") and rel.get("relationship_type"):
                entry["relationshipType"] = rel.get("relationship_type", "")
            rels.append(entry)
            continue

        source_id = rel.get("source_id", "")
        target_id = rel.get("target_id", "")
        relationship_type = rel.get("relationship_type", "")
        relationship_id = rel.get("relationship_id", "")
        if not (source_id and target_id and relationship_type):
            continue

        entry = {
            "startNodeId": source_id,
            "endNodeId": target_id,
            "relationshipType": relationship_type,
            "relationshipId": relationship_id,
        }
        for key, value in rel.items():
            if key in {"source_id", "target_id", "relationship_type", "relationship_id"}:
                continue
            entry[key] = value
        rels.append(entry)

    rels = [{k: clean_csv_value(v) for k, v in row.items()} for row in rels]
    return dedupe_by(rels, "relationshipId")


def write_csv(path: Path, rows: List[Dict[str, str]], preferred_prefix: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = set()
    for row in rows:
        keys.update(row.keys())
    headers = [h for h in preferred_prefix if h in keys] + sorted(keys - set(preferred_prefix))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)


def write_import_script(path: Path) -> None:
    script = """
// Neo4j import script (GraphRAG schema)

// Nodes (use label from CSV)
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
CALL apoc.create.node([row.labels], {
    nodeId: row.nodeId,
    name: row.name,
    preferredTerm: row.preferredTerm,
    fsn: row.fsn,
    conceptType: row.conceptType,
    category: row.category,
    cuisineType: row.cuisineType,
    prepTime: row.prepTime,
    cookTime: row.cookTime,
    servings: row.servings,
    tags: row.tags,
    filePath: row.filePath,
    amount: row.amount,
    unit: row.unit,
    isMain: CASE WHEN row.isMain = '' THEN null ELSE toBoolean(row.isMain) END,
    description: row.description,
    stepNumber: CASE WHEN row.stepNumber = '' THEN null ELSE toInteger(row.stepNumber) END,
    methods: row.methods,
    tools: row.tools,
    timeEstimate: row.timeEstimate
}) YIELD node
RETURN count(node);

// Indexes
CREATE INDEX recipe_node_id IF NOT EXISTS FOR (r:Recipe) ON (r.nodeId);
CREATE INDEX ingredient_node_id IF NOT EXISTS FOR (i:Ingredient) ON (i.nodeId);
CREATE INDEX step_node_id IF NOT EXISTS FOR (s:CookingStep) ON (s.nodeId);
CREATE INDEX category_node_id IF NOT EXISTS FOR (c:Category) ON (c.nodeId);

// Relationships (type from CSV)
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (start {nodeId: row.startNodeId})
MATCH (end {nodeId: row.endNodeId})
CALL apoc.create.relationship(start, row.relationshipType, {
    relationshipId: row.relationshipId,
    amount: row.amount,
    unit: row.unit,
    stepOrder: CASE WHEN row.step_order = '' THEN null ELSE toInteger(row.step_order) END
}, end) YIELD rel
RETURN count(rel);
""".strip() + "\n"
    path.write_text(script, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Neo4j exports from existing agent CSV outputs.")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="./ai_output_graph",
        help="Agent output directory (default: ./ai_output_graph)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    raw_concepts, raw_relationships = collect_raw_rows(output_dir)
    if not raw_concepts and not raw_relationships:
        raise RuntimeError(
            f"No input CSVs found in {output_dir}. Expected batch_* files or top-level concepts/relationships CSVs."
        )

    nodes = normalize_node_rows(raw_concepts)
    relationships = normalize_relationship_rows(raw_relationships)

    write_csv(
        output_dir / "nodes.csv",
        nodes,
        preferred_prefix=[
            "nodeId", "labels", "name", "preferredTerm", "fsn", "conceptType", "synonyms",
            "category", "cuisineType", "prepTime", "cookTime", "servings", "tags",
            "filePath", "amount", "unit", "isMain", "description", "stepNumber",
            "methods", "tools", "timeEstimate",
        ],
    )
    write_csv(
        output_dir / "relationships.csv",
        relationships,
        preferred_prefix=[
            "startNodeId", "endNodeId", "relationshipType", "relationshipId",
            "amount", "unit", "step_order",
        ],
    )
    write_import_script(output_dir / "neo4j_import.cypher")

    print(f"Rebuilt files in: {output_dir}")
    print(f"- nodes.csv: {len(nodes)} rows")
    print(f"- relationships.csv: {len(relationships)} rows")
    print("- neo4j_import.cypher: written")


if __name__ == "__main__":
    main()
