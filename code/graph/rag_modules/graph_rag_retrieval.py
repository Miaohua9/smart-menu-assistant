"""
Graph RAG retrieval module.

Implements graph-structure-aware retrieval and reasoning.
"""

import json
import logging
import re
import unicodedata
from difflib import SequenceMatcher
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Any, Optional, Set
from dataclasses import dataclass
from enum import Enum

from langchain_core.documents import Document
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)

class QueryType(Enum):
    """Supported graph query types."""
    ENTITY_RELATION = "entity_relation"  # Relationship query between entities
    MULTI_HOP = "multi_hop"  # Multi-hop connectivity query
    SUBGRAPH = "subgraph"  # Local subgraph query
    PATH_FINDING = "path_finding"  # Path finding query
    CLUSTERING = "clustering"  # Similarity/cluster query

@dataclass
class GraphQuery:
    """Structured graph query."""
    query_type: QueryType
    source_entities: List[str]
    target_entities: List[str] = None
    relation_types: List[str] = None
    max_depth: int = 2
    max_nodes: int = 50
    constraints: Dict[str, Any] = None

@dataclass
class GraphPath:
    """Graph path structure."""
    nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    path_length: int
    relevance_score: float
    path_type: str

@dataclass
class KnowledgeSubgraph:
    """Knowledge subgraph structure."""
    central_nodes: List[Dict[str, Any]]
    connected_nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    graph_metrics: Dict[str, float]
    reasoning_chains: List[List[str]]

class GraphRAGRetrieval:
    """
    Graph RAG retrieval system.

    Core capabilities:
    1. Query intent understanding.
    2. Multi-hop graph traversal.
    3. Subgraph extraction.
    4. Topology-based reasoning.
    5. Adaptive query planning.
    """
    
    def __init__(self, config, llm_client):
        self.config = config
        self.llm_client = llm_client
        self.driver = None
        
        # Graph structure caches
        self.entity_cache = {}
        self.relation_cache = {}
        self.subgraph_cache = {}
        self.entity_name_cache = []
        
    def initialize(self):
        """Initialize Graph RAG retrieval system."""
        logger.info("Initializing Graph RAG retrieval system...")
        
        # Neo4j
        try:
            self.driver = GraphDatabase.driver(
                self.config.neo4j_uri, 
                auth=(self.config.neo4j_user, self.config.neo4j_password)
            )
            # Connectivity test
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                session.run("RETURN 1")
            logger.info("Neo4j connection successful")
        except Exception as e:
            logger.error(f"Neo4j connection failed: {e}")
            return
        
        # Warm-up graph indexes
        self._build_graph_index()
        
    def _build_graph_index(self):
        """Build graph indexes for faster retrieval."""
        logger.info("Building graph structure indexes...")
        
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                # Build entity index
                entity_query = """
                MATCH (n)
                WHERE n.nodeId IS NOT NULL
                WITH n, COUNT { (n)--() } as degree
                RETURN labels(n) as node_labels, n.nodeId as node_id, 
                       n.name as name, n.category as category, degree
                ORDER BY degree DESC
                LIMIT 1000
                """
                
                result = session.run(entity_query)
                names = []
                for record in result:
                    node_id = record["node_id"]
                    self.entity_cache[node_id] = {
                        "labels": record["node_labels"],
                        "name": record["name"],
                        "category": record["category"],
                        "degree": record["degree"]
                    }
                    if record.get("name"):
                        names.append(str(record["name"]))

                # Prefer longer entity names when matching
                self.entity_name_cache = sorted(list(set(names)), key=len, reverse=True)
                
                # Build relation-type frequency index
                relation_query = """
                MATCH ()-[r]->()
                RETURN type(r) as rel_type, count(r) as frequency
                ORDER BY frequency DESC
                """
                
                result = session.run(relation_query)
                for record in result:
                    rel_type = record["rel_type"]
                    self.relation_cache[rel_type] = record["frequency"]
                    
                logger.info(f"Index build complete: {len(self.entity_cache)}entities, {len(self.relation_cache)}relation types")
                
        except Exception as e:
            logger.error(f"Graph index build failed: {e}")
    
    def _safe_json_loads(self, text: str) -> Dict[str, Any]:
        """Best-effort JSON parsing, allowing non-JSON wrappers."""
        if not text:
            raise ValueError("empty response")
        try:
            return json.loads(text)
        except Exception:
            pass
        # Try extracting first JSON object span
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = text[start:end + 1]
            return json.loads(snippet)
        raise ValueError("no json object found")

    def _extract_entities_from_query(self, query: str, max_entities: int = 3) -> List[str]:
        """Match known entity names from query text."""
        if not self.entity_name_cache:
            return []
        q_norm = self._normalize_text(query)
        hits = []
        for name in self.entity_name_cache:
            if not name:
                continue
            name_norm = self._normalize_text(name)
            if name_norm and name_norm in q_norm:
                hits.append(name)
            if len(hits) >= max_entities:
                break
        return hits

    def _normalize_text(self, text: str) -> str:
        """Lowercase and strip diacritics for robust matching."""
        if not text:
            return ""
        text = text.lower()
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        return text

    def _expand_entity_variants(self, names: List[str]) -> List[str]:
        """Add normalized variants (remove diacritics) for matching."""
        out = []
        seen = set()
        for name in names or []:
            if not name:
                continue
            variants = {name}
            norm = self._normalize_text(name)
            if norm:
                variants.add(norm)
            for v in variants:
                if v in seen:
                    continue
                seen.add(v)
                out.append(v)
        return out

    def _rule_based_graph_query(self, query: str) -> GraphQuery:
        ""","""
        query = query.strip()
        q_lower = query.lower()

        # Category listing / recommendation
        category_aliases = {
            "drink": "Drinks",
            "drinks": "Drinks",
            "beverage": "Drinks",
            "beverages": "Drinks",
            "dessert": "Desserts",
            "desserts": "Desserts",
            "appetizer": "Appetizers",
            "appetizers": "Appetizers",
            "entree": "Entrees",
            "entrees": "Entrees",
            "main course": "Entrees",
            "breakfast": "Breakfast",
            "side": "Sides",
            "sides": "Sides",
            "snack": "Snacks",
            "snacks": "Snacks",
            "sauce": "Sauces",
            "sauces": "Sauces",
        }
        list_triggers = [
            "recommend", "suggest", "list", "show", "any", "some",
            "what are", "what's", "whats", "give me"
        ]
        if any(t in q_lower for t in list_triggers):
            for key, category in category_aliases.items():
                if key in q_lower:
                    return GraphQuery(
                        query_type=QueryType.MULTI_HOP,
                        source_entities=[category],
                        relation_types=["BELONGS_TO_CATEGORY"],
                        max_depth=2,
                        max_nodes=50
                    )

        # Recipe -> Ingredients (direct lookup)
        m = re.match(r"^(?:what ingredients (?:are in|does)|ingredients for|ingredients of|list ingredients for|list the ingredients for|provide ingredients for)\s+(.+?)[\?\.]?$", query, re.IGNORECASE)
        if m:
            name = m.group(1).strip()
            return GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[name] if name else self._extract_entities_from_query(query),
                relation_types=["REQUIRES"],
                max_depth=2,
                max_nodes=50,
                constraints={"recipe_ingredients": True}
            )

        # Recipe -> Category (direct lookup, robust patterns)
        name = self._extract_recipe_name_for_category_query(query)
        if name:
            return GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[name],
                relation_types=["BELONGS_TO_CATEGORY"],
                max_depth=2,
                max_nodes=20,
                constraints={"recipe_category": True}
            )

        # Pantry query: "if I have A and B, what can I cook?"
        pantry_terms = self._extract_pantry_ingredients(query)
        if pantry_terms:
            return GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=pantry_terms,
                relation_types=["REQUIRES"],
                max_depth=2,
                max_nodes=50,
                constraints={"ingredient_combo_lookup": True}
            )

        # Ingredient -> Recipes (string-based ingredient lookup)
        ingredient_terms = self._extract_ingredient_terms(query)
        if ingredient_terms:
            return GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=ingredient_terms,
                relation_types=["REQUIRES"],
                max_depth=2,
                max_nodes=50,
                constraints={"ingredient_lookup": True}
            )

        # Category -> Recipes
        m = re.match(r"^(?:which|what)\s+(.+?)\s+dishes[\?\.]?$", query, re.IGNORECASE)
        if m:
            name = m.group(1).strip()
            return GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[name] if name else self._extract_entities_from_query(query),
                relation_types=["BELONGS_TO_CATEGORY"],
                max_depth=2,
                max_nodes=50
            )

        # Generic fallback: try known entities
        entities = self._extract_entities_from_query(query)
        if entities:
            return GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=entities,
                relation_types=["REQUIRES", "BELONGS_TO_CATEGORY"],
                max_depth=2,
                max_nodes=50
            )

        # Final fallback: original behavior
        return GraphQuery(
            query_type=QueryType.SUBGRAPH,
            source_entities=[query],
            max_depth=2
        )

    def _extract_ingredient_terms(self, query: str) -> List[str]:
        """Extract ingredient terms from ingredient-usage queries."""
        q = query.strip()
        patterns = [
            # capture term between "use" and optional "and ..."
            r"(?:which|what)?\s*(?:dishes|recipes).*(?:use|using|with|contain|containing|include|includes)\s+(.+?)(?:\s+and\s+.*)?[\?\.]?$",
            r"(?:use|using|with|contain|containing|include|includes)\s+(.+?)(?:\s+and\s+.*)?[\?\.]?$",
        ]
        term = ""
        for p in patterns:
            m = re.search(p, q, re.IGNORECASE)
            if m:
                term = m.group(1).strip()
                break
        if not term:
            return []
        term = re.sub(r"^(some|any|the|a|an)\s+", "", term, flags=re.IGNORECASE).strip()
        # Drop trailing clause like "and other ingredients are common"
        term = re.sub(r"\band\s+other\s+ingredients?.*$", "", term, flags=re.IGNORECASE).strip()
        parts = re.split(r"\band\b|,|&", term)
        cleaned = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if re.search(r"other\s+ingredients?|common\s+ingredients?|ingredients?\s+are\s+common", p, re.IGNORECASE):
                continue
            cleaned.append(p)
        return cleaned

    def _extract_recipe_name_for_category_query(self, query: str) -> str:
        """Extract recipe name from category-style questions in multiple phrasings."""
        q = query.strip()
        patterns = [
            r"^(?:what|which)\s+category\s+(?:is|of)\s+(.+?)[\?\.]?$",
            r"^(?:what|which)\s+is\s+category\s+of\s+(.+?)[\?\.]?$",
            r"^(?:what|which)\s+category\s+does\s+(.+?)\s+belong\s+to[\?\.]?$",
            r"^(.+?)\s+belongs?\s+to\s+which\s+category[\?\.]?$",
            r"^what\s+type\s+of\s+dish\s+is\s+(.+?)[\?\.]?$",
        ]
        for p in patterns:
            m = re.match(p, q, re.IGNORECASE)
            if m:
                name = m.group(1).strip()
                # Trim common wrappers
                name = re.sub(r"^[\"'`]+|[\"'`]+$", "", name).strip()
                return name
        return ""

    def _extract_pantry_ingredients(self, query: str) -> List[str]:
        """Extract ingredients from pantry-style queries like 'if I have onion and broccoli...'."""
        q = query.strip()
        patterns = [
            r"(?:if\s+)?i\s+have\s+(.+?)(?:[,\?]|(?:\s+what\b)|(?:\s+which\b)|(?:\s+can\b)|(?:\s+should\b)|$)",
            r"i\s+only\s+have\s+(.+?)(?:[,\?]|(?:\s+what\b)|(?:\s+which\b)|(?:\s+can\b)|(?:\s+should\b)|$)",
            r"leftover[s]?\s+(.+?)(?:[,\?]|(?:\s+what\b)|(?:\s+which\b)|(?:\s+can\b)|(?:\s+should\b)|$)",
        ]
        segment = ""
        for p in patterns:
            m = re.search(p, q, re.IGNORECASE)
            if m:
                segment = m.group(1).strip()
                break
        if not segment:
            return []

        segment = re.sub(r"\([^)]*\)", " ", segment)  # remove parenthesis hints
        segment = re.sub(r"\b(just|only|some|any|my|the)\b", " ", segment, flags=re.IGNORECASE)

        parts = re.split(r",|&|\band\b|\/", segment)
        cleaned = []
        seen = set()
        stop = {
            "ingredient", "ingredients", "dish", "dishes", "recipe", "recipes",
            "food", "meal", "meals", "stuff", "things",
        }
        for p in parts:
            term = self._normalize_ingredient_token(p)
            if not term or term in stop or len(term) < 3:
                continue
            if term not in seen:
                seen.add(term)
                cleaned.append(term)
        return cleaned

    def _normalize_ingredient_token(self, text: str) -> str:
        if not text:
            return ""
        norm = self._normalize_text(text)
        norm = re.sub(r"[^a-z0-9\s]", " ", norm)
        return " ".join(norm.split())

    def _expand_ingredient_aliases(self, term: str) -> List[str]:
        """Expand a pantry term into common name variants."""
        t = self._normalize_ingredient_token(term)
        if not t:
            return []

        alias_map = {
            "onion": [
                "onion", "onions", "red onion", "red onions",
                "green onion", "green onions", "shallot", "shallots", "chopped onion"
            ],
            "broccoli": ["broccoli", "broccolini", "brocolini"],
            "broccolini": ["broccoli", "broccolini", "brocolini"],
            "pepper": [
                "pepper", "peppers", "bell pepper", "red bell pepper",
                "jalapeno", "jalapenos", "jalapeño", "jalapeños",
                "habanero", "habaneros", "black pepper", "pepper flakes"
            ],
            "jalapeno": ["jalapeno", "jalapenos", "jalapeño", "jalapeños"],
            "jalapeño": ["jalapeno", "jalapenos", "jalapeño", "jalapeños"],
        }

        out = {t}
        for key, vals in alias_map.items():
            key_norm = self._normalize_ingredient_token(key)
            val_norms = {self._normalize_ingredient_token(v) for v in vals}
            if t == key_norm or t in val_norms:
                out.add(key_norm)
                out.update(val_norms)

        # basic singular/plural support
        extra = set()
        for x in out:
            if x.endswith("s") and len(x) > 3:
                extra.add(x[:-1])
            else:
                extra.add(x + "s")
        out.update(extra)

        return sorted([x for x in out if x], key=len, reverse=True)

    def _ingredient_name_matches_term(self, ingredient_name: str, term: str) -> bool:
        ing = self._normalize_ingredient_token(ingredient_name)
        if not ing:
            return False
        candidates = self._expand_ingredient_aliases(term)
        for c in candidates:
            if len(c) < 3:
                continue
            if c in ing or ing in c:
                return True
        return False

    def _lookup_recipes_by_ingredient_combo(self, ingredients: List[str], limit: int = 10) -> List[Document]:
        """
        Pantry lookup:
        1) recipes using all requested ingredients
        2) recipes using any requested ingredient (coverage fallback)
        """
        if not ingredients or not self.driver:
            return []

        terms = [self._normalize_ingredient_token(t) for t in ingredients if self._normalize_ingredient_token(t)]
        if not terms:
            return []

        rows = []
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                rows = session.run(
                    """
                    MATCH (r:Recipe)
                    OPTIONAL MATCH (r)-[:REQUIRES]->(i:Ingredient)
                    WITH r, collect(DISTINCT i.name) as ingredients
                    RETURN r.name as name, r.category as category, ingredients
                    """
                ).data()
        except Exception as e:
            logger.error(f"Ingredient combo lookup failed: {e}")
            return []

        matched = []
        for row in rows:
            recipe_ings = row.get("ingredients") or []
            matched_terms = []
            for t in terms:
                if any(self._ingredient_name_matches_term(ing, t) for ing in recipe_ings):
                    matched_terms.append(t)
            if not matched_terms:
                continue
            missing_terms = [t for t in terms if t not in matched_terms]
            matched.append({
                "name": row.get("name"),
                "category": row.get("category") or "",
                "ingredients": recipe_ings,
                "matched_terms": matched_terms,
                "missing_terms": missing_terms,
                "match_count": len(matched_terms),
                "total_terms": len(terms),
            })

        if not matched:
            return []

        # 1) all-match first
        all_match = [m for m in matched if m["match_count"] == m["total_terms"]]
        partial = [m for m in matched if m["match_count"] < m["total_terms"]]

        all_match.sort(key=lambda x: (-x["match_count"], x["name"] or ""))
        partial.sort(key=lambda x: (-x["match_count"], x["name"] or ""))

        # 2) in partial results, prioritize coverage of different requested terms
        covered = set()
        coverage_first = []
        remaining = []
        for rec in partial:
            term_set = set(rec["matched_terms"])
            if term_set - covered:
                coverage_first.append(rec)
                covered.update(term_set)
            else:
                remaining.append(rec)

        ordered = all_match + coverage_first + remaining

        docs: List[Document] = []
        for rec in ordered[:limit]:
            name = rec["name"]
            sample_ings = rec["ingredients"][:10]
            is_all = rec["match_count"] == rec["total_terms"]
            match_type = "all_terms" if is_all else "partial_terms"
            content = (
                f"Recipe: {name}\n"
                f"Matched pantry ingredients: {', '.join(rec['matched_terms'])}\n"
                f"Missing pantry ingredients: {', '.join(rec['missing_terms']) if rec['missing_terms'] else 'None'}\n"
                f"Sample ingredients: {', '.join(sample_ings)}\n"
                f"Match type: {match_type}"
            )
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "search_type": "ingredient_combo_lookup",
                        "recipe_name": name,
                        "recipe_names": [name] if name else [],
                        "category": rec["category"],
                        "matched_terms": rec["matched_terms"],
                        "missing_terms": rec["missing_terms"],
                        "match_count": rec["match_count"],
                        "total_terms": rec["total_terms"],
                        "match_type": match_type,
                    },
                )
            )
        return docs

    def _lookup_recipes_by_ingredient(self, ingredient: str, limit: int = 10) -> List[Document]:
        """Direct ingredient-name lookup without requiring shared ingredient nodes."""
        if not ingredient or not self.driver:
            return []
        docs: List[Document] = []
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                rows = session.run(
                    """
                    MATCH (r:Recipe)-[:REQUIRES]->(i:Ingredient)
                    WHERE i.name =~ $regex
                    RETURN r.name as name, r.category as category, collect(DISTINCT i.name)[0..5] as ings
                    ORDER BY r.name
                    LIMIT $limit
                    """,
                    {"regex": self._ingredient_to_regex(ingredient), "limit": limit},
                ).data()
            for row in rows:
                name = row.get("name")
                ings = row.get("ings") or []
                content = f"Recipe: {name}\\nMatched ingredient: {ingredient}\\nSample ingredients: {', '.join(ings)}"
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "search_type": "ingredient_lookup",
                            "recipe_name": name,
                            "recipe_names": [name] if name else [],
                            "category": row.get("category") or "",
                            "matched_ingredient": ingredient,
                        },
                    )
                )
        except Exception as e:
            logger.error(f"Ingredient lookup failed: {e}")
        return docs

    def _ingredient_to_regex(self, term: str) -> str:
        """Build a regex that matches diacritics (e.g., jalapeno ~ jalapeño)."""
        if not term:
            return r"(?i).*"
        base = self._normalize_text(term)
        # Simple alias normalization
        alias_map = {
            "broccoli": "broccolini",
            "broccolini": "broccolini",
        }
        base = alias_map.get(base, base)
        mapping = {
            "a": "[aàáâäãå]",
            "e": "[eèéêë]",
            "i": "[iìíîï]",
            "o": "[oòóôöõ]",
            "u": "[uùúûü]",
            "n": "[nñ]",
            "c": "[cç]",
        }
        pattern = []
        for ch in base:
            if ch.isalnum():
                pattern.append(mapping.get(ch, ch))
            elif ch.isspace():
                pattern.append(r"\\s*")
            else:
                pattern.append(re.escape(ch))
        return r"(?i).*" + "".join(pattern) + r".*"

    def _lookup_ingredients_for_recipe(self, recipe_name: str, limit: int = 1) -> List[Document]:
        """Direct recipe->ingredients lookup for list-ingredient queries."""
        if not recipe_name or not self.driver:
            return []
        docs: List[Document] = []
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                rows = session.run(
                    """
                    MATCH (r:Recipe)
                    WHERE toLower(r.name) CONTAINS toLower($recipe)
                    WITH r
                    MATCH (r)-[:REQUIRES]->(i:Ingredient)
                    RETURN r.name as name, r.category as category, collect(i.name) as ings
                    LIMIT $limit
                    """,
                    {"recipe": recipe_name, "limit": limit},
                ).data()
            for row in rows:
                name = row.get("name")
                ings = row.get("ings") or []
                content = f"Ingredients for {name}:\n" + "\n".join(f"- {i}" for i in ings)
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "search_type": "recipe_ingredients",
                            "recipe_name": name,
                            "recipe_names": [name] if name else [],
                            "category": row.get("category") or "",
                        },
                    )
                )
        except Exception as e:
            logger.error(f"Recipe ingredients lookup failed: {e}")
        return docs

    def _lookup_category_for_recipe(self, recipe_name: str, limit: int = 1) -> List[Document]:
        """Direct recipe->category lookup for category questions."""
        if not recipe_name or not self.driver:
            return []
        docs: List[Document] = []
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                # Pull candidate list once and do robust fuzzy ranking in Python.
                rows = session.run(
                    """
                    MATCH (r:Recipe)-[:BELONGS_TO_CATEGORY]->(c:Category)
                    RETURN r.name as name, c.name as category
                    """
                ).data()

            query_norm = self._normalize_ingredient_token(recipe_name)
            query_tokens = [t for t in query_norm.split() if len(t) > 2]

            ranked = []
            for row in rows:
                name = row.get("name")
                if not name:
                    continue
                name_norm = self._normalize_ingredient_token(name)
                name_tokens = [t for t in name_norm.split() if len(t) > 2]
                if not name_norm:
                    continue

                token_overlap = len(set(query_tokens) & set(name_tokens))
                contain_bonus = 1.0 if (query_norm in name_norm or name_norm in query_norm) else 0.0
                ratio = SequenceMatcher(None, query_norm, name_norm).ratio()
                score = (token_overlap * 2.0) + (contain_bonus * 3.0) + ratio
                ranked.append((score, row))

            ranked.sort(key=lambda x: x[0], reverse=True)
            best_rows = [row for score, row in ranked if score > 0][: max(1, limit)]

            for row in best_rows:
                name = row.get("name")
                category = row.get("category") or ""
                content = f"Category for {name}: {category}"
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "search_type": "recipe_category",
                            "recipe_name": name,
                            "recipe_names": [name] if name else [],
                            "category": category,
                        },
                    )
                )
        except Exception as e:
            logger.error(f"Recipe category lookup failed: {e}")
        return docs

    def understand_graph_query(self, query: str) -> GraphQuery:
        """
        
        RAG:
        """
        # :,LLMJSON
        rule_query = self._rule_based_graph_query(query)
        if rule_query.query_type != QueryType.SUBGRAPH or rule_query.source_entities != [query]:
            return rule_query

        prompt = f"""
        You are a graph-database expert. Map the natural-language query to the existing graph schema.

        Graph schema:
        - Nodes:
          - Recipe (name, description, category, tags, prepTime, cookTime, servings)
          - Ingredient (name, category)
          - Category (name)
          - CookingStep (name, description, stepNumber)
        - Relations:
          - (Recipe)-[:REQUIRES]->(Ingredient)
          - (Recipe)-[:BELONGS_TO_CATEGORY]->(Category)
          - (Recipe)-[:CONTAINS_STEP]->(CookingStep)

        Query: {query}

        Return JSON with:
        1) query_type: entity_relation | multi_hop | subgraph | path_finding | clustering
        2) source_entities: concrete entity names likely to exist in the graph
        3) target_entities: only if the end node is constrained, else []
        4) relation_types: preferred relations (e.g., ["REQUIRES"])
        5) max_depth: 1-3
        6) constraints: optional attribute filters (e.g., time, diet)

        Example:
        Query: \"Which dishes use chicken and what vegetables do they use?\"
        {{
          \"query_type\": \"multi_hop\",
          \"source_entities\": [\"chicken\"],
          \"target_entities\": [\"vegetable\"],
          \"relation_types\": [\"REQUIRES\"],
          \"max_depth\": 3,
          \"constraints\": {{}}
        }}

        Return ONLY valid JSON, no extra text.
        """
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000
            )
            content = response.choices[0].message.content.strip()
            result = self._safe_json_loads(content)

            return GraphQuery(
                query_type=QueryType(result.get("query_type", "subgraph")),
                source_entities=result.get("source_entities", []),
                target_entities=result.get("target_entities", []),
                relation_types=result.get("relation_types", []),
                max_depth=result.get("max_depth", 2),
                max_nodes=50
            )
            
        except Exception as e:
            logger.error(f"Graph query understanding failed: {e}")
            # :
            return self._rule_based_graph_query(query)
    
    def multi_hop_traversal(self, graph_query: GraphQuery) -> List[GraphPath]:
        """
        :RAG
        
        """
        logger.info(f"Running multi-hop traversal: {graph_query.source_entities} -> {graph_query.target_entities}")
        
        paths = []
        
        if not self.driver:
            logger.error("Neo4j connection not established")
            return paths
            
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                # 
                source_entities = self._expand_entity_variants(graph_query.source_entities)
                target_keywords = self._expand_entity_variants(graph_query.target_entities or [])
                max_depth = graph_query.max_depth
                relation_types = graph_query.relation_types or []

                recipe_filter_clause = ""
                if relation_types and ("REQUIRES" in relation_types or "BELONGS_TO_CATEGORY" in relation_types):
                    recipe_filter_clause = """
                    AND ANY(n IN nodes(path) WHERE 'Recipe' IN labels(n))
                    """
                
                # 
                if graph_query.query_type == QueryType.MULTI_HOP:
                    # 
                    target_filter_clause = ""
                    if target_keywords:
                        target_filter_clause = """
                    AND ANY(kw IN $target_keywords WHERE
                        (target.name IS NOT NULL AND (toLower(toString(target.name)) CONTAINS toLower(kw) OR toLower(kw) CONTAINS toLower(toString(target.name)))) OR
                        (target.category IS NOT NULL AND (toLower(toString(target.category)) CONTAINS toLower(kw) OR toLower(kw) CONTAINS toLower(toString(target.category))))
                    )"""

                    relation_filter_clause = ""
                    if relation_types:
                        relation_filter_clause = """
                    AND ALL(rel IN relationships(path) WHERE type(rel) IN $relation_types)"""
                    
                    cypher_query = f"""
                    // 
                    UNWIND $source_entities as source_name
                    MATCH (source)
                    WHERE (source.name IS NOT NULL AND toLower(source.name) CONTAINS toLower(source_name))
                       OR source.nodeId = source_name
                    
                    // 
                    MATCH path = (source)-[*1..{max_depth}]-(target)
                    WHERE NOT source = target{target_filter_clause}{relation_filter_clause}{recipe_filter_clause}
                    
                    // 
                    WITH path, source, target,
                         length(path) as path_len,
                         relationships(path) as rels,
                         nodes(path) as path_nodes
                    
                    // : + Node  + 
                    WITH path, source, target, path_len, rels, path_nodes,
                         (1.0 / path_len) + 
                         (REDUCE(s = 0.0, n IN path_nodes | s + COUNT {{ (n)--() }}) / 10.0 / size(path_nodes)) +
                         (CASE WHEN ANY(r IN rels WHERE type(r) IN $relation_types) THEN 0.3 ELSE 0.0 END) as relevance
                    
                    ORDER BY relevance DESC
                    LIMIT 20
                    
                    RETURN path, source, target, path_len,
                           [n IN path_nodes | {{
                               nodeId: n.nodeId,
                               name: n.name,
                               labels: labels(n),
                               category: n.category
                           }}] as path_nodes,
                           [r IN rels | {{ type: type(r) }}] as rels,
                           relevance
                    """
                    
                    params = {
                        "source_entities": source_entities,
                        "relation_types": relation_types
                    }
                    if target_keywords:
                        params["target_keywords"] = target_keywords
                    
                    result = session.run(cypher_query, params)
                    
                    for record in result:
                        path_data = self._parse_neo4j_path(record)
                        if path_data:
                            paths.append(path_data)
                
                elif graph_query.query_type == QueryType.ENTITY_RELATION:
                    # 
                    paths.extend(self._find_entity_relations(graph_query, session))
                
                elif graph_query.query_type == QueryType.PATH_FINDING:
                    # 
                    paths.extend(self._find_shortest_paths(graph_query, session))
                    
        except Exception as e:
            logger.error(f"Multi-hop traversal failed: {e}")
            
        logger.info(f"Multi-hop traversal complete, found  {len(paths)}  paths")
        return paths
    
    def extract_knowledge_subgraph(self, graph_query: GraphQuery) -> KnowledgeSubgraph:
        """
        :
        RAG
        """
        logger.info(f"Extracting knowledge subgraph: {graph_query.source_entities}")
        
        if not self.driver:
            logger.error("Neo4j connection not established")
            return self._fallback_subgraph_extraction(graph_query)
        
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                # (APOC)
                cypher_query = f"""
                // 
                UNWIND $source_entities as entity_name
                MATCH (source)
                WHERE source.name CONTAINS entity_name 
                   OR source.nodeId = entity_name
                
                // 
                MATCH (source)-[r*1..{graph_query.max_depth}]-(neighbor)
                WITH source, collect(DISTINCT neighbor) as neighbors, 
                     collect(DISTINCT r) as relationships
                WHERE size(neighbors) <= $max_nodes
                
                // 
                WITH source, neighbors, relationships,
                     size(neighbors) as node_count,
                     size(relationships) as rel_count
                
                RETURN 
                    source,
                    neighbors[0..{graph_query.max_nodes}] as nodes,
                    relationships[0..{graph_query.max_nodes}] as rels,
                    {{
                        node_count: node_count,
                        relationship_count: rel_count,
                        density: CASE WHEN node_count > 1 THEN toFloat(rel_count) / (node_count * (node_count - 1) / 2) ELSE 0.0 END
                    }} as metrics
                """
                
                result = session.run(cypher_query, {
                    "source_entities": graph_query.source_entities,
                    "max_nodes": graph_query.max_nodes
                })
                
                record = result.single()
                if record:
                    return self._build_knowledge_subgraph(record)
                    
        except Exception as e:
            logger.error(f"Subgraph extraction failed: {e}")
            
        # :
        return self._fallback_subgraph_extraction(graph_query)
    
    def graph_structure_reasoning(self, subgraph: KnowledgeSubgraph, query: str) -> List[str]:
        """
        :RAG
        ,
        """
        reasoning_chains = []
        
        try:
            # 1. 
            reasoning_patterns = self._identify_reasoning_patterns(subgraph)
            
            # 2. 
            for pattern in reasoning_patterns:
                chain = self._build_reasoning_chain(pattern, subgraph)
                if chain:
                    reasoning_chains.append(chain)
            
            # 3. 
            validated_chains = self._validate_reasoning_chains(reasoning_chains, query)
            
            logger.info(f"Graph-structure reasoning complete, generated {len(validated_chains)} reasoning chains")
            return validated_chains
            
        except Exception as e:
            logger.error(f"Graph-structure reasoning failed: {e}")
            return []
    
    def adaptive_query_planning(self, query: str) -> List[GraphQuery]:
        """
        :
        """
        # 
        complexity_score = self._analyze_query_complexity(query)
        
        query_plans = []
        
        if complexity_score < 0.3:
            # :
            plan = GraphQuery(
                query_type=QueryType.ENTITY_RELATION,
                source_entities=[query],
                max_depth=1,
                max_nodes=20
            )
            query_plans.append(plan)
            
        elif complexity_score < 0.7:
            # :
            plan = GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[query],
                max_depth=2,
                max_nodes=50
            )
            query_plans.append(plan)
            
        else:
            # : + 
            plan1 = GraphQuery(
                query_type=QueryType.SUBGRAPH,
                source_entities=[query],
                max_depth=3,
                max_nodes=100
            )
            plan2 = GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[query],
                max_depth=3,
                max_nodes=50
            )
            query_plans.extend([plan1, plan2])
            
        return query_plans
    
    def graph_rag_search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        RAG:RAG
        """
        logger.info(f"Starting Graph RAG retrieval: {query}")
        
        if not self.driver:
            logger.warning("Neo4j connection not established, returning empty results")
            return []
        
        # 1. 
        graph_query = self.understand_graph_query(query)
        # 
        if graph_query.query_type == QueryType.ENTITY_RELATION:
            graph_query.query_type = QueryType.MULTI_HOP
        logger.info(f"Query type: {graph_query.query_type.value}")
        
        results = []
        
        try:
            # Fast path: pantry ingredient combination lookup
            if graph_query.constraints and graph_query.constraints.get("ingredient_combo_lookup"):
                docs = self._lookup_recipes_by_ingredient_combo(graph_query.source_entities or [], limit=max(top_k, 10))
                if docs:
                    return docs[:top_k] if top_k else docs

            # Fast path: ingredient lookup without relying on shared ingredient nodes
            if graph_query.constraints and graph_query.constraints.get("ingredient_lookup"):
                docs = []
                for term in graph_query.source_entities or []:
                    docs.extend(self._lookup_recipes_by_ingredient(term, limit=top_k))
                if docs:
                    return docs[:top_k] if top_k else docs

            # Fast path: direct recipe->ingredients lookup
            if graph_query.constraints and graph_query.constraints.get("recipe_ingredients"):
                name = (graph_query.source_entities or [None])[0]
                docs = self._lookup_ingredients_for_recipe(name, limit=1)
                if docs:
                    return docs

            # Fast path: direct recipe->category lookup
            if graph_query.constraints and graph_query.constraints.get("recipe_category"):
                name = (graph_query.source_entities or [None])[0]
                docs = self._lookup_category_for_recipe(name, limit=1)
                if docs:
                    return docs

            # 2. 
            if graph_query.query_type in [QueryType.MULTI_HOP, QueryType.PATH_FINDING]:
                #  / 
                paths = self.multi_hop_traversal(graph_query)
                results.extend(self._paths_to_documents(paths, query))
                
            elif graph_query.query_type in [QueryType.SUBGRAPH, QueryType.CLUSTERING]:
                #  / :""
                subgraph = self.extract_knowledge_subgraph(graph_query)
                
                # 
                reasoning_chains = self.graph_structure_reasoning(subgraph, query)
                
                results.extend(self._subgraph_to_documents(subgraph, reasoning_chains, query))
                
            elif graph_query.query_type == QueryType.ENTITY_RELATION:
                # ( / )
                paths = self.multi_hop_traversal(graph_query)
                results.extend(self._paths_to_documents(paths, query))
            
            # 3. 
            results = self._rank_by_graph_relevance(results, query)
            
            logger.info(f"Graph RAG retrieval complete, returned  {len(results[:top_k])}  results")
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Graph RAG retrieval failed: {e}")
            return []
    
    # ==========  ==========
    
    def _parse_neo4j_path(self, record) -> Optional[GraphPath]:
        """Neo4j"""
        try:
            path_nodes = []
            for node in record["path_nodes"]:
                if isinstance(node, dict):
                    labels = node.get("labels") or []
                    props = dict(node)
                    path_nodes.append({
                        "id": node.get("nodeId", ""),
                        "name": node.get("name", ""),
                        "labels": list(labels),
                        "properties": props
                    })
                else:
                    path_nodes.append({
                        "id": node.get("nodeId", ""),
                        "name": node.get("name", ""),
                        "labels": list(node.labels),
                        "properties": dict(node)
                    })
            
            relationships = []
            for rel in record["rels"]:
                if isinstance(rel, dict):
                    relationships.append({
                        "type": rel.get("type", "related"),
                        "properties": dict(rel)
                    })
                else:
                    relationships.append({
                        "type": type(rel).__name__,
                        "properties": dict(rel)
                    })
            
            return GraphPath(
                nodes=path_nodes,
                relationships=relationships,
                path_length=record["path_len"],
                relevance_score=record["relevance"],
                path_type="multi_hop"
            )
            
        except Exception as e:
            logger.error(f"Path parsing failed: {e}")
            return None
    
    def _build_knowledge_subgraph(self, record) -> KnowledgeSubgraph:
        """"""
        try:
            def _node_to_dict(node):
                props = dict(node)
                return {**props, "labels": list(node.labels)}

            central_nodes = [_node_to_dict(record["source"])]
            connected_nodes = [_node_to_dict(node) for node in record["nodes"]]

            relationships = []
            raw_rels = record["rels"]
            for rel_item in raw_rels:
                rel_list = rel_item if isinstance(rel_item, list) else [rel_item]
                for rel in rel_list:
                    rel_props = dict(rel)
                    rel_type = getattr(rel, "type", None) or type(rel).__name__
                    relationships.append({**rel_props, "type": rel_type})
            
            return KnowledgeSubgraph(
                central_nodes=central_nodes,
                connected_nodes=connected_nodes,
                relationships=relationships,
                graph_metrics=record["metrics"],
                reasoning_chains=[]
            )
        except Exception as e:
            logger.error(f"Knowledge subgraph build failed: {e}")
            return KnowledgeSubgraph(
                central_nodes=[],
                connected_nodes=[],
                relationships=[],
                graph_metrics={},
                reasoning_chains=[]
            )

    def _extract_recipe_names_from_nodes(self, nodes: List[Dict[str, Any]]) -> List[str]:
        """Node Recipe"""
        names = []
        seen = set()
        for node in nodes or []:
            labels = node.get("labels") or []
            if "Recipe" in labels:
                name = node.get("name")
                if name and name not in seen:
                    seen.add(name)
                    names.append(name)
        return names
    
    def _paths_to_documents(self, paths: List[GraphPath], query: str) -> List[Document]:
        """Document"""
        documents = []
        
        for i, path in enumerate(paths):
            # 
            path_desc = self._build_path_description(path)
            recipe_names = self._extract_recipe_names_from_nodes(path.nodes)
            recipe_name = recipe_names[0] if recipe_names else (path.nodes[0].get("name", "Graph result") if path.nodes else "Graph result")
            
            doc = Document(
                page_content=path_desc,
                metadata={
                    "search_type": "graph_path",
                    "path_length": path.path_length,
                    "relevance_score": path.relevance_score,
                    "path_type": path.path_type,
                    "node_count": len(path.nodes),
                    "relationship_count": len(path.relationships),
                    "recipe_name": recipe_name,
                    "recipe_names": recipe_names,
                    "node_names": [n.get("name") for n in path.nodes if n.get("name")]
                }
            )
            documents.append(doc)
            
        return documents
    
    def _subgraph_to_documents(self, subgraph: KnowledgeSubgraph, 
                              reasoning_chains: List[str], query: str) -> List[Document]:
        """Document"""
        documents = []
        
        # 
        subgraph_desc = self._build_subgraph_description(subgraph)
        all_nodes = (subgraph.central_nodes or []) + (subgraph.connected_nodes or [])
        recipe_names = self._extract_recipe_names_from_nodes(all_nodes)
        recipe_name = recipe_names[0] if recipe_names else (subgraph.central_nodes[0].get("name", "Subgraph") if subgraph.central_nodes else "Subgraph")
        
        doc = Document(
            page_content=subgraph_desc,
            metadata={
                "search_type": "knowledge_subgraph",
                "node_count": len(subgraph.connected_nodes),
                "relationship_count": len(subgraph.relationships),
                "graph_density": subgraph.graph_metrics.get("density", 0.0),
                "reasoning_chains": reasoning_chains,
                "recipe_name": recipe_name,
                "recipe_names": recipe_names
            }
        )
        documents.append(doc)
        
        return documents
    
    def _build_path_description(self, path: GraphPath) -> str:
        """"""
        if not path.nodes:
            return "Empty path"
            
        desc_parts = []
        for i, node in enumerate(path.nodes):
            desc_parts.append(node.get("name", f"Node {i}"))
            if i < len(path.relationships):
                rel_type = path.relationships[i].get("type", "related")
                desc_parts.append(f" --{rel_type}--> ")
        
        return "".join(desc_parts)
    
    def _build_subgraph_description(self, subgraph: KnowledgeSubgraph) -> str:
        """"""
        central_names = [node.get("name", "Unknown") for node in subgraph.central_nodes]
        node_count = len(subgraph.connected_nodes)
        rel_count = len(subgraph.relationships)
        
        return f"Knowledge network about {', '.join(central_names)} with {node_count} concepts and {rel_count} relations."
    
    def _rank_by_graph_relevance(self, documents: List[Document], query: str) -> List[Document]:
        """"""
        return sorted(documents, 
                     key=lambda x: x.metadata.get("relevance_score", 0.0), 
                     reverse=True)
    
    def _analyze_query_complexity(self, query: str) -> float:
        """"""
        complexity_indicators = ["what", "how", "why", "which", "relationship", "impact", "reason"]
        score = sum(1 for indicator in complexity_indicators if indicator in query)
        return min(score / len(complexity_indicators), 1.0)
    
    def _identify_reasoning_patterns(self, subgraph: KnowledgeSubgraph) -> List[str]:
        """"""
        return ["causal", "compositional", "similarity"]
    
    def _build_reasoning_chain(self, pattern: str, subgraph: KnowledgeSubgraph) -> Optional[str]:
        """"""
        return f"Reasoning chain based on {pattern}"
    
    def _validate_reasoning_chains(self, chains: List[str], query: str) -> List[str]:
        """"""
        return chains[:3]
    
    def _find_entity_relations(self, graph_query: GraphQuery, session) -> List[GraphPath]:
        """"""
        return []
    
    def _find_shortest_paths(self, graph_query: GraphQuery, session) -> List[GraphPath]:
        """"""
        return []
    
    def _fallback_subgraph_extraction(self, graph_query: GraphQuery) -> KnowledgeSubgraph:
        """"""
        return KnowledgeSubgraph(
            central_nodes=[],
            connected_nodes=[],
            relationships=[],
            graph_metrics={},
            reasoning_chains=[]
        )
    
    def close(self):
        """"""
        if hasattr(self, 'driver') and self.driver:
            self.driver.close()
            logger.info("Graph RAG retrieval system closed") 
