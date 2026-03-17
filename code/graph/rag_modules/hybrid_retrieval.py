"""
Hybrid retrieval module.

Combines dual-level retrieval (entity + topic) and merges results with round-robin.
"""

import json
import logging
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from neo4j import GraphDatabase
from .graph_indexing import GraphIndexingModule

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Internal retrieval result data structure."""
    content: str
    node_id: str
    node_type: str
    relevance_score: float
    retrieval_level: str  # 'low' or 'high'
    metadata: Dict[str, Any]

class HybridRetrievalModule:
    """
    Hybrid retrieval module.

    Core features:
    1. Dual-level retrieval (entity + topic)
    2. Keyword extraction
    3. Graph + vector retrieval fusion
    4. One-hop neighbor expansion
    5. Round-robin merge strategy
    """
    
    def __init__(self, config, milvus_module, data_module, llm_client):
        self.config = config
        self.milvus_module = milvus_module
        self.data_module = data_module
        self.llm_client = llm_client
        self.driver = None
        self.bm25_retriever = None
        
        # Graph indexing module
        self.graph_indexing = GraphIndexingModule(config, llm_client)
        self.graph_indexed = False
        
    def initialize(self, chunks: List[Document]):
        """Initialize retrieval module."""
        logger.info("Initializing hybrid retrieval module...")
        
        # Neo4j
        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri, 
            auth=(self.config.neo4j_user, self.config.neo4j_password)
        )
        
        # BM25
        if chunks:
            self.bm25_retriever = BM25Retriever.from_documents(chunks)
            logger.info(f"BM25 retriever initialized, document count: {len(chunks)}")
        
        # Build graph index
        self._build_graph_index()
        
    def _build_graph_index(self):
        """Build graph index from loaded graph data."""
        if self.graph_indexed:
            return
            
        logger.info("Starting graph indexing...")
        
        try:
            # Collect graph entities
            recipes = self.data_module.recipes
            ingredients = self.data_module.ingredients
            cooking_steps = self.data_module.cooking_steps
            
            # Build entity key-values
            self.graph_indexing.create_entity_key_values(recipes, ingredients, cooking_steps)
            
            # (Neo4j)
            relationships = self._extract_relationships_from_graph()
            self.graph_indexing.create_relation_key_values(relationships)
            
            # Deduplicate/optimize
            self.graph_indexing.deduplicate_entities_and_relations()
            
            self.graph_indexed = True
            stats = self.graph_indexing.get_statistics()
            logger.info(f"Graph indexing completed: {stats}")
            
        except Exception as e:
            logger.error(f"Graph indexing failed: {e}")
            
    def _extract_relationships_from_graph(self) -> List[Tuple[str, str, str]]:
        """Extract relationships from Neo4j graph."""
        relationships = []
        
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                query = """
                MATCH (source)-[r]->(target)
                WHERE source.nodeId >= '200000000' OR target.nodeId >= '200000000'
                RETURN source.nodeId as source_id, type(r) as relation_type, target.nodeId as target_id
                LIMIT 1000
                """
                result = session.run(query)
                
                for record in result:
                    relationships.append((
                        record["source_id"],
                        record["relation_type"],
                        record["target_id"]
                    ))
                    
        except Exception as e:
            logger.error(f"Graph relation extraction failed: {e}")
            
        return relationships
            
    def extract_query_keywords(self, query: str) -> Tuple[List[str], List[str]]:
        """Extract query keywords at entity level and topic level."""
        prompt = f"""
        You are a cooking knowledge assistant. Extract query keywords at two levels:

        Query: {query}

        Rules:
        1) Entity-level keywords: concrete ingredients, dish names, tools, brands
           - Examples: chicken breast, broccoli, guacamole, skillet, blender
           - For abstract queries, infer likely concrete entities

        2) Topic-level keywords: abstract concepts, cuisine styles, dietary themes
           - Examples: vegetarian, low-calorie, Thai, spicy, quick
           - Exclude action words: recommend, show, how to, make

        Examples:
        Query: \"recommend some low-calorie dishes\"
        {{
            "entity_keywords": ["chicken breast", "broccoli", "egg", "cucumber"],
            "topic_keywords": ["low-calorie", "high-protein", "low-fat"]
        }}

        Query: \"what are typical Thai dishes\"
        {{
            "entity_keywords": ["pad thai", "green curry", "lemongrass", "coconut milk"],
            "topic_keywords": ["Thai", "spicy", "savory"]
        }}

        Return JSON only:
        {{
            "entity_keywords": ["entity1", "entity2", ...],
            "topic_keywords": ["topic1", "topic2", ...]
        }}
        """
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            result = json.loads(response.choices[0].message.content.strip())
            entity_keywords = result.get("entity_keywords", [])
            topic_keywords = result.get("topic_keywords", [])
            
            logger.info(f"Keyword extraction complete - entity level: {entity_keywords}, topic level: {topic_keywords}")
            return entity_keywords, topic_keywords
            
        except Exception as e:
            logger.error(f"Keyword extraction failed: {e}")
            # :
            keywords = query.split()
            return keywords[:3], keywords[3:6] if len(keywords) > 3 else keywords
    
    def entity_level_retrieval(self, entity_keywords: List[str], top_k: int = 5) -> List[RetrievalResult]:
        """
        :
        
        """
        results = []
        
        # 1. 
        for keyword in entity_keywords:
            # 
            entities = self.graph_indexing.get_entities_by_key(keyword)
            
            for entity in entities:
                # 
                neighbors = self._get_node_neighbors(entity.metadata["node_id"], max_neighbors=2)
                
                # 
                enhanced_content = entity.value_content
                if neighbors:
                    enhanced_content += f"\nRelated info: {', '.join(neighbors)}"
                
                results.append(RetrievalResult(
                    content=enhanced_content,
                    node_id=entity.metadata["node_id"],
                    node_type=entity.entity_type,
                    relevance_score=0.9,  # 
                    retrieval_level="entity",
                    metadata={
                        "entity_name": entity.entity_name,
                        "entity_type": entity.entity_type,
                        "index_keys": entity.index_keys,
                        "matched_keyword": keyword
                    }
                ))
        
        # 2. ,Neo4j
        if len(results) < top_k:
            neo4j_results = self._neo4j_entity_level_search(entity_keywords, top_k - len(results))
            results.extend(neo4j_results)
            
        # 3. 
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        logger.info(f"Entity-level retrieval complete, returned  {len(results)}  results")
        return results[:top_k]
    
    def _neo4j_entity_level_search(self, keywords: List[str], limit: int) -> List[RetrievalResult]:
        """Neo4j"""
        results = []
        
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                # Try fulltext index first (if present)
                try:
                    cypher_query = """
                    UNWIND $keywords as keyword
                    CALL db.index.fulltext.queryNodes('recipe_fulltext_index', keyword + '*') 
                    YIELD node, score
                    WHERE node:Recipe
                    RETURN 
                        node.nodeId as node_id,
                        node.name as name,
                        node.description as description,
                        labels(node) as labels,
                        score
                    ORDER BY score DESC
                    LIMIT $limit
                    """
                    result = session.run(cypher_query, {
                        "keywords": keywords,
                        "limit": limit
                    })
                    for record in result:
                        content_parts = []
                        if record["name"]:
                            content_parts.append(f"Dish: {record['name']}")
                        if record["description"]:
                            content_parts.append(f"Description: {record['description']}")
                        results.append(RetrievalResult(
                            content='\n'.join(content_parts),
                            node_id=record["node_id"],
                            node_type="Recipe",
                            relevance_score=float(record["score"]) * 0.7,
                            retrieval_level="entity",
                            metadata={
                                "name": record["name"],
                                "labels": record["labels"],
                                "source": "neo4j_fulltext"
                            }
                        ))
                except Exception as ft_err:
                    logger.warning(f"Fulltext index not available, fallback to simple match: {ft_err}")
                    cypher_query = """
                    UNWIND $keywords as keyword
                    MATCH (r:Recipe)
                    WHERE (r.name IS NOT NULL AND toLower(r.name) CONTAINS toLower(keyword))
                       OR (r.description IS NOT NULL AND toLower(r.description) CONTAINS toLower(keyword))
                       OR (r.category IS NOT NULL AND toLower(r.category) CONTAINS toLower(keyword))
                    RETURN 
                        r.nodeId as node_id,
                        r.name as name,
                        r.description as description,
                        labels(r) as labels
                    LIMIT $limit
                    """
                    result = session.run(cypher_query, {
                        "keywords": keywords,
                        "limit": limit
                    })
                    for record in result:
                        content_parts = []
                        if record["name"]:
                            content_parts.append(f"Dish: {record['name']}")
                        if record["description"]:
                            content_parts.append(f"Description: {record['description']}")
                        results.append(RetrievalResult(
                            content='\n'.join(content_parts),
                            node_id=record["node_id"],
                            node_type="Recipe",
                            relevance_score=0.6,
                            retrieval_level="entity",
                            metadata={
                                "name": record["name"],
                                "labels": record["labels"],
                                "source": "neo4j_fallback"
                            }
                        ))
                    
        except Exception as e:
            logger.error(f"Neo4j supplemental retrieval failed: {e}")
            
        return results
    
    def topic_level_retrieval(self, topic_keywords: List[str], top_k: int = 5) -> List[RetrievalResult]:
        """
        :
        
        """
        results = []
        
        # 1. /
        for keyword in topic_keywords:
            # 
            relations = self.graph_indexing.get_relations_by_key(keyword)
            
            for relation in relations:
                # 
                source_entity = self.graph_indexing.entity_kv_store.get(relation.source_entity)
                target_entity = self.graph_indexing.entity_kv_store.get(relation.target_entity)
                
                if source_entity and target_entity:
                    # 
                    content_parts = [
                        f"Topic: {keyword}",
                        relation.value_content,
                        f"Related dish: {source_entity.entity_name}",
                        f"Related info: {target_entity.entity_name}"
                    ]
                    
                    # 
                    if source_entity.entity_type == "Recipe":
                        newline = '\n'
                        content_parts.append(f"Dish details: {source_entity.value_content.split(newline)[0]}")
                    
                    results.append(RetrievalResult(
                        content='\n'.join(content_parts),
                        node_id=relation.source_entity,  # ID
                        node_type=source_entity.entity_type,
                        relevance_score=0.95,  # 
                        retrieval_level="topic",
                        metadata={
                            "relation_id": relation.relation_id,
                            "relation_type": relation.relation_type,
                            "source_name": source_entity.entity_name,
                            "target_name": target_entity.entity_name,
                            "matched_keyword": keyword,
                            "index_keys": relation.index_keys
                        }
                    ))
        
        # 2. 
        for keyword in topic_keywords:
            entities = self.graph_indexing.get_entities_by_key(keyword)
            for entity in entities:
                if entity.entity_type == "Recipe":
                    # 
                    content_parts = [
                        f"Topic category: {keyword}",
                        entity.value_content
                    ]
                    
                    results.append(RetrievalResult(
                        content='\n'.join(content_parts),
                        node_id=entity.metadata["node_id"],
                        node_type=entity.entity_type,
                        relevance_score=0.85,  # 
                        retrieval_level="topic",
                        metadata={
                            "entity_name": entity.entity_name,
                            "entity_type": entity.entity_type,
                            "matched_keyword": keyword,
                            "source": "category_match"
                        }
                    ))
        
        # 3. ,Neo4j
        if len(results) < top_k:
            neo4j_results = self._neo4j_topic_level_search(topic_keywords, top_k - len(results))
            results.extend(neo4j_results)
            
        # 4. 
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        logger.info(f"Topic-level retrieval complete, returned  {len(results)}  results")
        return results[:top_k]
    
    def _neo4j_topic_level_search(self, keywords: List[str], limit: int) -> List[RetrievalResult]:
        """Neo4j"""
        results = []
        
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                cypher_query = """
                UNWIND $keywords as keyword
                MATCH (r:Recipe)
                WHERE (r.category IS NOT NULL AND toLower(r.category) CONTAINS toLower(keyword))
                   OR (r.name IS NOT NULL AND toLower(r.name) CONTAINS toLower(keyword))
                   OR (r.description IS NOT NULL AND toLower(r.description) CONTAINS toLower(keyword))
                WITH r, keyword
                OPTIONAL MATCH (r)-[:REQUIRES]->(i:Ingredient)
                WITH r, keyword, collect(i.name)[0..3] as ingredients
                RETURN 
                    r.nodeId as node_id,
                    r.name as name,
                    r.category as category,
                    ingredients,
                    keyword as matched_keyword
                ORDER BY r.name
                LIMIT $limit
                """
                
                result = session.run(cypher_query, {
                    "keywords": keywords,
                    "limit": limit
                })
                
                for record in result:
                    content_parts = []
                    content_parts.append(f"Dish: {record['name']}")
                    
                    if record["category"]:
                        content_parts.append(f"Category: {record['category']}")
                    
                    if record["ingredients"]:
                        ingredients_str = ', '.join(record["ingredients"][:3])
                        content_parts.append(f"Ingredients: {ingredients_str}")
                    
                    results.append(RetrievalResult(
                        content='\n'.join(content_parts),
                        node_id=record["node_id"],
                        node_type="Recipe",
                        relevance_score=0.75,  # 
                        retrieval_level="topic",
                        metadata={
                            "name": record["name"],
                            "category": record["category"],
                            "matched_keyword": record["matched_keyword"],
                            "source": "neo4j_fallback"
                        }
                    ))
                    
        except Exception as e:
            logger.error(f"Neo4j topic-level fallback retrieval failed: {e}")
            
        return results
        
    def dual_level_retrieval(self, query: str, top_k: int = 5) -> List[Document]:
        """
        :
        """
        logger.info(f"Starting dual-level retrieval: {query}")
        
        # 1. 
        entity_keywords, topic_keywords = self.extract_query_keywords(query)
        
        # 2. 
        entity_results = self.entity_level_retrieval(entity_keywords, top_k)
        topic_results = self.topic_level_retrieval(topic_keywords, top_k)
        
        # 3. 
        all_results = entity_results + topic_results
        
        # 4. 
        seen_nodes = set()
        unique_results = []
        
        for result in sorted(all_results, key=lambda x: x.relevance_score, reverse=True):
            if result.node_id not in seen_nodes:
                seen_nodes.add(result.node_id)
                unique_results.append(result)
        
        # 5. Document
        documents = []
        for result in unique_results[:top_k]:
            # recipe_name
            recipe_name = result.metadata.get("name") or result.metadata.get("entity_name", "Unknown dish")
            
            doc = Document(
                page_content=result.content,
                metadata={
                    "node_id": result.node_id,
                    "node_type": result.node_type,
                    "retrieval_level": result.retrieval_level,
                    "relevance_score": result.relevance_score,
                    "recipe_name": recipe_name,  # recipe_name
                    "search_type": "dual_level",  # 
                    **result.metadata
                }
            )
            documents.append(doc)
            
        logger.info(f"Dual-level retrieval complete, returned  {len(documents)} docs")
        return documents
    
    def vector_search_enhanced(self, query: str, top_k: int = 5) -> List[Document]:
        """
        :
        """
        try:
            # Milvus
            vector_docs = self.milvus_module.similarity_search(query, k=top_k*2)
            
            # Document
            enhanced_docs = []
            for result in vector_docs:
                # MilvusDocument
                content = result.get("text", "")
                metadata = result.get("metadata", {})
                node_id = metadata.get("node_id")
                
                if node_id:
                    # 
                    neighbors = self._get_node_neighbors(node_id)
                    if neighbors:
                        # 
                        neighbor_info = f"\nRelated info: {', '.join(neighbors[:3])}"
                        content += neighbor_info
                
                # recipe_name
                recipe_name = metadata.get("recipe_name", "Unknown dish")
                
                # :
                vector_score = result.get("score", 0.0)
                logger.debug(f"Vector retrieval score: {recipe_name} = {vector_score}")
                
                # Document
                doc = Document(
                    page_content=content,
                    metadata={
                        **metadata,
                        "recipe_name": recipe_name,  # recipe_name
                        "score": vector_score,
                        "search_type": "vector_enhanced"
                    }
                )
                enhanced_docs.append(doc)
                
            return enhanced_docs[:top_k]
            
        except Exception as e:
            logger.error(f"Enhanced vector retrieval failed: {e}")
            return []
    
    def _get_node_neighbors(self, node_id: str, max_neighbors: int = 3) -> List[str]:
        """"""
        try:
            with self.driver.session(database=getattr(self.config, "neo4j_database", None)) as session:
                query = """
                MATCH (n {nodeId: $node_id})-[r]-(neighbor)
                RETURN neighbor.name as name
                LIMIT $limit
                """
                result = session.run(query, {"node_id": node_id, "limit": max_neighbors})
                return [record["name"] for record in result if record["name"]]
        except Exception as e:
            logger.error(f"Failed to fetch neighbor nodes: {e}")
            return []

    def _normalize_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.lower()
        return " ".join(text.split())

    def _detect_category(self, query: str) -> str:
        """Detect category-oriented listing query and return normalized category."""
        q = self._normalize_text(query)
        if not q:
            return ""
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
        list_triggers = ["recommend", "suggest", "list", "show", "any", "some", "what are", "whats", "what's", "give me"]
        if not any(t in q for t in list_triggers):
            return ""
        for key, category in category_aliases.items():
            if key in q:
                return category
        return ""

    def _is_dish_list_query(self, query: str) -> bool:
        """Return whether query asks to list or recommend dishes."""
        q = self._normalize_text(query)
        if not q:
            return False
        dish_markers = ["dish", "dishes", "recipe", "recipes"]
        list_triggers = ["which", "what", "list", "show", "recommend", "suggest", "give me", "any", "some"]
        if any(m in q for m in dish_markers) and any(t in q for t in list_triggers):
            return True
        # also catch patterns like "dishes use <ingredient>"
        if "dishes use" in q or "dishes using" in q or "recipes using" in q:
            return True
        return False

    def _filter_docs_to_recipes(self, docs: List[Document]) -> List[Document]:
        """Keep only recipe-level documents (exclude ingredient/step-only nodes)."""
        filtered = []
        for doc in docs:
            node_type = (doc.metadata.get("node_type") or doc.metadata.get("entity_type") or "").lower()
            doc_type = (doc.metadata.get("doc_type") or "").lower()
            # recipe nodes or recipe chunks
            if node_type == "recipe":
                filtered.append(doc)
                continue
            if doc_type in ("recipe", "chunk") and node_type in ("", "recipe"):
                # chunk doc from recipe should usually carry node_type=Recipe
                filtered.append(doc)
        return filtered

    def _filter_docs_by_category(self, docs: List[Document], category: str, top_k: int) -> List[Document]:
        if not category:
            return docs[:top_k]

        cat_norm = self._normalize_text(category)
        filtered = [
            d for d in docs
            if self._normalize_text(d.metadata.get("category", "")) == cat_norm
        ]
        if filtered:
            return filtered[:top_k]

        # fallback: use full recipe documents by category
        if self.data_module and self.data_module.documents:
            candidates = [
                d for d in self.data_module.documents
                if self._normalize_text(d.metadata.get("category", "")) == cat_norm
            ]
            for d in candidates:
                d.metadata.setdefault("search_method", "category_fallback")
            return candidates[:top_k]

        return docs[:top_k]
    
    def hybrid_search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        :Round-robin
        ,
        """
        logger.info(f"Starting hybrid retrieval: {query}")
        
        # 1. (+)
        dual_docs = self.dual_level_retrieval(query, top_k)
        
        # 2. 
        vector_docs = self.vector_search_enhanced(query, top_k)
        
        # 3. Round-robin
        merged_docs = []
        seen_doc_ids = set()
        max_len = max(len(dual_docs), len(vector_docs))
        origin_len = len(dual_docs) + len(vector_docs)
        
        for i in range(max_len):
            # 
            if i < len(dual_docs):
                doc = dual_docs[i]
                doc_id = doc.metadata.get("node_id", hash(doc.page_content))
                if doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc_id)
                    doc.metadata["search_method"] = "dual_level"
                    doc.metadata["round_robin_order"] = len(merged_docs)
                    # final_score
                    doc.metadata["final_score"] = doc.metadata.get("relevance_score", 0.0)
                    merged_docs.append(doc)
            
            # 
            if i < len(vector_docs):
                doc = vector_docs[i]
                doc_id = doc.metadata.get("node_id", hash(doc.page_content))
                if doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc_id)
                    doc.metadata["search_method"] = "vector_enhanced"
                    doc.metadata["round_robin_order"] = len(merged_docs)
                    # final_score()
                    vector_score = doc.metadata.get("score", 0.0)
                    # COSINE:distance,
                    similarity_score = max(0.0, 1.0 - vector_score) if vector_score <= 1.0 else 0.0
                    doc.metadata["final_score"] = similarity_score
                    merged_docs.append(doc)
        
        # top_k results
        category = self._detect_category(query)
        if category:
            final_docs = self._filter_docs_by_category(merged_docs, category, top_k)
        else:
            final_docs = merged_docs[:top_k]

        # dish-list queries: remove non-recipe nodes
        if self._is_dish_list_query(query):
            recipe_docs = self._filter_docs_to_recipes(final_docs)
            if recipe_docs:
                final_docs = recipe_docs[:top_k]

        logger.info(f"Round-robin merge: from total {origin_len} results merged into {len(final_docs)}docs")
        logger.info(f"Hybrid retrieval complete, returned  {len(final_docs)} docs")
        return final_docs
        
    def close(self):
        """"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed") 
