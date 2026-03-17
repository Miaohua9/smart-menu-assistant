"""
Intelligent query router.

Selects the best retrieval strategy based on query characteristics:
- Traditional hybrid retrieval for simple lookups.
- Graph RAG for relation-heavy reasoning queries.
"""

import json
import logging
import re
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass
from enum import Enum

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class SearchStrategy(Enum):
    """Search strategy options."""
    HYBRID_TRADITIONAL = "hybrid_traditional"  # Traditional hybrid retrieval
    GRAPH_RAG = "graph_rag"  # Graph RAG retrieval
    COMBINED = "combined"  # Combined strategy
    
@dataclass
class QueryAnalysis:
    """Result of query analysis."""
    query_complexity: float  # Query complexity (0-1)
    relationship_intensity: float  # Relation intensity (0-1)
    reasoning_required: bool  # Whether reasoning is required
    entity_count: int  # Estimated entity count in query
    recommended_strategy: SearchStrategy
    confidence: float  # Strategy confidence
    reasoning: str  # Reason for strategy choice

class IntelligentQueryRouter:
    """
    Intelligent query router.

    Core capabilities:
    1. Analyze query complexity (simple lookup vs complex reasoning).
    2. Estimate relation intensity.
    3. Automatically route to the most suitable retriever.
    4. Collect route statistics for observability.
    """
    
    def __init__(self, 
                 traditional_retrieval,  # Traditional hybrid retriever
                 graph_rag_retrieval,    # Graph RAG retriever
                 llm_client,
                 config):
        self.traditional_retrieval = traditional_retrieval
        self.graph_rag_retrieval = graph_rag_retrieval
        self.llm_client = llm_client
        self.config = config
        
        # Routing statistics
        self.route_stats = {
            "traditional_count": 0,
            "graph_rag_count": 0,
            "combined_count": 0,
            "total_queries": 0
        }
        
    def analyze_query(self, query: str) -> QueryAnalysis:
        """Analyze query features and decide strategy."""
        logger.info(f"Analyzing query features: {query}")

        # Normalize once for rules
        q = " ".join(query.strip().lower().split())

        def has_any(needles: List[str]) -> bool:
            return any(n in q for n in needles)

        # Fast rule override for step-by-step / recipe questions
        howto_patterns = [
            "how to make", "how do i make", "how to cook", "how do i cook",
            "how to prepare", "how do i prepare",
            "recipe for", "instructions for", "steps for", "step by step",
            "provide a recipe", "provide the recipe", "detailed recipe",
            "ingredients and steps", "ingredients & steps", "ingredients plus steps",
            "give me the recipe", "show me the recipe", "full recipe"
        ]
        if has_any(howto_patterns) or (("ingredients" in q or "ingredient" in q) and ("steps" in q or "instructions" in q)):
            return QueryAnalysis(
                query_complexity=0.2,
                relationship_intensity=0.1,
                reasoning_required=False,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.HYBRID_TRADITIONAL,
                confidence=0.9,
                reasoning="procedural recipe query; prefer traditional retrieval with full text"
            )

        # Pantry/availability queries: combine graph signals with text retrieval
        if self._is_ingredient_availability_query(q):
            return QueryAnalysis(
                query_complexity=0.5,
                relationship_intensity=0.7,
                reasoning_required=True,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.COMBINED,
                confidence=0.85,
                reasoning="ingredient availability query; combine relation matching and full-text context"
            )

        # Flavor-style listing is better served by text tags/description retrieval
        if self._is_flavor_query(q):
            return QueryAnalysis(
                query_complexity=0.35,
                relationship_intensity=0.25,
                reasoning_required=False,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.HYBRID_TRADITIONAL,
                confidence=0.85,
                reasoning="flavor/taste query; prefer text-based retrieval over strict graph edges"
            )

        # Leftover queries usually require soft matching and synthesis
        if self._is_leftover_query(q):
            return QueryAnalysis(
                query_complexity=0.55,
                relationship_intensity=0.65,
                reasoning_required=True,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.COMBINED,
                confidence=0.8,
                reasoning="leftover-ingredient query; combine graph and text retrieval"
            )

        # Ingredient list for a specific recipe (no steps requested)
        if re.search(r"(?:ingredients for|ingredients in|what ingredients (?:are in|does))\s+.+", q):
            return QueryAnalysis(
                query_complexity=0.25,
                relationship_intensity=0.3,
                reasoning_required=False,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.GRAPH_RAG,
                confidence=0.75,
                reasoning="ingredient list query; prefer graph lookup"
            )

        # Direct recipe -> category lookup
        if re.search(
            r"(?:^|\b)(?:what|which)\s+category\s+(?:is|of|does)\b|"
            r"(?:^|\b)(?:what|which)\s+is\s+category\s+of\b|"
            r"\bbelong\s+to\s+(?:which\s+)?category\b|"
            r"\bwhat\s+type\s+of\s+dish\s+is\b",
            q,
            re.IGNORECASE,
        ):
            return QueryAnalysis(
                query_complexity=0.2,
                relationship_intensity=0.35,
                reasoning_required=False,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.GRAPH_RAG,
                confidence=0.85,
                reasoning="recipe category lookup; prefer direct graph edge retrieval"
            )

        # Fast rule override for category listing / recommendation queries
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
            "recommend", "suggest", "list", "show", "any", "some", "what are",
            "what's", "whats", "give me"
        ]
        category_head_re = re.compile(r"^(" + "|".join(category_aliases.keys()) + r")\\b")
        if (has_any(list_triggers) and any(k in q for k in category_aliases)) or category_head_re.match(q):
            return QueryAnalysis(
                query_complexity=0.2,
                relationship_intensity=0.2,
                reasoning_required=False,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.GRAPH_RAG,
                confidence=0.75,
                reasoning="category listing query; prefer graph/category retrieval"
            )

        # Fast rule override for ingredient-based dish listing
        ingredient_patterns = [
            r"(?:which|what)?\s*(?:dishes|recipes).*(?:use|using|with|contain|containing|include|includes)\s+.+",
            r"(?:use|using|with|contain|containing|include|includes)\s+.+",
        ]
        if any(re.search(p, q, re.IGNORECASE) for p in ingredient_patterns):
            return QueryAnalysis(
                query_complexity=0.3,
                relationship_intensity=0.4,
                reasoning_required=False,
                entity_count=max(1, len(query.split())),
                recommended_strategy=SearchStrategy.GRAPH_RAG,
                confidence=0.7,
                reasoning="ingredient-based recipe lookup; prefer graph/ingredient matching"
            )
        
        # LLM
        analysis_prompt = f"""
        You are a query-analysis expert for a RAG system. Analyze the query:

        Query: {query}

        Please assess:

        1) Query complexity (0-1):
           - 0.0-0.3: simple lookup (e.g., "How to make guacamole?")
           - 0.4-0.7: medium complexity (e.g., "What are common Thai dishes?")
           - 0.8-1.0: complex reasoning (e.g., "Why is cilantro used in Mexican cuisine?")

        2) Relationship intensity (0-1):
           - 0.0-0.3: single-entity information(e.g., Nutritional value of tomatoes)
           - 0.4-0.7: relations between entities (e.g., What vegetables go well with chicken?)
           - 0.8-1.0: complex relation network (e.g., The relationship between the formation of Mexico cuisine and its geography and history?)

        3) Reasoning needs:
           - multi-hop?
           - causal?
           - comparative?

        4) Entity detection:
           - number of explicit entities
           - entity types

        Recommend a retrieval strategy:
        - hybrid_traditional: simple direct lookup
        - graph_rag: complex relation reasoning
        - combined: both

        Return JSON only (no markdown, no code fences):
        {{
            "query_complexity": 0.6,
            "relationship_intensity": 0.8,
            "reasoning_required": true,
            "entity_count": 3,
            "recommended_strategy": "graph_rag",
            "confidence": 0.85,
            "reasoning": "multiple entities with relational reasoning"
        }}
        """
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": analysis_prompt}],
                temperature=0.1,
                max_tokens=800
            )
            
            result = self._safe_json_loads(response.choices[0].message.content.strip())
            
            analysis = QueryAnalysis(
                query_complexity=result.get("query_complexity", 0.5),
                relationship_intensity=result.get("relationship_intensity", 0.5),
                reasoning_required=result.get("reasoning_required", False),
                entity_count=result.get("entity_count", 1),
                recommended_strategy=SearchStrategy(result.get("recommended_strategy", "hybrid_traditional")),
                confidence=result.get("confidence", 0.5),
                reasoning=result.get("reasoning", "default analysis")
            )
            
            logger.info(f"Query analysis complete: {analysis.recommended_strategy.value} (confidence: {analysis.confidence:.2f})")
            return analysis
            
        except Exception as e:
            logger.error(f"Query analysis failed: {e}")
            # Fallback: rule-based analysis
            return self._rule_based_analysis(query)

    def _safe_json_loads(self, text: str) -> Dict[str, Any]:
        """Parse JSON from LLM output, tolerant of extra text."""
        try:
            return json.loads(text)
        except Exception:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                snippet = text[start:end + 1]
                return json.loads(snippet)
            raise

    def _is_flavor_query(self, q: str) -> bool:
        """Detect flavor/taste category queries such as 'Which dishes are sweet flavor?'."""
        flavor_terms = [
            "sweet", "spicy", "sour", "savory", "umami", "bitter", "salty",
            "flavor", "flavour", "taste"
        ]
        list_terms = ["which dishes", "what dishes", "recommend", "suggest", "list", "show me", "any dishes"]
        return any(t in q for t in flavor_terms) and any(t in q for t in list_terms)

    def _is_leftover_query(self, q: str) -> bool:
        return "leftover" in q or "leftovers" in q

    def _is_ingredient_availability_query(self, q: str) -> bool:
        """Detect queries like 'I have onion and pepper, what can I cook?'."""
        patterns = [
            r"\bi have\b.+\bwhat\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bonly have\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bwhat can i\b.+\b(?:cook|make)\b",
            r"\bif i have\b.+\bwhat\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
        ]
        return any(re.search(p, q, re.IGNORECASE) for p in patterns)
    
    def _rule_based_analysis(self, query: str) -> QueryAnalysis:
        """Rule-based fallback analysis."""
        q = " ".join(query.strip().lower().split())

        # Procedural recipe questions -> traditional
        howto_patterns = [
            "how to make", "how do i make", "how to cook", "how do i cook",
            "recipe for", "instructions for", "steps for", "step by step",
            "ingredients and steps", "ingredients & steps", "detailed recipe",
            "give me the recipe", "show me the recipe"
        ]
        if any(p in q for p in howto_patterns) or (("ingredients" in q or "ingredient" in q) and ("steps" in q or "instructions" in q)):
            return QueryAnalysis(
                query_complexity=0.2,
                relationship_intensity=0.1,
                reasoning_required=False,
                entity_count=max(1, len(q.split())),
                recommended_strategy=SearchStrategy.HYBRID_TRADITIONAL,
                confidence=0.7,
                reasoning="rule-based: procedural recipe query"
            )

        if re.search(
            r"(?:^|\b)(?:what|which)\s+category\s+(?:is|of|does)\b|"
            r"(?:^|\b)(?:what|which)\s+is\s+category\s+of\b|"
            r"\bbelong\s+to\s+(?:which\s+)?category\b|"
            r"\bwhat\s+type\s+of\s+dish\s+is\b",
            q,
            re.IGNORECASE,
        ):
            return QueryAnalysis(
                query_complexity=0.2,
                relationship_intensity=0.35,
                reasoning_required=False,
                entity_count=max(1, len(q.split())),
                recommended_strategy=SearchStrategy.GRAPH_RAG,
                confidence=0.8,
                reasoning="rule-based: recipe category lookup"
            )

        if self._is_ingredient_availability_query(q):
            return QueryAnalysis(
                query_complexity=0.5,
                relationship_intensity=0.7,
                reasoning_required=True,
                entity_count=max(1, len(q.split())),
                recommended_strategy=SearchStrategy.COMBINED,
                confidence=0.75,
                reasoning="rule-based: ingredient availability query"
            )

        if self._is_flavor_query(q):
            return QueryAnalysis(
                query_complexity=0.35,
                relationship_intensity=0.25,
                reasoning_required=False,
                entity_count=max(1, len(q.split())),
                recommended_strategy=SearchStrategy.HYBRID_TRADITIONAL,
                confidence=0.75,
                reasoning="rule-based: flavor query"
            )

        if self._is_leftover_query(q):
            return QueryAnalysis(
                query_complexity=0.55,
                relationship_intensity=0.65,
                reasoning_required=True,
                entity_count=max(1, len(q.split())),
                recommended_strategy=SearchStrategy.COMBINED,
                confidence=0.7,
                reasoning="rule-based: leftover query"
            )

        # Ingredient-based lookup -> graph
        ingredient_patterns = [
            r"(?:which|what)?\s*(?:dishes|recipes).*(?:use|using|with|contain|containing|include|includes)\s+.+",
            r"(?:use|using|with|contain|containing|include|includes)\s+.+",
        ]
        if any(re.search(p, q, re.IGNORECASE) for p in ingredient_patterns):
            return QueryAnalysis(
                query_complexity=0.3,
                relationship_intensity=0.4,
                reasoning_required=False,
                entity_count=max(1, len(q.split())),
                recommended_strategy=SearchStrategy.GRAPH_RAG,
                confidence=0.65,
                reasoning="rule-based: ingredient lookup"
            )

        # Simple rule checks
        complexity_keywords = ["why", "relationship", "impact", "reason", "compare", "difference"]
        relation_keywords = ["pair", "with", "combine", "related", "connect", "link"]
        
        complexity = sum(1 for kw in complexity_keywords if kw in q) / len(complexity_keywords)
        relation_intensity = sum(1 for kw in relation_keywords if kw in q) / len(relation_keywords)
        
        if complexity > 0.3 or relation_intensity > 0.3:
            strategy = SearchStrategy.GRAPH_RAG
        else:
            strategy = SearchStrategy.HYBRID_TRADITIONAL
            
        return QueryAnalysis(
            query_complexity=complexity,
            relationship_intensity=relation_intensity,
            reasoning_required=complexity > 0.3,
            entity_count=len(q.split()),
            recommended_strategy=strategy,
            confidence=0.6,
            reasoning="rule-based analysis"
        )
    
    def route_query(self, query: str, top_k: int = 5) -> Tuple[List[Document], QueryAnalysis]:
        """
        Route query to the most suitable retrieval engine
        """
        logger.info(f"Starting intelligent routing: {query}")
        
        # 1. 
        analysis = self.analyze_query(query)
        
        # 2. 
        self._update_route_stats(analysis.recommended_strategy)
        
        # 3. 
        documents = []
        
        try:
            if analysis.recommended_strategy == SearchStrategy.HYBRID_TRADITIONAL:
                logger.info("Using traditional hybrid retrieval")
                documents = self.traditional_retrieval.hybrid_search(query, top_k)
                
            elif analysis.recommended_strategy == SearchStrategy.GRAPH_RAG:
                logger.info("Using Graph RAG retrieval")
                documents = self.graph_rag_retrieval.graph_rag_search(query, top_k)
                
            elif analysis.recommended_strategy == SearchStrategy.COMBINED:
                logger.info("🔄 Using combined retrieval strategy")
                documents = self._combined_search(query, top_k)
            
            # 4. 
            documents = self._post_process_results(documents, analysis)
            
            logger.info(f"Routing complete, returned  {len(documents)}  results")
            return documents, analysis
            
        except Exception as e:
            logger.error(f"Query routing failed: {e}")
            # 
            documents = self.traditional_retrieval.hybrid_search(query, top_k)
            return documents, analysis
    
    def _combined_search(self, query: str, top_k: int) -> List[Document]:
        """
        Combined search strategy: blend traditional retrieval and Graph RAG strengths
        """
        # Allocate number of results
        traditional_k = max(1, top_k // 2)
        graph_k = top_k - traditional_k
        
        # Execute both retrieval methods
        traditional_docs = self.traditional_retrieval.hybrid_search(query, traditional_k)
        graph_docs = self.graph_rag_retrieval.graph_rag_search(query, graph_k)
        
        def _doc_key(doc: Document) -> str:
            name = (
                doc.metadata.get("recipe_name")
                or doc.metadata.get("name")
                or doc.metadata.get("dish_name")
                or ""
            )
            if isinstance(name, str) and name.strip():
                return f"name:{name.strip().lower()}"

            node_id = doc.metadata.get("node_id") or doc.metadata.get("nodeId")
            if node_id:
                return f"id:{node_id}"

            text = (doc.page_content or "").strip().lower()
            return f"text:{text[:180]}"

        combined_docs = []
        seen_index = {}

        def _add_doc(doc: Document, source: str):
            doc.metadata["search_source"] = source
            key = _doc_key(doc)
            if key in seen_index:
                # Keep richer variant for same identity key.
                existing_idx = seen_index[key]
                existing_doc = combined_docs[existing_idx]
                if len(doc.page_content or "") > len(existing_doc.page_content or ""):
                    combined_docs[existing_idx] = doc
                return
            seen_index[key] = len(combined_docs)
            combined_docs.append(doc)
        
        # Alternate merge (round-robin)
        max_len = max(len(traditional_docs), len(graph_docs))
        for i in range(max_len):
            # Add Graph RAG results first (usually higher precision)
            if i < len(graph_docs):
                _add_doc(graph_docs[i], "graph_rag")
            
            # Then add traditional retrieval results
            if i < len(traditional_docs):
                _add_doc(traditional_docs[i], "traditional")
        
        return combined_docs[:top_k]
    
    def _post_process_results(self, documents: List[Document], analysis: QueryAnalysis) -> List[Document]:
        """
        Post-process results according to query analysis
        """
        for doc in documents:
            # Attach routing metadata
            doc.metadata.update({
                "route_strategy": analysis.recommended_strategy.value,
                "query_complexity": analysis.query_complexity,
                "route_confidence": analysis.confidence
            })
        
        return documents
    
    def _update_route_stats(self, strategy: SearchStrategy):
        """Update routing statistics."""
        self.route_stats["total_queries"] += 1
        
        if strategy == SearchStrategy.HYBRID_TRADITIONAL:
            self.route_stats["traditional_count"] += 1
        elif strategy == SearchStrategy.GRAPH_RAG:
            self.route_stats["graph_rag_count"] += 1
        elif strategy == SearchStrategy.COMBINED:
            self.route_stats["combined_count"] += 1
    
    def get_route_statistics(self) -> Dict[str, Any]:
        """Get routing statistics."""
        total = self.route_stats["total_queries"]
        if total == 0:
            return self.route_stats
        
        return {
            **self.route_stats,
            "traditional_ratio": self.route_stats["traditional_count"] / total,
            "graph_rag_ratio": self.route_stats["graph_rag_count"] / total,
            "combined_ratio": self.route_stats["combined_count"] / total
        }
    
    def explain_routing_decision(self, query: str) -> str:
        """Explain routing decision."""
        analysis = self.analyze_query(query)
        
        explanation = f"""
        Query Routing Analysis Report

        Query: {query}

        Feature analysis:
        - Complexity: {analysis.query_complexity:.2f} ({'simple' if analysis.query_complexity < 0.4 else 'medium' if analysis.query_complexity < 0.8 else 'complex'})
        - Relationship intensity: {analysis.relationship_intensity:.2f} ({'single entity' if analysis.relationship_intensity < 0.4 else 'entity relations' if analysis.relationship_intensity < 0.8 else 'complex relation network'})
        - Reasoning required: {'yes' if analysis.reasoning_required else 'no'}
        - Entity count: {analysis.entity_count}

        Recommended strategy: {analysis.recommended_strategy.value}
        Confidence: {analysis.confidence:.2f}

        Rationale: {analysis.reasoning}
        """
        
        return explanation

 
