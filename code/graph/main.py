"""
Graph RAG Smart Cooking Assistant - Main Program
Combines traditional retrieval and Graph RAG retrieval.
"""

import os
import sys
import time
import logging
import re
import unicodedata
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

def _load_project_local_env() -> None:
    """
    Load .env only from graph-local or project-root paths.
    This avoids accidentally picking a parent repo's .env.
    """
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent.parent
    candidates = [current_dir / ".env", project_root / ".env"]

    for env_file in candidates:
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=True)
            logger.info(f"Loaded environment variables from: {env_file}")
            return

    logger.info("No project-local .env found; using existing shell environment variables and defaults.")


# Load environment variables (must be done before importing config)
_load_project_local_env()

from config import DEFAULT_CONFIG, GraphRAGConfig
from rag_modules import (
    GraphDataPreparationModule,
    MilvusIndexConstructionModule, 
    GenerationIntegrationModule
)
from rag_modules.hybrid_retrieval import HybridRetrievalModule
from rag_modules.graph_rag_retrieval import GraphRAGRetrieval
from rag_modules.intelligent_query_router import IntelligentQueryRouter, QueryAnalysis

class AdvancedGraphRAGSystem:
    """
    Graph RAG system.

    Core capabilities:
    1. Intelligent routing to choose the best retrieval strategy.
    2. Dual-engine retrieval: traditional hybrid + Graph RAG.
    3. Graph-structure reasoning: multi-hop traversal and subgraph extraction.
    4. Query complexity analysis for intent understanding.
    5. Adaptive behavior based on retrieval feedback.
    """
    
    def __init__(self, config: Optional[GraphRAGConfig] = None):
        self.config = config or DEFAULT_CONFIG
        
        # Core modules
        self.data_module = None
        self.index_module = None
        self.generation_module = None
        
        # Retrieval engines
        self.traditional_retrieval = None
        self.graph_rag_retrieval = None
        self.query_router = None
        
        # System state
        self.system_ready = False

        # Lightweight index: recipe name -> document
        self.recipe_doc_index = {}
        self.recipe_doc_index_exact = {}
        self.recipe_names_sorted = []
        
    def initialize_system(self):
        """Initialize the advanced Graph RAG system."""
        logger.info("Starting advanced Graph RAG system...")
        logger.info(
            "Neo4j settings: uri=%s user=%s database=%s",
            self.config.neo4j_uri,
            self.config.neo4j_user,
            self.config.neo4j_database,
        )
        
        try:
            # 1. Data preparation module
            print("Initializing data preparation module...")
            self.data_module = GraphDataPreparationModule(
                uri=self.config.neo4j_uri,
                user=self.config.neo4j_user,
                password=self.config.neo4j_password,
                database=self.config.neo4j_database
            )
            
            # 2. Vector index module
            print("Initializing Milvus vector index...")
            self.index_module = MilvusIndexConstructionModule(
                host=self.config.milvus_host,
                port=self.config.milvus_port,
                collection_name=self.config.milvus_collection_name,
                dimension=self.config.milvus_dimension,
                model_name=self.config.embedding_model
            )
            
            # 3. Generation module
            print("Initializing generation module...")
            self.generation_module = GenerationIntegrationModule(
                model_name=self.config.llm_model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            
            # 4. Traditional hybrid retrieval module
            print("Initializing traditional hybrid retrieval...")
            self.traditional_retrieval = HybridRetrievalModule(
                config=self.config,
                milvus_module=self.index_module,
                data_module=self.data_module,
                llm_client=self.generation_module.client
            )
            
            # 5. Graph RAG retrieval module
            print("Initializing Graph RAG retrieval engine...")
            self.graph_rag_retrieval = GraphRAGRetrieval(
                config=self.config,
                llm_client=self.generation_module.client
            )
            
            # 6. Intelligent query router
            print("Initializing intelligent query router...")
            self.query_router = IntelligentQueryRouter(
                traditional_retrieval=self.traditional_retrieval,
                graph_rag_retrieval=self.graph_rag_retrieval,
                llm_client=self.generation_module.client,
                config=self.config
            )
            
            print("✅ Advanced Graph RAG system initialization complete.")
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            raise
    
    def build_knowledge_base(self):
        """Build the knowledge base when needed."""
        print("\nChecking knowledge base status...")
        
        try:
            # Check whether the Milvus collection already exists
            if self.index_module.has_collection():
                print("✅ Existing knowledge base found, attempting to load...")
                if self.index_module.load_collection():
                    print("Knowledge base loaded successfully.")
                    
                    # Important: even when loading existing vectors, graph data must be loaded for graph indexing.
                    print("Loading graph data for graph retrieval...")
                    self.data_module.load_graph_data()
                    print("Building recipe documents...")
                    self.data_module.build_recipe_documents()
                    self._build_recipe_name_index()
                    print("Chunking documents...")
                    chunks = self.data_module.chunk_documents(
                        chunk_size=self.config.chunk_size,
                        chunk_overlap=self.config.chunk_overlap
                    )
                    
                    self._initialize_retrievers(chunks)
                    return
                else:
                    print("❌ Failed to load knowledge base, rebuilding...")
            
            print("No existing collection found, building a new knowledge base...")
            
            # Load graph data from Neo4j
            print("Loading graph data from Neo4j...")
            self.data_module.load_graph_data()
            
            # Build recipe documents
            print("Building recipe documents...")
            self.data_module.build_recipe_documents()
            self._build_recipe_name_index()
            
            # Chunk documents
            print("Chunking documents...")
            chunks = self.data_module.chunk_documents(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
            
            # Build Milvus vector index
            print("Building Milvus vector index...")
            if not self.index_module.build_vector_index(chunks):
                raise Exception("Failed to build vector index")
            
            # Initialize retrievers
            self._initialize_retrievers(chunks)
            
            # Show stats
            self._show_knowledge_base_stats()
            
            print("✅ Knowledge base build complete.")
            
        except Exception as e:
            logger.error(f"Knowledge base build failed: {e}")
            raise
    
    def _initialize_retrievers(self, chunks: List = None):
        """Initialize retrieval engines."""
        print("Initializing retrieval engines...")
        
        # If chunks are not passed in, use the data module's chunks
        if chunks is None:
            chunks = self.data_module.chunks or []
        
        # Initialize traditional retriever
        self.traditional_retrieval.initialize(chunks)
        
        # Initialize Graph RAG retriever
        self.graph_rag_retrieval.initialize()
        
        self.system_ready = True
        print("✅ Retrieval engines initialized.")

    def _normalize_text(self, text: str) -> str:
        """Normalize text for matching (lowercase + accent removal + symbol simplification)."""
        if not text:
            return ""
        text = text.lower()
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return " ".join(text.split())

    def _build_recipe_name_index(self):
        """Build a recipe-name index for direct full-recipe lookup."""
        self.recipe_doc_index = {}
        self.recipe_doc_index_exact = {}
        self.recipe_names_sorted = []

        if not self.data_module or not self.data_module.documents:
            return

        for doc in self.data_module.documents:
            name = doc.metadata.get("recipe_name") or doc.metadata.get("name")
            if not name:
                continue
            if name not in self.recipe_doc_index_exact:
                self.recipe_doc_index_exact[name] = doc
            norm = self._normalize_text(name)
            if norm and norm not in self.recipe_doc_index:
                self.recipe_doc_index[norm] = doc

        self.recipe_names_sorted = sorted(self.recipe_doc_index.keys(), key=len, reverse=True)

    def _extract_recipe_key(self, query: str) -> Optional[str]:
        """Identify recipe name from query and return normalized key."""
        if not query:
            return None
        if self._is_pantry_query(query):
            return None
        q_norm = self._normalize_text(query)
        if not q_norm or not self.recipe_names_sorted:
            return None

        for name_norm in self.recipe_names_sorted:
            if name_norm and name_norm in q_norm:
                return name_norm

        # Reverse match: short queries can be a substring of a recipe name
        if len(q_norm.split()) >= 2:
            for name_norm in self.recipe_names_sorted:
                if q_norm in name_norm:
                    return name_norm

        # Fuzzy keyword match: allow "guacamole" -> "angry guacamole", etc.
        stopwords = {
            "how", "to", "make", "cook", "recipe", "provide", "detailed",
            "ingredients", "steps", "step", "instructions", "for", "please",
            "give", "me", "show", "list", "the", "a", "an",
            "dish", "dishes", "kind", "kinds", "would", "should", "could",
            "recommend", "if", "have", "what", "can"
        }
        keywords = [w for w in q_norm.split() if w not in stopwords and len(w) >= 4]
        if keywords:
            candidates = []
            for name_norm in self.recipe_names_sorted:
                overlap = sum(1 for k in keywords if k in name_norm)
                if overlap:
                    candidates.append((overlap, len(name_norm), name_norm))
            if candidates:
                # Prefer higher overlap, then shorter name
                candidates.sort(key=lambda x: (-x[0], x[1]))
                return candidates[0][2]

        return None

    def _extract_category(self, query: str) -> Optional[str]:
        """Detect category queries (drinks, desserts, etc.)."""
        if not query:
            return None

        q_norm = self._normalize_text(query)
        if not q_norm:
            return None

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

        for key, category in category_aliases.items():
            if key in q_norm:
                return category

        return None

    def _is_procedural_query(self, query: str) -> bool:
        """Return whether this is a procedural/steps query."""
        if self._is_pantry_query(query):
            return False
        q = self._normalize_text(query)
        patterns = [
            "how to make",
            "how do i make",
            "how to cook",
            "how do i cook",
            "how to prepare",
            "how do i prepare",
            "steps",
            "step by step",
            "instructions",
            "recipe",
        ]
        return any(p in q for p in patterns)

    def _is_pantry_query(self, query: str) -> bool:
        """Detect pantry-combination queries such as 'I have A and B, what can I cook?'."""
        q = self._normalize_text(query)
        if not q:
            return False
        patterns = [
            r"\b(?:if\s+)?i\s+have\b.+\b(?:what|which)\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bi\s+only\s+have\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bleftover[s]?\b.+\b(?:cook|make|dish|dishes|recipe|recipes)\b",
            r"\bwhat\s+can\s+i\s+(?:cook|make)\b",
        ]
        return any(re.search(p, q) for p in patterns)

    def _is_recipe_category_query(self, query: str) -> bool:
        """Detect recipe-category lookup queries."""
        q = self._normalize_text(query)
        if not q:
            return False
        patterns = [
            r"(?:^|\b)(?:what|which)\s+category\s+(?:is|of|does)\b",
            r"(?:^|\b)(?:what|which)\s+is\s+category\s+of\b",
            r"\bbelong\s+to\s+(?:which\s+)?category\b",
            r"\bwhat\s+type\s+of\s+dish\s+is\b",
        ]
        return any(re.search(p, q) for p in patterns)

    def _resolve_doc_recipe_name(self, doc) -> Optional[str]:
        """Resolve a document back to a known recipe name if possible."""
        candidates = [
            doc.metadata.get("recipe_name"),
            doc.metadata.get("dish_name"),
            doc.metadata.get("name"),
        ]
        for candidate in candidates:
            if not candidate:
                continue
            if candidate in self.recipe_doc_index_exact:
                return candidate
            norm = self._normalize_text(candidate)
            if norm in self.recipe_doc_index:
                full_doc = self.recipe_doc_index[norm]
                return full_doc.metadata.get("recipe_name") or candidate
        return None

    def _is_recipe_backed_doc(self, doc) -> bool:
        """Whether this document can be tied back to a known recipe."""
        return self._resolve_doc_recipe_name(doc) is not None

    def _doc_recipe_key(self, doc) -> Optional[str]:
        name = self._resolve_doc_recipe_name(doc)
        return self._normalize_text(name) if name else None

    def _dedupe_docs(self, docs: List) -> List:
        seen = set()
        unique = []
        for doc in docs:
            key = doc.metadata.get("node_id") or self._doc_recipe_key(doc) or hash(doc.page_content)
            if key in seen:
                continue
            seen.add(key)
            unique.append(doc)
        return unique

    def _prioritize_recipe_docs(self, docs: List, limit: int) -> List:
        """Prefer recipe-backed documents before ingredient/category fragments."""
        if not docs:
            return docs

        recipe_docs = []
        other_docs = []
        seen_recipe_keys = set()

        for doc in self._dedupe_docs(docs):
            recipe_key = self._doc_recipe_key(doc)
            if recipe_key:
                if recipe_key in seen_recipe_keys:
                    continue
                seen_recipe_keys.add(recipe_key)
                recipe_docs.append(doc)
            else:
                other_docs.append(doc)

        prioritized = recipe_docs if recipe_docs else other_docs
        if recipe_docs and limit and len(recipe_docs) < limit:
            prioritized = recipe_docs + other_docs[: max(0, limit - len(recipe_docs))]

        return prioritized[:limit] if limit else prioritized

    def _expand_graph_docs_with_full_recipes(self, docs: List, limit: int) -> List:
        """Expand retrieved results to full recipe documents (notebook-aligned behavior)."""
        if not docs:
            return docs

        expanded = []
        for doc in docs:
            name = self._resolve_doc_recipe_name(doc)

            full_doc = None
            if name:
                full_doc = self.recipe_doc_index_exact.get(name)
                if not full_doc:
                    full_doc = self.recipe_doc_index.get(self._normalize_text(name))

            # Keep notebook-like behavior: first hit uses full recipe doc,
            # duplicates can still keep graph/traditional evidence.
            if full_doc and full_doc not in expanded:
                # Preserve pantry-match signals when replacing graph doc with full recipe doc.
                if doc.metadata.get("search_type") == "ingredient_combo_lookup":
                    matched_terms = doc.metadata.get("matched_terms") or []
                    missing_terms = doc.metadata.get("missing_terms") or []
                    match_type = doc.metadata.get("match_type") or ""

                    header = [
                        "## Pantry Match",
                        f"Matched pantry ingredients: {', '.join(matched_terms) if matched_terms else 'None'}",
                        f"Missing pantry ingredients: {', '.join(missing_terms) if missing_terms else 'None'}",
                        f"Match type: {match_type or 'unknown'}",
                    ]
                    merged_content = "\n".join(header) + "\n\n" + full_doc.page_content
                    merged_metadata = {
                        **full_doc.metadata,
                        "search_type": "ingredient_combo_lookup",
                        "search_source": doc.metadata.get("search_source", "graph_rag"),
                        "matched_terms": matched_terms,
                        "missing_terms": missing_terms,
                        "match_type": match_type,
                        "match_count": doc.metadata.get("match_count"),
                        "total_terms": doc.metadata.get("total_terms"),
                    }
                    expanded.append(Document(page_content=merged_content, metadata=merged_metadata))
                elif doc.metadata.get("search_type") == "recipe_category":
                    category = doc.metadata.get("category") or full_doc.metadata.get("category") or ""
                    header = [
                        "## Category Lookup",
                        doc.page_content.strip() if doc.page_content else f"Category: {category}",
                    ]
                    merged_content = "\n".join(header) + "\n\n" + full_doc.page_content
                    merged_metadata = {
                        **full_doc.metadata,
                        "search_type": "recipe_category",
                        "search_source": doc.metadata.get("search_source", "graph_rag"),
                        "category": category,
                    }
                    expanded.append(Document(page_content=merged_content, metadata=merged_metadata))
                else:
                    expanded.append(full_doc)
            else:
                expanded.append(doc)

        return expanded[:limit] if limit else expanded

    def _filter_by_category(self, docs: List, category: str, limit: int) -> List:
        if not category:
            return docs

        cat_norm = self._normalize_text(category)
        filtered = [d for d in docs if self._normalize_text(d.metadata.get("category", "")) == cat_norm]
        if filtered:
            return self._dedupe_docs(filtered)[:limit]

        # Fallback: pull matching category directly from full recipe documents
        candidates = [
            d for d in (self.data_module.documents or [])
            if self._normalize_text(d.metadata.get("category", "")) == cat_norm
        ]
        candidates = sorted(candidates, key=lambda d: d.metadata.get("recipe_name", ""))
        return candidates[:limit]
    
    def _show_knowledge_base_stats(self):
        """Show knowledge base statistics."""
        print(f"\nKnowledge Base Stats:")
        
        # Data stats
        stats = self.data_module.get_statistics()
        print(f"   Recipes: {stats.get('total_recipes', 0)}")
        print(f"   Ingredients: {stats.get('total_ingredients', 0)}")
        print(f"   Cooking steps: {stats.get('total_cooking_steps', 0)}")
        print(f"   Documents: {stats.get('total_documents', 0)}")
        print(f"   Text chunks: {stats.get('total_chunks', 0)}")
        
        # Milvus stats
        milvus_stats = self.index_module.get_collection_stats()
        print(f"   Vector index rows: {milvus_stats.get('row_count', 0)}")
        
        # Graph RAG stats
        route_stats = self.query_router.get_route_statistics()
        print(f"   Routing stats: total queries {route_stats.get('total_queries', 0)}")
        
        if stats.get('categories'):
            categories = list(stats['categories'].keys())[:10]
            print(f"   🏷️ Top categories: {', '.join(categories)}")
    
    def ask_question_with_routing(
        self,
        question: str,
        stream: bool = False,
        explain_routing: bool = False,
        top_k: Optional[int] = None,
        max_context_docs: int = 3,
    ):
        """Ask a question with automatic routing to the best retrieval strategy."""
        if not self.system_ready:
            raise ValueError("System is not ready. Please build the knowledge base first.")
            
        print(f"\n❓ User question: {question}")
        
        # Show routing explanation (optional)
        if explain_routing:
            explanation = self.query_router.explain_routing_decision(question)
            print(explanation)
        
        start_time = time.time()

        try:
            # 1. Intelligent route retrieval
            print("Running intelligent query routing...")
            k = top_k or self.config.top_k
            relevant_docs, analysis = self.query_router.route_query(question, k)

            # 2. Expand graph results to full recipe documents (improves generation quality)
            relevant_docs = self._expand_graph_docs_with_full_recipes(relevant_docs, k)

            # 3. Recipe-name priority for procedural queries only (avoid misclassifying ingredient queries)
            is_procedural = self._is_procedural_query(question) and not self._is_pantry_query(question)
            recipe_key = self._extract_recipe_key(question) if is_procedural else None
            if recipe_key:
                full_doc = self.recipe_doc_index.get(recipe_key)
                if full_doc:
                    # For procedural queries, prioritize full recipe content
                    relevant_docs = [full_doc] + [
                        d for d in relevant_docs
                        if self._doc_recipe_key(d) == recipe_key and d is not full_doc
                    ]

            # 4. Category queries: filter to target category
            category = self._extract_category(question)
            if category:
                relevant_docs = self._filter_by_category(relevant_docs, category, k)

            # 4.2 Prioritize documents that can be traced back to recipes
            relevant_docs = self._prioritize_recipe_docs(relevant_docs, k)

            # 4.5 Directly answer recipe-category queries to avoid flavor/category confusion
            if self._is_recipe_category_query(question):
                target_key = self._extract_recipe_key(question)
                chosen = None
                if target_key:
                    for d in relevant_docs:
                        if self._doc_recipe_key(d) == target_key and d.metadata.get("category"):
                            chosen = d
                            break
                if not chosen:
                    for d in relevant_docs:
                        if d.metadata.get("category"):
                            chosen = d
                            break
                if chosen:
                    dish = chosen.metadata.get("recipe_name") or chosen.metadata.get("name") or "This dish"
                    cat = chosen.metadata.get("category")
                    result = f"{dish} belongs to the '{cat}' category."
                    end_time = time.time()
                    print(f"\n⏱️ Completed in {end_time - start_time:.2f}s")
                    return result, analysis

            # 2. Show routing info
            strategy_icons = {
                "hybrid_traditional": "🔍",
                "graph_rag": "🕸️", 
                "combined": "🔄"
            }
            strategy_icon = strategy_icons.get(analysis.recommended_strategy.value, "❓")
            print(f"{strategy_icon} Strategy: {analysis.recommended_strategy.value}")
            print(f"📊 Complexity: {analysis.query_complexity:.2f}, Relation intensity: {analysis.relationship_intensity:.2f}")
            
            # 3. Show retrieval result info
            if relevant_docs:
                doc_info = []
                for doc in relevant_docs:
                    recipe_name = doc.metadata.get('recipe_name', 'Unknown')
                    search_type = doc.metadata.get('search_type', doc.metadata.get('route_strategy', 'unknown'))
                    score = doc.metadata.get('final_score', doc.metadata.get('relevance_score', 0))
                    doc_info.append(f"{recipe_name}({search_type}, {score:.3f})")
                
                print(f"📋 Retrieved {len(relevant_docs)} relevant documents: {', '.join(doc_info[:3])}")
                if len(doc_info) > 3:
                    print(f"    ...and {len(relevant_docs)} total results")
                print(f"📚 Context docs sent to generator: {min(len(relevant_docs), max_context_docs)}")
            else:
                # Keep return signature consistent: always return (result, analysis)
                return "Sorry, no relevant cooking information was found. Please try another question.", analysis
            
            # 4. Generate answer
            print("🎯 Generating answer...")
            
            # Limit context size for generation (match notebook behavior)
            relevant_docs = relevant_docs[:max_context_docs]
            print("🧾 Generation context documents:")
            for i, doc in enumerate(relevant_docs, 1):
                name = doc.metadata.get("recipe_name") or doc.metadata.get("name") or "unknown"
                source = doc.metadata.get("search_source", doc.metadata.get("search_type", "unknown"))
                category = doc.metadata.get("category", "")
                print(f"   [{i}] {name} | source={source} | category={category}")

            if stream:
                try:
                    for chunk_text in self.generation_module.generate_adaptive_answer_stream(question, relevant_docs):
                        print(chunk_text, end="", flush=True)
                    print("\n")
                    result = "Streaming output complete"
                except Exception as stream_error:
                    logger.error(f"Error during streaming output: {stream_error}")
                    print(f"\n⚠️ Streaming interrupted, switching to standard mode...")
                    # Non-stream fallback
                    result = self.generation_module.generate_adaptive_answer(question, relevant_docs)
            else:
                result = self.generation_module.generate_adaptive_answer(question, relevant_docs)
            
            # 5. Performance stats
            end_time = time.time()
            print(f"\n⏱️ Completed in {end_time - start_time:.2f}s")
            
            return result, analysis
            
        except Exception as e:
            logger.error(f"Question handling failed: {e}")
            return f"Sorry, an error occurred while processing your question: {str(e)}", None
    

    

    
    def run_interactive(self):
        """Run interactive Q&A."""
        if not self.system_ready:
            print("❌ System is not ready. Please build the knowledge base first.")
            return
            
        print("\nWelcome to the Graph RAG Cooking Assistant.")
        print("Available commands:")
        print("   - 'stats' : show system statistics")
        print("   - 'rebuild' : rebuild knowledge base")
        print("   - 'quit' : exit")
        print("\n" + "="*50)
        
        while True:
            try:
                user_input = input("\nYour question: ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() == 'quit':
                    break
                elif user_input.lower() == 'stats':
                    self._show_system_stats()
                    continue
                elif user_input.lower() == 'rebuild':
                    self._rebuild_knowledge_base()
                    continue
                
                # Standard Q&A - default settings
                use_stream = False  # Use non-stream output by default
                explain_routing = False  # Do not print routing explanation by default

                print("\nAnswer:")
                
                result, analysis = self.ask_question_with_routing(
                    user_input, 
                    stream=use_stream, 
                    explain_routing=explain_routing,
                    top_k=5,
                    max_context_docs=3
                )
                
                if not use_stream and result:
                    print(f"{result}\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error while processing the question: {e}")
                import traceback
                traceback.print_exc()
        
        print("\n👋 Thanks for using the Graph RAG Cooking Assistant.")
        self._cleanup()
    
    def _show_system_stats(self):
        """Show runtime system statistics."""
        print("\nSystem Runtime Statistics")
        print("=" * 40)
        
        # Routing stats
        route_stats = self.query_router.get_route_statistics()
        total_queries = route_stats.get('total_queries', 0)
        
        if total_queries > 0:
            print(f"Total queries: {total_queries}")
            print(f"Traditional retrieval: {route_stats.get('traditional_count', 0)} ({route_stats.get('traditional_ratio', 0):.1%})")
            print(f"Graph RAG retrieval: {route_stats.get('graph_rag_count', 0)} ({route_stats.get('graph_rag_ratio', 0):.1%})")
            print(f"Combined strategy: {route_stats.get('combined_count', 0)} ({route_stats.get('combined_ratio', 0):.1%})")
        else:
            print("No query history yet")
        
        # Knowledge base stats
        self._show_knowledge_base_stats()
    
    def _rebuild_knowledge_base(self):
        """Rebuild knowledge base."""
        print("\nPreparing to rebuild the knowledge base...")
        
        # Confirm operation
        confirm = input("⚠️  This will delete existing vector data and rebuild it. Continue? (y/N): ").strip().lower()
        if confirm != 'y':
            print("❌ Rebuild canceled")
            return
        
        try:
            print("Deleting existing Milvus collection...")
            if self.index_module.delete_collection():
                print("✅ Existing collection deleted")
            else:
                print("Issue while deleting collection, continuing rebuild...")
            
            # Rebuild knowledge base
            print("Starting knowledge base rebuild...")
            self.build_knowledge_base()
            
            print("✅ Knowledge base rebuild complete.")
            
        except Exception as e:
            logger.error(f"Knowledge base rebuild failed: {e}")
            print(f"❌ Rebuild failed: {e}")
            print("Suggestion: check Milvus service status and retry.")
    
    def _cleanup(self):
        """Cleanup resources."""
        if self.data_module:
            self.data_module.close()
        if self.traditional_retrieval:
            self.traditional_retrieval.close()
        if self.graph_rag_retrieval:
            self.graph_rag_retrieval.close()
        if self.index_module:
            self.index_module.close()

def main():
    """Main entry point."""
    try:
        print("Starting advanced Graph RAG system...")
        
        # Create advanced Graph RAG system
        rag_system = AdvancedGraphRAGSystem()
        
        # Initialize system
        rag_system.initialize_system()
        
        # Build knowledge base
        rag_system.build_knowledge_base()
        
        # Run interactive Q&A
        rag_system.run_interactive()
        
    except Exception as e:
        logger.error(f"System run failed: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n❌ System error: {e}")

if __name__ == "__main__":
    main() 
