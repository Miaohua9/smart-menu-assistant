"""
Main entry for the FAISS recipe RAG system.
"""

import os
import sys
import logging
import re
import unicodedata
from pathlib import Path
from typing import List, Optional

# Add module path
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv


def _load_project_local_env() -> Optional[str]:
    """
    Load .env only from FAISS-local or project-root paths.
    This avoids pulling a parent repository's .env by mistake.
    """
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent.parent
    candidates = [current_dir / ".env", project_root / ".env"]

    for env_file in candidates:
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=True)
            return str(env_file)

    return None


_LOADED_ENV_PATH = _load_project_local_env()

from config import DEFAULT_CONFIG, RAGConfig
from rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

if _LOADED_ENV_PATH:
    logger.info(f"Loaded environment variables from: {_LOADED_ENV_PATH}")
else:
    logger.info("No project-local .env found; using existing shell environment variables.")

class RecipeRAGSystem:
    """Main class for recipe RAG system."""

    def __init__(self, config: RAGConfig = None):
        """
        Initialize RAG system.

        Args:
            config: RAG config, defaults to `DEFAULT_CONFIG`
        """
        self.config = config or DEFAULT_CONFIG
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None

        # Validate data path
        if not Path(self.config.data_path).exists():
            raise FileNotFoundError(f"Data path does not exist: {self.config.data_path}")

        # Validate API key
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise ValueError("Please set the DEEPSEEK_API_KEY environment variable")
    
    def initialize_system(self):
        """Initialize all modules."""
        print("🚀 Initializing RAG system...")

        # 1. Initialize data preparation module
        print("Initializing data preparation module...")
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2. Initialize index construction module
        print("Initializing index construction module...")
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path
        )

        # 3. Initialize generation module
        print("🤖 Initializing generation module...")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )

        print("✅ System initialization complete.")
    
    def build_knowledge_base(self):
        """Build knowledge base."""
        print("\nBuilding knowledge base...")

        # 1. Try loading saved index
        vectorstore = self.index_module.load_index()

        if vectorstore is not None:
            print("✅ Loaded existing vector index.")
            # Still need docs/chunks for retriever setup
            print("Loading recipe documents...")
            self.data_module.load_documents()
            print("Chunking documents...")
            chunks = self.data_module.chunk_documents()
        else:
            print("No saved index found. Building a new index...")

            # 2. Load documents
            print("Loading recipe documents...")
            self.data_module.load_documents()

            # 3. Chunk text
            print("Chunking documents...")
            chunks = self.data_module.chunk_documents()

            # 4. Build vector index
            print("Building vector index...")
            vectorstore = self.index_module.build_vector_index(chunks)

            # 5. Save index
            print("Saving vector index...")
            self.index_module.save_index()

        # 6. Initialize retrieval module
        print("Initializing retrieval...")
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        # 7. Display statistics
        stats = self.data_module.get_statistics()
        print(f"\n📊 Knowledge base stats:")
        print(f"   Total documents: {stats['total_documents']}")
        print(f"   Total chunks: {stats['total_chunks']}")
        print(f"   Categories: {list(stats['categories'].keys())}")
        print(f"   Difficulty distribution: {stats['difficulties']}")

        print("✅ Knowledge base ready.")
    
    def ask_question(self, question: str, stream: bool = False):
        """
        Answer user question.

        Args:
            question: User question
            stream: Whether to stream output

        Returns:
            Generated answer or generator
        """
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("Please build the knowledge base first")
        
        print(f"\n❓ User question: {question}")

        # 1. Query routing
        route_type = self.generation_module.query_router(question)
        # Rule-based override for list/recommendation queries
        if self._is_list_query(question):
            route_type = 'list'
            print("🎯 Query type overridden to: list (rule-based)")
        print(f"🎯 Query type: {route_type}")

        # 2. Query rewriting by route
        if route_type == 'list':
            # Keep list query unchanged
            rewritten_query = question
            print(f"📝 List query unchanged: {question}")
        else:
            # Detail/general query uses rewrite
            print("🤖 Rewriting query if needed...")
            rewritten_query = self.generation_module.query_rewrite(question)
        
        # 3. Retrieve relevant chunks (with optional metadata filters)
        print("🔍 Retrieving relevant documents...")
        filters = self._extract_filters_from_query(question)
        relevant_chunks = []
        dish_term = self._extract_dish_term(question)

        # If query clearly targets a dish, prioritize dish-name matches
        if dish_term and route_type != 'list':
            matched_names = [
                d.metadata.get('dish_name')
                for d in self.data_module.documents
                if dish_term in (d.metadata.get('dish_name', '').lower())
            ]
            matched_names = [n for n in matched_names if n]
            if matched_names:
                print(f"🎯 Dish-name match: {', '.join(sorted(set(matched_names)))}")
                relevant_chunks = [
                    c for c in self.data_module.chunks
                    if c.metadata.get('dish_name') in matched_names
                ]

        # Fallback to retrieval when no dish-name match
        if not relevant_chunks:
            if filters:
                print(f"Applying filters: {filters}")
                relevant_chunks = self.retrieval_module.metadata_filtered_search(rewritten_query, filters, top_k=self.config.top_k)
            else:
                relevant_chunks = self.retrieval_module.hybrid_search(rewritten_query, top_k=self.config.top_k)

        # Display retrieved chunk info
        if relevant_chunks:
            chunk_info = []
            for chunk in relevant_chunks:
                dish_name = chunk.metadata.get('dish_name', 'Unknown dish')
                # Try extracting section title from chunk content
                content_preview = chunk.page_content[:100].strip()
                if content_preview.startswith('#'):
                    # If starts with header, extract first line as section title
                    title_end = content_preview.find('\n') if '\n' in content_preview else len(content_preview)
                    section_title = content_preview[:title_end].replace('#', '').strip()
                    chunk_info.append(f"{dish_name}({section_title})")
                else:
                    chunk_info.append(f"{dish_name}(content chunk)")

            print(f"Found {len(relevant_chunks)} relevant chunks: {', '.join(chunk_info)}")
        else:
            print(f"Found {len(relevant_chunks)} relevant chunks")

        # 4. Check if relevant content exists
        if not relevant_chunks:
            return "Sorry, no relevant recipes were found. Try another dish name or keyword."

        # 5. Route-specific answer generation
        if route_type == 'list':
            # List query: prefer explicit category/ingredient constraints
            print("📋 Generating dish list...")

            category = filters.get('category') if filters else None
            ingredient = self._extract_ingredient_from_query(question)

            if ingredient or category:
                # Filter from parent docs directly for better relevance coverage
                candidates = list(self.data_module.documents)
                if category:
                    candidates = [d for d in candidates if d.metadata.get('category') == category]

                if ingredient:
                    ing = self._normalize_text(ingredient)
                    filtered = [d for d in candidates if ing in self._normalize_text(d.page_content)]
                    if filtered:
                        candidates = filtered
                    else:
                        # No ingredient match -> avoid unrelated recommendations
                        candidates = []

                # Optional: spicy query preference
                if self._is_spicy_query(question):
                    spicy_tokens = ['spicy', 'hot', 'jalapeno', 'jalapenos', 'habanero', 'chili', 'chilli', 'sriracha']
                    spicy_filtered = [
                        d for d in candidates
                        if any(tok in self._normalize_text(d.page_content) for tok in spicy_tokens)
                    ]
                    if spicy_filtered:
                        candidates = spicy_filtered

                # Stable sort for deterministic output
                candidates = sorted(candidates, key=lambda d: d.metadata.get('dish_name', ''))
                relevant_docs = candidates[: self.config.top_k]
            else:
                # Fallback to retrieval
                relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

            # Display matched document names
            doc_names = []
            for doc in relevant_docs:
                dish_name = doc.metadata.get('dish_name', 'Unknown dish')
                doc_names.append(dish_name)

            if doc_names:
                print(f"Matched documents: {', '.join(doc_names)}")

            return self.generation_module.generate_list_answer(question, relevant_docs)
        else:
            # Detail/general query: fetch full docs and generate answer
            print("Fetching full documents...")
            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

            # Display matched document names
            doc_names = []
            for doc in relevant_docs:
                dish_name = doc.metadata.get('dish_name', 'Unknown dish')
                doc_names.append(dish_name)

            if doc_names:
                print(f"Matched documents: {', '.join(doc_names)}")
            else:
                print(f"Resolved {len(relevant_docs)} full documents")

            print("✍️ Generating detailed answer...")

            # Select answer mode by route type
            if route_type == "detail":
                # Detail query -> step-by-step mode
                if stream:
                    return self.generation_module.generate_step_by_step_answer_stream(question, relevant_docs)
                else:
                    return self.generation_module.generate_step_by_step_answer(question, relevant_docs)
            else:
                # General query -> basic mode
                if stream:
                    return self.generation_module.generate_basic_answer_stream(question, relevant_docs)
                else:
                    return self.generation_module.generate_basic_answer(question, relevant_docs)
    
    def _extract_filters_from_query(self, query: str) -> dict:
        """
        Extract metadata filters from user query.
        """
        filters = {}
        q_lower = self._normalize_text(query)

        # Category keywords with aliases (singular/plural + synonyms)
        category_aliases = {
            'dessert': 'Desserts', 'desserts': 'Desserts',
            'appetizer': 'Appetizers', 'appetizers': 'Appetizers', 'starter': 'Appetizers', 'starters': 'Appetizers',
            'drink': 'Drinks', 'drinks': 'Drinks', 'beverage': 'Drinks', 'beverages': 'Drinks', 'cocktail': 'Drinks',
            'entree': 'Entrees', 'entrees': 'Entrees', 'main': 'Entrees', 'mains': 'Entrees',
            'breakfast': 'Breakfast',
            'sauce': 'Sauces', 'sauces': 'Sauces',
            'side': 'Sides', 'sides': 'Sides', 'side dish': 'Sides', 'side dishes': 'Sides',
            'snack': 'Snacks', 'snacks': 'Snacks'
        }
        for key, cat in category_aliases.items():
            if key in q_lower:
                filters['category'] = cat
                break

        return filters

    def _extract_dish_term(self, query: str) -> str | None:
        """
        Extract dish term from queries like:
        - How do I make X?
        - Recipe for X
        - Ingredients for X
        - Steps/instructions for X
        """
        q = self._normalize_text(query)
        q = re.sub(r"[?!\\.]+", "", q)
        patterns = [
            r"^how do i make\s+(.+)$",
            r"^how to make\s+(.+)$",
            r"^how do i cook\s+(.+)$",
            r"^how to cook\s+(.+)$",
            r"^how do i prepare\s+(.+)$",
            r"^how to prepare\s+(.+)$",
            r"^recipe for\s+(.+)$",
            r"^recipe:\s+(.+)$",
            r"^list\s+(?:the\s+)?ingredients\s+for\s+(.+)$",
            r"^ingredients for\s+(.+)$",
            r"^ingredients in\s+(.+)$",
            r"^what ingredients are in\s+(.+)$",
            r"^what ingredients are in the\s+(.+)$",
            r"^steps for\s+(.+)$",
            r"^instructions for\s+(.+)$",
        ]
        for pat in patterns:
            m = re.match(pat, q)
            if m:
                term = m.group(1).strip()
                term = re.sub(r"^(a|an|the)\s+", "", term)
                term = re.sub(r"\s+recipe$", "", term)
                # Remove trailing clauses like "give step-by-step instructions"
                term = re.sub(r"\b(give|show|with|using|and)\b.*$", "", term).strip()
                term = re.sub(r"\b(step[- ]by[- ]step|steps?|instructions?|directions?)\b.*$", "", term).strip()
                term = re.sub(r"\bplease\b.*$", "", term).strip()
                return term or None
        return None

    def _is_list_query(self, query: str) -> bool:
        """
        Simple rule-based detector for list/recommendation queries to avoid LLM misrouting.
        """
        q = self._normalize_text(query)
        if any(k in q for k in ["recommend", "suggest", "list", "options", "ideas"]):
            return True
        if any(k in q for k in ["which dishes", "what dishes", "any dishes"]):
            return True
        # Category phrasing like "good desserts" or "best appetizers"
        category_words = [
            "dessert", "desserts",
            "appetizer", "appetizers", "starter", "starters",
            "drink", "drinks", "beverage", "beverages", "cocktail",
            "entree", "entrees", "main", "mains",
            "breakfast",
            "sauce", "sauces",
            "side", "sides", "side dish", "side dishes",
            "snack", "snacks",
        ]
        if any(c in q for c in category_words) and any(k in q for k in ["good", "best", "popular", "recommend", "suggest"]):
            return True
        return False

    def _normalize_text(self, text: str) -> str:
        return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii').lower()

    def _extract_ingredient_from_query(self, query: str) -> str | None:
        q = self._normalize_text(query)
        m = re.search(r'(use|uses|using|with|contains|contain|include|includes)\s+([a-z0-9\s\-]+)', q)
        if not m:
            return None
        phrase = re.split(r'[\\?\\.,;:]', m.group(2))[0].strip()
        words = phrase.split()[:3]
        return ' '.join(words) if words else None

    def _is_spicy_query(self, query: str) -> bool:
        q = self._normalize_text(query)
        return 'spicy' in q or 'hot' in q
    
    def search_by_category(self, category: str, query: str = "") -> List[str]:
        """
        Search dishes by category.

        Args:
            category: Dish category
            query: Optional additional query terms

        Returns:
            Dish name list
        """
        if not self.retrieval_module:
            raise ValueError("Please build the knowledge base first")
        
        # Filter parent docs by category
        docs = [d for d in self.data_module.documents if d.metadata.get('category') == category]
        docs = sorted(docs, key=lambda d: d.metadata.get('dish_name', ''))
        
        # Extract dish names
        dish_names = []
        for doc in docs:
            dish_name = doc.metadata.get('dish_name', 'Unknown dish')
            if dish_name not in dish_names:
                dish_names.append(dish_name)
        
        return dish_names
    
    def get_ingredients_list(self, dish_name: str) -> str:
        """
        Get ingredient information for a specific dish.

        Args:
            dish_name: Dish name

        Returns:
            Ingredient information
        """
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("Please build the knowledge base first")

        # Search related documents
        docs = self.retrieval_module.hybrid_search(dish_name, top_k=3)

        # Generate ingredient response
        answer = self.generation_module.generate_basic_answer(f"What ingredients does {dish_name} need?", docs)

        return answer
    
    def run_interactive(self):
        """Run interactive Q&A session."""
        print("=" * 60)
        print("🍽️  Recipe RAG System - Interactive Q&A  🍽️")
        print("=" * 60)
        print("💡 Ask about recipes, ingredients, and cooking steps.")
        
        # Initialize system
        self.initialize_system()
        
        # Build knowledge base
        self.build_knowledge_base()
        
        print("\nInteractive Q&A (type 'exit' to quit):")
        
        while True:
            try:
                user_input = input("\nYour question: ").strip()
                if user_input.lower() in ['quit', 'exit', '']:
                    break
                
                print("\nAnswer:")
                # Stream output by default in interactive mode
                for chunk in self.ask_question(user_input, stream=True):
                    print(chunk, end="", flush=True)
                print("\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error while processing question: {e}")
        
        print("\nThanks for using Smart Menu Assistant!")



def main():
    """Main function."""
    try:
        # Create RAG system
        rag_system = RecipeRAGSystem()
        
        # Run interactive mode
        rag_system.run_interactive()
        
    except Exception as e:
        logger.error(f"System runtime error: {e}")
        print(f"System error: {e}")

if __name__ == "__main__":
    main()
