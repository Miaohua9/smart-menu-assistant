"""
Data preparation module (FAISS English dataset)
"""

import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any

from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from pathlib import Path
import uuid

logger = logging.getLogger(__name__)

class DataPreparationModule:
    """Data preparation module - load, clean, and preprocess documents"""
    # Folder-to-category mapping (exclude COOKWARE as it is not a dish)
    CATEGORY_MAPPING = {
        'appetizers': 'Appetizers',
        'breakfast': 'Breakfast',
        'desserts': 'Desserts',
        'drinks': 'Drinks',
        'entrees': 'Entrees',
        'sauces': 'Sauces',
        'sides': 'Sides',
        'snacks': 'Snacks'
    }
    CATEGORY_LABELS = list(set(CATEGORY_MAPPING.values()))
    DIFFICULTY_LABELS = ['unknown']
    
    def __init__(self, data_path: str):
        """
        Initialize data preparation module
        
        Args:
            data_path: data folder path
        """
        self.data_path = data_path
        self.documents: List[Document] = []  # Parent docs (full recipes)
        self.chunks: List[Document] = []     # Child docs (header-based chunks)
        self.parent_child_map: Dict[str, str] = {}  # child chunk ID -> parent doc ID
    
    def load_documents(self) -> List[Document]:
        """
        Load markdown documents.

        Returns:
            Loaded documents
        """
        logger.info(f"Loading documents from {self.data_path}...")
        
        # Read markdown files directly and preserve original formatting
        documents = []
        data_path_obj = Path(self.data_path)

        for md_file in data_path_obj.rglob("*.md"):
            try:
                # Read raw markdown content
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read()

                # Assign deterministic unique IDs based on relative path
                try:
                    data_root = Path(self.data_path).resolve()
                    relative_path = Path(md_file).resolve().relative_to(data_root).as_posix()
                except Exception:
                    relative_path = Path(md_file).as_posix()
                parent_id = hashlib.md5(relative_path.encode("utf-8")).hexdigest()

                # Create document object
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": str(md_file),
                        "parent_id": parent_id,
                        "doc_type": "parent"
                    }
                )
                documents.append(doc)

            except Exception as e:
                logger.warning(f"Failed to read file {md_file}: {e}")
        
        # Enrich metadata
        for doc in documents:
            self._enhance_metadata(doc)
        
        self.documents = documents
        logger.info(f"Successfully loaded {len(documents)} documents")
        return documents
    
    def _enhance_metadata(self, doc: Document):
        """
        Enrich document metadata.

        Args:
            doc: Document to enrich
        """
        file_path = Path(doc.metadata.get('source', ''))
        path_parts = [p.lower() for p in file_path.parts]
        
        # Extract dish category
        doc.metadata['category'] = 'Other'
        for key, value in self.CATEGORY_MAPPING.items():
            if key in path_parts:
                doc.metadata['category'] = value
                break
        
        # Extract dish name (prefer H1)
        dish_name = None
        for line in doc.page_content.splitlines():
            if line.startswith("# "):
                dish_name = line[2:].strip()
                break
        if not dish_name:
            dish_name = file_path.stem.replace("_", " ").replace("-", " ").strip()
        doc.metadata['dish_name'] = dish_name

        # Difficulty not available in this dataset; keep unknown
        doc.metadata['difficulty'] = 'unknown'

    @classmethod
    def get_supported_categories(cls) -> List[str]:
        """Return supported category labels."""
        return cls.CATEGORY_LABELS

    @classmethod
    def get_supported_difficulties(cls) -> List[str]:
        """Return supported difficulty labels."""
        return cls.DIFFICULTY_LABELS
    
    def chunk_documents(self) -> List[Document]:
        """
        Markdown structure-aware chunking.

        Returns:
            Chunked document list
        """
        logger.info("Running markdown structure-aware chunking...")

        if not self.documents:
            raise ValueError("Please load documents first")

        # Use markdown header splitter
        chunks = self._markdown_header_split()

        # Add common metadata to each chunk
        for i, chunk in enumerate(chunks):
            if 'chunk_id' not in chunk.metadata:
                # Generate chunk_id if splitter did not provide one
                chunk.metadata['chunk_id'] = str(uuid.uuid4())
            chunk.metadata['batch_index'] = i
            chunk.metadata['chunk_size'] = len(chunk.page_content)

        self.chunks = chunks
        logger.info(f"Markdown chunking completed with {len(chunks)} chunks")
        return chunks

    def _markdown_header_split(self) -> List[Document]:
        """
        Structured split using markdown headers.

        Returns:
            Documents split by header structure
        """
        # Define header levels to split on
        headers_to_split_on = [
            ("#", "H1"),
            ("##", "H2"),
            ("###", "H3")
        ]

        # Create markdown splitter
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False  # Keep headers for context clarity
        )

        all_chunks = []

        for doc in self.documents:
            try:
                # Check whether the content includes markdown headers
                content_preview = doc.page_content[:200]
                has_headers = any(line.strip().startswith('#') for line in content_preview.split('\n'))

                if not has_headers:
                    logger.warning(f"No markdown headers found in document {doc.metadata.get('dish_name', 'Unknown')}")
                    logger.debug(f"Content preview: {content_preview}")

                # Split each document by markdown headers
                md_chunks = markdown_splitter.split_text(doc.page_content)

                logger.debug(f"Document {doc.metadata.get('dish_name', 'Unknown')} split into {len(md_chunks)} chunks")

                # If splitting yields <=1 chunk, the document likely has weak header structure
                if len(md_chunks) <= 1:
                    logger.warning(f"Document {doc.metadata.get('dish_name', 'Unknown')} could not be split by headers")

                # Build parent-child mapping
                parent_id = doc.metadata["parent_id"]

                for i, chunk in enumerate(md_chunks):
                    # Assign unique child chunk ID
                    child_id = str(uuid.uuid4())

                    # Merge source metadata and chunk metadata
                    chunk.metadata.update(doc.metadata)
                    chunk.metadata.update({
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "doc_type": "child",
                        "chunk_index": i
                    })

                    # Save parent-child relation
                    self.parent_child_map[child_id] = parent_id

                all_chunks.extend(md_chunks)

            except Exception as e:
                logger.warning(f"Markdown split failed for {doc.metadata.get('source', 'Unknown')}: {e}")
                # Fallback: use full document as a single chunk
                all_chunks.append(doc)

        logger.info(f"Markdown structure split completed with {len(all_chunks)} chunks")
        return all_chunks

    def filter_documents_by_category(self, category: str) -> List[Document]:
        """
        Filter documents by category.

        Args:
            category: Dish category

        Returns:
            Filtered documents
        """
        return [doc for doc in self.documents if doc.metadata.get('category') == category]
    
    def filter_documents_by_difficulty(self, difficulty: str) -> List[Document]:
        """
        Filter documents by difficulty.

        Args:
            difficulty: Difficulty label

        Returns:
            Filtered documents
        """
        return [doc for doc in self.documents if doc.metadata.get('difficulty') == difficulty]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get dataset statistics.

        Returns:
            Statistics dictionary
        """
        if not self.documents:
            return {}

        categories = {}
        difficulties = {}

        for doc in self.documents:
            # Category distribution
            category = doc.metadata.get('category', 'Unknown')
            categories[category] = categories.get(category, 0) + 1

            # Difficulty distribution
            difficulty = doc.metadata.get('difficulty', 'Unknown')
            difficulties[difficulty] = difficulties.get(difficulty, 0) + 1

        return {
            'total_documents': len(self.documents),
            'total_chunks': len(self.chunks),
            'categories': categories,
            'difficulties': difficulties,
            'avg_chunk_size': sum(chunk.metadata.get('chunk_size', 0) for chunk in self.chunks) / len(self.chunks) if self.chunks else 0
        }
    
    def export_metadata(self, output_path: str):
        """
        Export metadata to a JSON file.

        Args:
            output_path: Output file path
        """
        import json
        
        metadata_list = []
        for doc in self.documents:
            metadata_list.append({
                'source': doc.metadata.get('source'),
                'dish_name': doc.metadata.get('dish_name'),
                'category': doc.metadata.get('category'),
                'difficulty': doc.metadata.get('difficulty'),
                'content_length': len(doc.page_content)
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_list, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Metadata exported to: {output_path}")

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        """
        Resolve parent documents from retrieved child chunks with deduplication.

        Args:
            child_chunks: Retrieved child chunk list

        Returns:
            Parent document list (deduplicated and relevance-ordered)
        """
        # Count parent hit frequency as a relevance indicator
        parent_relevance = {}
        parent_docs_map = {}

        # Collect all related parent IDs and relevance
        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id")
            if parent_id:
                # Increase relevance count
                parent_relevance[parent_id] = parent_relevance.get(parent_id, 0) + 1

                # Cache parent document to avoid repeated lookup
                if parent_id not in parent_docs_map:
                    for doc in self.documents:
                        if doc.metadata.get("parent_id") == parent_id:
                            parent_docs_map[parent_id] = doc
                            break

        # Sort by relevance count (higher first)
        sorted_parent_ids = sorted(parent_relevance.keys(),
                                 key=lambda x: parent_relevance[x],
                                 reverse=True)

        # Build deduplicated parent doc list
        parent_docs = []
        for parent_id in sorted_parent_ids:
            if parent_id in parent_docs_map:
                parent_docs.append(parent_docs_map[parent_id])

        # Collect parent names and relevance info for logging
        parent_info = []
        for doc in parent_docs:
            dish_name = doc.metadata.get('dish_name', 'Unknown dish')
            parent_id = doc.metadata.get('parent_id')
            relevance_count = parent_relevance.get(parent_id, 0)
            parent_info.append(f"{dish_name}({relevance_count} chunks)")

        logger.info(
            f"Resolved {len(parent_docs)} unique parent docs from {len(child_chunks)} child chunks: {', '.join(parent_info)}"
        )
        return parent_docs
