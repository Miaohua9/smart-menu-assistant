"""
Index construction module
"""

import logging
from typing import List
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class IndexConstructionModule:
    """Index construction module for embedding and FAISS index lifecycle."""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", index_save_path: str = "./vector_index"):
        """
        Initialize the index construction module.

        Args:
            model_name: Embedding model name
            index_save_path: Path to store the saved FAISS index
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.setup_embeddings()
    
    def setup_embeddings(self):
        """Initialize embedding model."""
        logger.info(f"Initializing embedding model: {self.model_name}")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        logger.info("Embedding model initialization completed")
    
    def build_vector_index(self, chunks: List[Document]) -> FAISS:
        """
        Build FAISS vector index from document chunks.

        Args:
            chunks: Document chunk list

        Returns:
            FAISS vector store instance
        """
        logger.info("Building FAISS vector index...")
        
        if not chunks:
            raise ValueError("Document chunk list cannot be empty")
        
        # Build FAISS vector store
        self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )
        
        logger.info(f"Vector index build completed with {len(chunks)} vectors")
        return self.vectorstore
    
    def add_documents(self, new_chunks: List[Document]):
        """
        Add new document chunks into the existing index.

        Args:
            new_chunks: New document chunk list
        """
        if not self.vectorstore:
            raise ValueError("Please build or load a vector index first")
        
        logger.info(f"Adding {len(new_chunks)} new chunks into index...")
        self.vectorstore.add_documents(new_chunks)
        logger.info("New chunk insertion completed")

    def save_index(self):
        """
        Save vector index to the configured path.
        """
        if not self.vectorstore:
            raise ValueError("Please build a vector index first")

        # Ensure save directory exists
        Path(self.index_save_path).mkdir(parents=True, exist_ok=True)

        self.vectorstore.save_local(self.index_save_path)
        logger.info(f"Vector index saved to: {self.index_save_path}")
    
    def load_index(self):
        """
        Load vector index from configured path.

        Returns:
            Loaded vector store object, or `None` on failure
        """
        if not self.embeddings:
            self.setup_embeddings()

        if not Path(self.index_save_path).exists():
            logger.info(f"Index path does not exist: {self.index_save_path}. A new index will be built.")
            return None

        try:
            self.vectorstore = FAISS.load_local(
                self.index_save_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"Vector index loaded from: {self.index_save_path}")
            return self.vectorstore
        except Exception as e:
            logger.warning(f"Failed to load vector index: {e}. A new index will be built.")
            return None
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """
        Run similarity search.

        Args:
            query: Query text
            k: Number of results to return

        Returns:
            Similar document list
        """
        if not self.vectorstore:
            raise ValueError("Please build or load a vector index first")
        
        return self.vectorstore.similarity_search(query, k=k)
