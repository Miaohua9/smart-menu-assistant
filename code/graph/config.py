"""Configuration for the graph-based RAG system."""

import os
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class GraphRAGConfig:
    """Configuration model for Graph RAG."""

    # Neo4j settings
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "graph12345")
    # Community edition defaults to the single database "neo4j"
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Milvus settings
    milvus_host: str = os.getenv("MILVUS_HOST", "localhost")
    milvus_port: int = int(os.getenv("MILVUS_PORT", "19530"))
    milvus_collection_name: str = os.getenv("MILVUS_COLLECTION_NAME", "graph_cooking_knowledge")
    milvus_dimension: int = int(os.getenv("MILVUS_DIMENSION", "384"))  # BGE-small-en-v1.5 embedding dim

    # Model settings
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    llm_model: str = os.getenv("LLM_MODEL", "deepseek-chat")

    # Retrieval settings (LightRAG round-robin strategy)
    top_k: int = 5

    # Generation settings
    temperature: float = 0.1
    max_tokens: int = 2048

    # Graph data processing settings
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_graph_depth: int = 2  # Maximum traversal depth in graph retrieval

    def __post_init__(self):
        """Post-init hook."""
        # LightRAG uses round-robin strategy, no weight validation required.
        pass
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'GraphRAGConfig':
        """Create configuration object from a dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration object to dictionary."""
        return {
            'neo4j_uri': self.neo4j_uri,
            'neo4j_user': self.neo4j_user,
            'neo4j_password': self.neo4j_password,
            'neo4j_database': self.neo4j_database,
            'milvus_host': self.milvus_host,
            'milvus_port': self.milvus_port,
            'milvus_collection_name': self.milvus_collection_name,
            'milvus_dimension': self.milvus_dimension,
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            'top_k': self.top_k,

            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'max_graph_depth': self.max_graph_depth
        }

# Default configuration instance
DEFAULT_CONFIG = GraphRAGConfig() 
