"""
RAG system configuration (FAISS English dataset)
"""

from dataclasses import dataclass
from typing import Dict, Any
from pathlib import Path

@dataclass
class RAGConfig:
    """RAG system configuration."""

    # Paths
    data_path: str = "../../data/faiss/cook/dishes_normalized"
    index_save_path: str = "./vector_index_faiss"

    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_model: str = "deepseek-chat"

    # Retrieval
    top_k: int = 3

    # Generation
    temperature: float = 0.1
    max_tokens: int = 2048

    def __post_init__(self):
        """Post-init path normalization."""
        base_dir = Path(__file__).resolve().parent
        data_path = Path(self.data_path)
        if not data_path.is_absolute():
            candidates = [
                base_dir / data_path,
                Path.cwd() / data_path,
                base_dir.parent.parent / data_path,
            ]
            for candidate in candidates:
                if candidate.exists():
                    self.data_path = str(candidate.resolve())
                    break
            else:
                # Fallback to a deterministic location relative to the module
                self.data_path = str((base_dir / data_path).resolve())
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """Create config object from dict."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dict."""
        return {
            'data_path': self.data_path,
            'index_save_path': self.index_save_path,
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            'top_k': self.top_k,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens
        }

# Default config instance
DEFAULT_CONFIG = RAGConfig()
