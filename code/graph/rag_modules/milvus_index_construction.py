"""Milvus index construction module."""

import logging
import time
from typing import List, Dict, Any, Optional

from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import numpy as np

logger = logging.getLogger(__name__)

class MilvusIndexConstructionModule:
    """Build and manage Milvus vector indexes."""

    def __init__(self, 
                 host: str = "localhost", 
                 port: int = 19530,
                 collection_name: str = "cooking_knowledge",
                 dimension: int = 512,
                 model_name: str = "BAAI/bge-small-zh-v1.5"):
        """
        Initialize Milvus index builder.

        Args:
            host: Milvus host
            port: Milvus port
            collection_name: Collection name
            dimension: Embedding dimension
            model_name: Embedding model name
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dimension = dimension
        self.model_name = model_name
        
        self.client = None
        self.embeddings = None
        self.collection_created = False
        
        self._setup_client()
        self._setup_embeddings()
    
    def _safe_truncate(self, text: str, max_length: int) -> str:
        """
        Safely truncate string values, handling None.

        Args:
            text: Input text
            max_length: Maximum length

        Returns:
            Truncated string
        """
        if text is None:
            return ""
        return str(text)[:max_length]
    
    def _setup_client(self):
        """Initialize Milvus client."""
        try:
            self.client = MilvusClient(
                uri=f"http://{self.host}:{self.port}"
            )
            logger.info(f"Connected to Milvus server: {self.host}:{self.port}")
            
            # Test connection
            collections = self.client.list_collections()
            logger.info(f"Connection successful, current collections: {collections}")
            
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise
    
    def _setup_embeddings(self):
        """Initialize embedding model."""
        logger.info(f"Initializing embedding model: {self.model_name}")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        logger.info("Embedding model initialized")
    
    def _create_collection_schema(self) -> CollectionSchema:
        """
        Create collection schema.

        Returns:
            Collection schema object
        """
        # Define fields
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=150, is_primary=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=15000),
            FieldSchema(name="node_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="recipe_name", dtype=DataType.VARCHAR, max_length=300),
            FieldSchema(name="node_type", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="cuisine_type", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="difficulty", dtype=DataType.INT64),
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=150),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=100)
        ]
        
        # Build collection schema
        schema = CollectionSchema(
            fields=fields,
            description="Cooking knowledge graph vector collection"
        )
        
        return schema
    
    def create_collection(self, force_recreate: bool = False) -> bool:
        """
        Create Milvus collection.

        Args:
            force_recreate: Whether to force recreation

        Returns:
            Whether creation succeeds
        """
        try:
            # Check whether collection exists
            if self.client.has_collection(self.collection_name):
                if force_recreate:
                    logger.info(f"Deleting existing collection: {self.collection_name}")
                    self.client.drop_collection(self.collection_name)
                else:
                    logger.info(f"Collection {self.collection_name} already exists")
                    self.collection_created = True
                    return True
            
            # Create collection
            schema = self._create_collection_schema()
            
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                metric_type="COSINE",  # Cosine similarity
                consistency_level="Strong"
            )
            
            logger.info(f"Successfully created collection: {self.collection_name}")
            self.collection_created = True
            
            return True
            
        except Exception as e:
            logger.error(f"Collection creation failed: {e}")
            return False
    
    def create_index(self) -> bool:
        """
        Create vector index.

        Returns:
            Whether creation succeeds
        """
        try:
            if not self.collection_created:
                raise ValueError("Please create the collection first.")
            
            # Build correct IndexParams via prepare_index_params
            index_params = self.client.prepare_index_params()
            
            # Add vector field index
            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={
                    "M": 16,
                    "efConstruction": 200
                }
            )
            
            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )
            
            logger.info("Vector index created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Index creation failed: {e}")
            return False
    
    def build_vector_index(self, chunks: List[Document]) -> bool:
        """
        Build vector index from document chunks.

        Args:
            chunks: Document chunk list

        Returns:
            Whether build succeeds
        """
        logger.info(f"Building Milvus vector index, document count: {len(chunks)}...")
        
        if not chunks:
            raise ValueError("Document chunk list cannot be empty.")
        
        try:
            # 1. Create collection (force recreate for schema compatibility)
            if not self.create_collection(force_recreate=True):
                return False
            
            # 2. Prepare data
            logger.info("Generating vector embeddings...")
            texts = [chunk.page_content for chunk in chunks]
            vectors = self.embeddings.embed_documents(texts)
            
            # 3. Prepare insert payload
            entities = []
            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
                entity = {
                    "id": self._safe_truncate(chunk.metadata.get("chunk_id", f"chunk_{i}"), 150),
                    "vector": vector,
                    "text": self._safe_truncate(chunk.page_content, 15000),
                    "node_id": self._safe_truncate(chunk.metadata.get("node_id", ""), 100),
                    "recipe_name": self._safe_truncate(chunk.metadata.get("recipe_name", ""), 300),
                    "node_type": self._safe_truncate(chunk.metadata.get("node_type", ""), 100),
                    "category": self._safe_truncate(chunk.metadata.get("category", ""), 100),
                    "cuisine_type": self._safe_truncate(chunk.metadata.get("cuisine_type", ""), 200),
                    "difficulty": int(chunk.metadata.get("difficulty", 0)),
                    "doc_type": self._safe_truncate(chunk.metadata.get("doc_type", ""), 50),
                    "chunk_id": self._safe_truncate(chunk.metadata.get("chunk_id", f"chunk_{i}"), 150),
                    "parent_id": self._safe_truncate(chunk.metadata.get("parent_id", ""), 100)
                }
                entities.append(entity)
            
            # 4. Batch insert
            logger.info("Inserting vector data...")
            batch_size = 100
            for i in range(0, len(entities), batch_size):
                batch = entities[i:i + batch_size]
                self.client.insert(
                    collection_name=self.collection_name,
                    data=batch
                )
                logger.info(f"Inserted {min(i + batch_size, len(entities))}/{len(entities)}  rows")
            
            # 5. Create index
            if not self.create_index():
                return False
            
            # 6. Load collection into memory
            self.client.load_collection(self.collection_name)
            logger.info("Collection loaded into memory")
            
            # 7. Wait for index build completion
            logger.info("Waiting for index build to complete...")
            time.sleep(2)
            
            logger.info(f"Vector index build complete, total vectors: {len(chunks)}")
            return True
            
        except Exception as e:
            logger.error(f"Vector index build failed: {e}")
            return False
    
    def add_documents(self, new_chunks: List[Document]) -> bool:
        """
        Add new documents to existing index.

        Args:
            new_chunks: New document chunks

        Returns:
            Whether insertion succeeds
        """
        if not self.collection_created:
            raise ValueError("Please build the vector index first.")
        
        logger.info(f"Adding {len(new_chunks)}  new documents to index...")
        
        try:
            # Generate embeddings
            texts = [chunk.page_content for chunk in new_chunks]
            vectors = self.embeddings.embed_documents(texts)
            
            # Prepare insert payload
            entities = []
            for i, (chunk, vector) in enumerate(zip(new_chunks, vectors)):
                entity = {
                    "id": self._safe_truncate(chunk.metadata.get("chunk_id", f"new_chunk_{i}_{int(time.time())}"), 150),
                    "vector": vector,
                    "text": self._safe_truncate(chunk.page_content, 15000),
                    "node_id": self._safe_truncate(chunk.metadata.get("node_id", ""), 100),
                    "recipe_name": self._safe_truncate(chunk.metadata.get("recipe_name", ""), 300),
                    "node_type": self._safe_truncate(chunk.metadata.get("node_type", ""), 100),
                    "category": self._safe_truncate(chunk.metadata.get("category", ""), 100),
                    "cuisine_type": self._safe_truncate(chunk.metadata.get("cuisine_type", ""), 200),
                    "difficulty": int(chunk.metadata.get("difficulty", 0)),
                    "doc_type": self._safe_truncate(chunk.metadata.get("doc_type", ""), 50),
                    "chunk_id": self._safe_truncate(chunk.metadata.get("chunk_id", f"new_chunk_{i}_{int(time.time())}"), 150),
                    "parent_id": self._safe_truncate(chunk.metadata.get("parent_id", ""), 100)
                }
                entities.append(entity)
            
            # Insert data
            self.client.insert(
                collection_name=self.collection_name,
                data=entities
            )
            
            logger.info("New documents added")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add new documents: {e}")
            return False
    
    def similarity_search(self, query: str, k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Similarity search.

        Args:
            query: Query text
            k: Number of results
            filters: Filter conditions

        Returns:
            Search result list
        """
        if not self.collection_created:
            raise ValueError("Please build or load the vector index first.")
        
        try:
            # Generate query embedding
            query_vector = self.embeddings.embed_query(query)
            
            # Build filter expression
            filter_expr = ""
            if filters:
                filter_conditions = []
                for key, value in filters.items():
                    if isinstance(value, str):
                        filter_conditions.append(f'{key} == "{value}"')
                    elif isinstance(value, (int, float)):
                        filter_conditions.append(f'{key} == {value}')
                    elif isinstance(value, list):
                        # Support IN operation
                        if all(isinstance(v, str) for v in value):
                            value_str = '", "'.join(value)
                            filter_conditions.append(f'{key} in ["{value_str}"]')
                        else:
                            value_str = ', '.join(map(str, value))
                            filter_conditions.append(f'{key} in [{value_str}]')
                
                if filter_conditions:
                    filter_expr = " and ".join(filter_conditions)
            
            # Execute search
            search_params = {
                "metric_type": "COSINE",
                "params": {"ef": 64}
            }
            
            # Build search arguments to avoid duplicate parameter passing
            search_kwargs = {
                "collection_name": self.collection_name,
                "data": [query_vector],
                "anns_field": "vector",
                "limit": k,
                "output_fields": ["text", "node_id", "recipe_name", "node_type", 
                                "category", "cuisine_type", "difficulty", "doc_type",
                                "chunk_id", "parent_id"],
                "search_params": search_params
            }
            
            # Add filter only when filter expression exists
            if filter_expr:
                search_kwargs["filter"] = filter_expr
                
            results = self.client.search(**search_kwargs)
            
            # Format results
            formatted_results = []
            if results and len(results) > 0:
                for hit in results[0]:  # results[0] because only one query vector is sent
                    result = {
                        "id": hit["id"],
                        "score": hit["distance"],  # With COSINE metric here, larger means more similar
                        "text": hit["entity"]["text"],
                        "metadata": {
                            "node_id": hit["entity"]["node_id"],
                            "recipe_name": hit["entity"]["recipe_name"],
                            "node_type": hit["entity"]["node_type"],
                            "category": hit["entity"]["category"],
                            "cuisine_type": hit["entity"]["cuisine_type"],
                            "difficulty": hit["entity"]["difficulty"],
                            "doc_type": hit["entity"]["doc_type"],
                            "chunk_id": hit["entity"]["chunk_id"],
                            "parent_id": hit["entity"]["parent_id"]
                        }
                    }
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get collection statistics.

        Returns:
            Statistics dictionary
        """
        try:
            if not self.collection_created:
                return {"error": "Collection not created"}
            
            stats = self.client.get_collection_stats(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "row_count": stats.get("row_count", 0),
                "index_building_progress": stats.get("index_building_progress", 0),
                "stats": stats
            }
            
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {"error": str(e)}
    
    def delete_collection(self) -> bool:
        """
        Delete collection.

        Returns:
            Whether deletion succeeds
        """
        try:
            if self.client.has_collection(self.collection_name):
                self.client.drop_collection(self.collection_name)
                logger.info(f"Collection {self.collection_name} deleted")
                self.collection_created = False
                return True
            else:
                logger.info(f"Collection {self.collection_name} does not exist")
                return True
                
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False
    
    def has_collection(self) -> bool:
        """
        Check whether collection exists.

        Returns:
            Existence flag
        """
        try:
            return self.client.has_collection(self.collection_name)
        except Exception as e:
            logger.error(f"Failed to check collection existence: {e}")
            return False
    
    def load_collection(self) -> bool:
        """
        Load collection into memory.

        Returns:
            Whether load succeeds
        """
        try:
            if not self.client.has_collection(self.collection_name):
                logger.error(f"Collection {self.collection_name} does not exist")
                return False
            
            self.client.load_collection(self.collection_name)
            self.collection_created = True
            logger.info(f"Collection {self.collection_name} loaded into memory")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load collection: {e}")
            return False
    
    def close(self):
        """Close connection."""
        if hasattr(self, 'client') and self.client:
            # Milvus client does not require explicit close
            logger.info("Milvus connection closed")
    
    def __del__(self):
        """Destructor."""
        self.close() 
