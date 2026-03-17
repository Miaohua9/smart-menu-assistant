"""Graph database data preparation module."""

import logging
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from neo4j import GraphDatabase
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

@dataclass
class GraphNode:
    """Graph node data structure."""
    node_id: str
    labels: List[str]
    name: str
    properties: Dict[str, Any]

@dataclass
class GraphRelation:
    """Graph relation data structure."""
    start_node_id: str
    end_node_id: str
    relation_type: str
    properties: Dict[str, Any]

class GraphDataPreparationModule:
    """Load graph data from Neo4j and convert it into documents."""
    
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        """
        Initialize graph database connection.

        Args:
            uri: Neo4j connection URI
            user: Username
            password: Password
            database: Database name
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self.driver = None
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.recipes: List[GraphNode] = []
        self.ingredients: List[GraphNode] = []
        self.cooking_steps: List[GraphNode] = []
        
        self._connect()
    
    def _connect(self):
        """Establish Neo4j connection."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri, 
                auth=(self.user, self.password),
                database=self.database
            )
            logger.info(f"Connected to Neo4j database: {self.uri}")
            
            # Connection test
            with self.driver.session() as session:
                result = session.run("RETURN 1 as test")
                test_result = result.single()
                if test_result:
                    logger.info("Neo4j connection test successful")
                    
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def close(self):
        """Close database connection."""
        if hasattr(self, 'driver') and self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")
    
    def load_graph_data(self) -> Dict[str, Any]:
        """
        Load graph data from Neo4j.

        Returns:
            Dictionary with node statistics
        """
        logger.info("Loading graph data from Neo4j...")
        
        with self.driver.session() as session:
            # Load recipe nodes and resolve category via relationship when available
            recipes_query = """
            MATCH (r:Recipe)
            WHERE r.nodeId >= '200000000'
            OPTIONAL MATCH (r)-[:BELONGS_TO_CATEGORY]->(c:Category)
            WITH r, collect(c.name) as categories
            RETURN r.nodeId as nodeId, labels(r) as labels, r.name as name, 
                   properties(r) as originalProperties,
                   CASE WHEN size(categories) > 0 
                        THEN categories[0] 
                        ELSE COALESCE(r.category, 'Unknown') END as mainCategory,
                   CASE WHEN size(categories) > 0 
                        THEN categories 
                        ELSE [COALESCE(r.category, 'Unknown')] END as allCategories
            ORDER BY r.nodeId
            """
            
            result = session.run(recipes_query)
            self.recipes = []
            for record in result:
                # Merge original properties with normalized category fields
                properties = dict(record["originalProperties"])
                properties["category"] = record["mainCategory"]
                properties["all_categories"] = record["allCategories"]
                
                node = GraphNode(
                    node_id=record["nodeId"],
                    labels=record["labels"],
                    name=record["name"],
                    properties=properties
                )
                self.recipes.append(node)
            
            logger.info(f"Loaded {len(self.recipes)}  recipe nodes")
            
            # Load ingredient nodes
            ingredients_query = """
            MATCH (i:Ingredient)
            WHERE i.nodeId >= '200000000'
            RETURN i.nodeId as nodeId, labels(i) as labels, i.name as name,
                   properties(i) as properties
            ORDER BY i.nodeId
            """
            
            result = session.run(ingredients_query)
            self.ingredients = []
            for record in result:
                node = GraphNode(
                    node_id=record["nodeId"],
                    labels=record["labels"],
                    name=record["name"],
                    properties=record["properties"]
                )
                self.ingredients.append(node)
            
            logger.info(f"Loaded {len(self.ingredients)}  ingredient nodes")
            
            # Load cooking-step nodes
            steps_query = """
            MATCH (s:CookingStep)
            WHERE s.nodeId >= '200000000'
            RETURN s.nodeId as nodeId, labels(s) as labels, s.name as name,
                   properties(s) as properties
            ORDER BY s.nodeId
            """
            
            result = session.run(steps_query)
            self.cooking_steps = []
            for record in result:
                node = GraphNode(
                    node_id=record["nodeId"],
                    labels=record["labels"],
                    name=record["name"],
                    properties=record["properties"]
                )
                self.cooking_steps.append(node)
            
            logger.info(f"Loaded {len(self.cooking_steps)}  cooking-step nodes")
        
        return {
            'recipes': len(self.recipes),
            'ingredients': len(self.ingredients),
            'cooking_steps': len(self.cooking_steps)
        }
    
    def build_recipe_documents(self) -> List[Document]:
        """
        Build recipe documents with linked ingredients and steps.

        Returns:
            Structured recipe document list
        """
        logger.info("Building recipe documents...")
        
        documents = []
        
        with self.driver.session() as session:
            for recipe in self.recipes:
                try:
                    recipe_id = recipe.node_id
                    recipe_name = recipe.name
                    
                    # Fetch ingredients linked to this recipe
                    ingredients_query = """
                    MATCH (r:Recipe {nodeId: $recipe_id})-[req:REQUIRES]->(i:Ingredient)
                    RETURN i.name as name, i.category as category, 
                           req.amount as amount, req.unit as unit,
                           i.description as description
                    ORDER BY i.name
                    """
                    
                    ingredients_result = session.run(ingredients_query, {"recipe_id": recipe_id})
                    ingredients_info = []
                    for ing_record in ingredients_result:
                        amount = ing_record.get("amount", "") or ""
                        unit = ing_record.get("unit", "") or ""
                        ingredient_text = f"{ing_record['name']}"
                        if amount or unit:
                            qty = " ".join([p for p in [amount, unit] if p]).strip()
                            if qty:
                                ingredient_text += f" ({qty})"
                        if ing_record.get("description"):
                            ingredient_text += f" - {ing_record['description']}"
                        ingredients_info.append(ingredient_text)
                    
                    # Fetch cooking steps linked to this recipe
                    steps_query = """
                    MATCH (r:Recipe {nodeId: $recipe_id})-[c:CONTAINS_STEP]->(s:CookingStep)
                    RETURN s.name as name, s.description as description,
                           s.stepNumber as stepNumber, s.methods as methods,
                           s.tools as tools, s.timeEstimate as timeEstimate,
                           c.stepOrder as stepOrder
                    ORDER BY COALESCE(c.stepOrder, s.stepNumber, 999)
                    """
                    
                    steps_result = session.run(steps_query, {"recipe_id": recipe_id})
                    steps_info = []
                    for step_record in steps_result:
                        step_text = f"Step: {step_record['name']}"
                        if step_record.get("description"):
                            step_text += f"\nDescription: {step_record['description']}"
                        if step_record.get("methods"):
                            step_text += f"\nMethod: {step_record['methods']}"
                        if step_record.get("tools"):
                            step_text += f"\nTools: {step_record['tools']}"
                        if step_record.get("timeEstimate"):
                            step_text += f"\nTime: {step_record['timeEstimate']}"
                        steps_info.append(step_text)
                    
                    # Build full recipe document content
                    content_parts = [f"# {recipe_name}"]
                    
                    # Add base recipe metadata
                    if recipe.properties.get("description"):
                        content_parts.append(f"\n## Description\n{recipe.properties['description']}")
                    
                    if recipe.properties.get("cuisineType"):
                        content_parts.append(f"\nCuisine: {recipe.properties['cuisineType']}")
                    
                    if recipe.properties.get("difficulty"):
                        content_parts.append(f"Difficulty: {recipe.properties['difficulty']}")
                    
                    if recipe.properties.get("prepTime") or recipe.properties.get("cookTime"):
                        time_info = []
                        if recipe.properties.get("prepTime"):
                            time_info.append(f"Prep time: {recipe.properties['prepTime']}")
                        if recipe.properties.get("cookTime"):
                            time_info.append(f"Cook time: {recipe.properties['cookTime']}")
                        content_parts.append(f"\nTime: {', '.join(time_info)}")
                    
                    if recipe.properties.get("servings"):
                        content_parts.append(f"Servings: {recipe.properties['servings']}")
                    
                    # Add ingredient section
                    if ingredients_info:
                        content_parts.append("\n## Ingredients")
                        for i, ingredient in enumerate(ingredients_info, 1):
                            content_parts.append(f"{i}. {ingredient}")
                    
                    # Add steps section
                    if steps_info:
                        content_parts.append("\n## Steps")
                        for i, step in enumerate(steps_info, 1):
                            content_parts.append(f"\n### Step {i}\n{step}")
                    
                    # Add tags section
                    if recipe.properties.get("tags"):
                        content_parts.append(f"\n## Tags\n{recipe.properties['tags']}")
                    
                    # Compose final content
                    full_content = "\n".join(content_parts)
                    
                    # Create document object
                    doc = Document(
                        page_content=full_content,
                        metadata={
                            "node_id": recipe_id,
                            "recipe_name": recipe_name,
                            "node_type": "Recipe",
                            "category": recipe.properties.get("category", "Unknown"),
                            "cuisine_type": recipe.properties.get("cuisineType", "Unknown"),
                            "difficulty": recipe.properties.get("difficulty", 0),
                            "prep_time": recipe.properties.get("prepTime", ""),
                            "cook_time": recipe.properties.get("cookTime", ""),
                            "servings": recipe.properties.get("servings", ""),
                            "ingredients_count": len(ingredients_info),
                            "steps_count": len(steps_info),
                            "doc_type": "recipe",
                            "content_length": len(full_content)
                        }
                    )
                    
                    documents.append(doc)
                    
                except Exception as e:
                    logger.warning(f"Failed to build recipe document {recipe_name} (ID: {recipe_id}): {e}")
                    continue
        
        self.documents = documents
        logger.info(f"Successfully built {len(documents)}  recipe documents")
        return documents
    
    def chunk_documents(self, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Document]:
        """
        Chunk recipe documents.

        Args:
            chunk_size: Chunk size
            chunk_overlap: Chunk overlap size

        Returns:
            Chunked documents
        """
        logger.info(f"Chunking documents, chunk size: {chunk_size}, overlap: {chunk_overlap}")
        
        if not self.documents:
            raise ValueError("Please build documents first.")
        
        chunks = []
        chunk_id = 0
        min_chunk_size = 120
        max_chunk_size = chunk_size * 2
        
        for doc in self.documents:
            content = doc.page_content
            
            # Simple length-based chunking
            if len(content) <= chunk_size:
                # Content is short enough; no split needed
                if len(content) >= min_chunk_size:
                    chunk = Document(
                        page_content=content,
                        metadata={
                            **doc.metadata,
                            "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                            "parent_id": doc.metadata["node_id"],
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "chunk_size": len(content),
                            "doc_type": "chunk"
                        }
                    )
                    chunks.append(chunk)
                    chunk_id += 1
            else:
                # Split by sections (based on markdown headers)
                sections = content.split('\n## ')
                if len(sections) <= 1:
                    # No second-level header; force split by length
                    total_chunks = (len(content) - 1) // (chunk_size - chunk_overlap) + 1
                    
                    for i in range(total_chunks):
                        start = i * (chunk_size - chunk_overlap)
                        end = min(start + chunk_size, len(content))
                        
                        chunk_content = content[start:end]
                        
                        if len(chunk_content) >= min_chunk_size:
                            chunk = Document(
                                page_content=chunk_content,
                                metadata={
                                    **doc.metadata,
                                    "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                                    "parent_id": doc.metadata["node_id"],
                                    "chunk_index": i,
                                    "total_chunks": total_chunks,
                                    "chunk_size": len(chunk_content),
                                    "doc_type": "chunk"
                                }
                            )
                            chunks.append(chunk)
                            chunk_id += 1
                else:
                    # Split by section
                    total_chunks = len(sections)
                    for i, section in enumerate(sections):
                        if i == 0:
                            # First segment keeps the existing title block
                            chunk_content = section
                        else:
                            # Other sections restore '##' header
                            chunk_content = f"## {section}"

                        section_title = section.split('\n')[0] if i > 0 else "Main Title"

                        # Always split Steps section by step headings for cleaner chunks
                        if section_title.strip().lower().startswith("steps"):
                            step_parts = chunk_content.split("\n### Step ")
                            # step_parts[0] includes "## Steps" header
                            step_texts = []
                            for j, part in enumerate(step_parts):
                                if j == 0:
                                    continue
                                step_texts.append("### Step " + part.strip())

                            if step_texts:
                                buffer = "## Steps"
                                for step_text in step_texts:
                                    candidate = buffer + "\n\n" + step_text
                                    if len(candidate) > chunk_size and buffer != "## Steps":
                                        if len(buffer) >= min_chunk_size:
                                            chunk = Document(
                                                page_content=buffer,
                                                metadata={
                                                    **doc.metadata,
                                                    "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                                                    "parent_id": doc.metadata["node_id"],
                                                    "chunk_index": i,
                                                    "total_chunks": total_chunks,
                                                    "chunk_size": len(buffer),
                                                    "doc_type": "chunk",
                                                    "section_title": "Steps"
                                                }
                                            )
                                            chunks.append(chunk)
                                            chunk_id += 1
                                        buffer = "## Steps"
                                    buffer = buffer + "\n\n" + step_text if buffer != "## Steps" else buffer + "\n\n" + step_text

                                # flush remainder
                                if len(buffer) >= min_chunk_size:
                                    chunk = Document(
                                        page_content=buffer,
                                        metadata={
                                            **doc.metadata,
                                            "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                                            "parent_id": doc.metadata["node_id"],
                                            "chunk_index": i,
                                            "total_chunks": total_chunks,
                                            "chunk_size": len(buffer),
                                            "doc_type": "chunk",
                                            "section_title": "Steps"
                                        }
                                    )
                                    chunks.append(chunk)
                                    chunk_id += 1
                            # skip default handling for Steps
                            continue

                        # If section is too long, split by step headings
                        if len(chunk_content) > max_chunk_size and chunk_content.startswith("## Steps"):
                            step_parts = chunk_content.split("\n### Step ")
                            for j, part in enumerate(step_parts):
                                if j == 0:
                                    step_chunk = part.strip()
                                else:
                                    step_chunk = "### Step " + part
                                if not step_chunk:
                                    continue
                                if len(step_chunk) < min_chunk_size:
                                    continue
                                if len(step_chunk) > max_chunk_size:
                                    # hard split if still too long
                                    for k in range(0, len(step_chunk), chunk_size - chunk_overlap):
                                        sub = step_chunk[k:k + chunk_size]
                                        if len(sub) < min_chunk_size:
                                            continue
                                        chunk = Document(
                                            page_content=sub,
                                            metadata={
                                                **doc.metadata,
                                                "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                                                "parent_id": doc.metadata["node_id"],
                                                "chunk_index": i,
                                                "total_chunks": total_chunks,
                                                "chunk_size": len(sub),
                                                "doc_type": "chunk",
                                                "section_title": "Steps"
                                            }
                                        )
                                        chunks.append(chunk)
                                        chunk_id += 1
                                else:
                                    chunk = Document(
                                        page_content=step_chunk,
                                        metadata={
                                            **doc.metadata,
                                            "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                                            "parent_id": doc.metadata["node_id"],
                                            "chunk_index": i,
                                            "total_chunks": total_chunks,
                                            "chunk_size": len(step_chunk),
                                            "doc_type": "chunk",
                                            "section_title": "Steps"
                                        }
                                    )
                                    chunks.append(chunk)
                                    chunk_id += 1
                            continue

                        if len(chunk_content) < min_chunk_size:
                            continue

                        chunk = Document(
                            page_content=chunk_content,
                            metadata={
                                **doc.metadata,
                                "chunk_id": f"{doc.metadata['node_id']}_chunk_{chunk_id}",
                                "parent_id": doc.metadata["node_id"],
                                "chunk_index": i,
                                "total_chunks": total_chunks,
                                "chunk_size": len(chunk_content),
                                "doc_type": "chunk",
                                "section_title": section_title
                            }
                        )
                        chunks.append(chunk)
                        chunk_id += 1
        
        self.chunks = chunks
        logger.info(f"Document chunking complete, total chunks: {len(chunks)} chunks")
        return chunks
    

    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get data statistics.

        Returns:
            Statistics dictionary
        """
        stats = {
            'total_recipes': len(self.recipes),
            'total_ingredients': len(self.ingredients),
            'total_cooking_steps': len(self.cooking_steps),
            'total_documents': len(self.documents),
            'total_chunks': len(self.chunks)
        }
        
        if self.documents:
            # Category statistics
            categories = {}
            cuisines = {}
            difficulties = {}
            
            for doc in self.documents:
                category = doc.metadata.get('category', 'Unknown')
                categories[category] = categories.get(category, 0) + 1
                
                cuisine = doc.metadata.get('cuisine_type', 'Unknown')
                cuisines[cuisine] = cuisines.get(cuisine, 0) + 1
                
                difficulty = doc.metadata.get('difficulty', 0)
                difficulties[str(difficulty)] = difficulties.get(str(difficulty), 0) + 1
            
            stats.update({
                'categories': categories,
                'cuisines': cuisines,
                'difficulties': difficulties,
                'avg_content_length': sum(doc.metadata.get('content_length', 0) for doc in self.documents) / len(self.documents),
                'avg_chunk_size': sum(chunk.metadata.get('chunk_size', 0) for chunk in self.chunks) / len(self.chunks) if self.chunks else 0
            })
        
        return stats
    

    
    def __del__(self):
        """Destructor to ensure connections are closed."""
        self.close() 
