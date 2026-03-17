"""
Graph indexing module.

Implements key-value indexing for entities and relations:
K = short index key
V = detailed descriptive content
"""

import json
import logging
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from collections import defaultdict

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

@dataclass
class EntityKeyValue:
    """Entity key-value record."""
    entity_name: str
    index_keys: List[str]  # Index key list
    value_content: str     # Detailed content
    entity_type: str       # Entity type (Recipe, Ingredient, CookingStep)
    metadata: Dict[str, Any]

@dataclass 
class RelationKeyValue:
    """Relation key-value record."""
    relation_id: str
    index_keys: List[str]  # Multiple index keys
    value_content: str     # Relation description
    relation_type: str     # Relation type
    source_entity: str     # Source entity
    target_entity: str     # Target entity
    metadata: Dict[str, Any]

class GraphIndexingModule:
    """
    Graph indexing module.

    Core capabilities:
    1. Create key-value index for entities.
    2. Create key-value index for relations.
    3. Deduplicate graph index records.
    4. Support incremental updates.
    """
    
    def __init__(self, config, llm_client):
        self.config = config
        self.llm_client = llm_client
        
        # Key-value stores
        self.entity_kv_store: Dict[str, EntityKeyValue] = {}
        self.relation_kv_store: Dict[str, RelationKeyValue] = {}
        
        # Inverted mapping: key -> entity/relation IDs
        self.key_to_entities: Dict[str, List[str]] = defaultdict(list)
        self.key_to_relations: Dict[str, List[str]] = defaultdict(list)
        
    def create_entity_key_values(self, recipes: List[Any], ingredients: List[Any], 
                                cooking_steps: List[Any]) -> Dict[str, EntityKeyValue]:
        """Create key-value records for graph entities."""
        logger.info("Starting entity key-value creation...")
        
        # Process recipe entities
        for recipe in recipes:
            entity_id = recipe.node_id
            entity_name = recipe.name or f"Recipe_{entity_id}"
            
            # Build detailed content
            content_parts = [f"Dish: {entity_name}"]
            
            if hasattr(recipe, 'properties'):
                props = recipe.properties
                if props.get('description'):
                    content_parts.append(f"Description: {props['description']}")
                if props.get('category'):
                    content_parts.append(f"Category: {props['category']}")
                if props.get('cuisineType'):
                    content_parts.append(f"Cuisine: {props['cuisineType']}")
                if props.get('difficulty'):
                    content_parts.append(f"Difficulty: {props['difficulty']}")
                if props.get('cookingTime'):
                    content_parts.append(f"Cook time: {props['cookingTime']}")
            
            # Create entity key-value record
            entity_kv = EntityKeyValue(
                entity_name=entity_name,
                index_keys=[entity_name],  # Use name as unique index key
                value_content='\n'.join(content_parts),
                entity_type="Recipe",
                metadata={
                    "node_id": entity_id,
                    "properties": getattr(recipe, 'properties', {})
                }
            )
            
            self.entity_kv_store[entity_id] = entity_kv
            self.key_to_entities[entity_name].append(entity_id)
        
        # Process ingredient entities
        for ingredient in ingredients:
            entity_id = ingredient.node_id
            entity_name = ingredient.name or f"Ingredient_{entity_id}"
            
            content_parts = [f"Ingredient: {entity_name}"]
            
            if hasattr(ingredient, 'properties'):
                props = ingredient.properties
                if props.get('category'):
                    content_parts.append(f"Category: {props['category']}")
                if props.get('nutrition'):
                    content_parts.append(f"Nutrition: {props['nutrition']}")
                if props.get('storage'):
                    content_parts.append(f"Storage: {props['storage']}")
            
            entity_kv = EntityKeyValue(
                entity_name=entity_name,
                index_keys=[entity_name],
                value_content='\n'.join(content_parts),
                entity_type="Ingredient",
                metadata={
                    "node_id": entity_id,
                    "properties": getattr(ingredient, 'properties', {})
                }
            )
            
            self.entity_kv_store[entity_id] = entity_kv
            self.key_to_entities[entity_name].append(entity_id)
        
        # Process cooking-step entities
        for step in cooking_steps:
            entity_id = step.node_id
            entity_name = f"Step_{entity_id}"
            
            content_parts = [f"Cooking step: {entity_name}"]
            
            if hasattr(step, 'properties'):
                props = step.properties
                if props.get('description'):
                    content_parts.append(f"Description: {props['description']}")
                if props.get('order'):
                    content_parts.append(f"Order: {props['order']}")
                if props.get('technique'):
                    content_parts.append(f"Technique: {props['technique']}")
                if props.get('time'):
                    content_parts.append(f"Time: {props['time']}")
            
            entity_kv = EntityKeyValue(
                entity_name=entity_name,
                index_keys=[entity_name],
                value_content='\n'.join(content_parts),
                entity_type="CookingStep", 
                metadata={
                    "node_id": entity_id,
                    "properties": getattr(step, 'properties', {})
                }
            )
            
            self.entity_kv_store[entity_id] = entity_kv
            self.key_to_entities[entity_name].append(entity_id)
        
        logger.info(f"Entity key-value creation complete: {len(self.entity_kv_store)} entities")
        return self.entity_kv_store
    
    def create_relation_key_values(self, relationships: List[Tuple[str, str, str]]) -> Dict[str, RelationKeyValue]:
        """
        Create key-value records for graph relations.

        Relations may contain multiple index keys and can be LLM-enhanced.
        """
        logger.info("Starting relation key-value creation...")
        
        for i, (source_id, relation_type, target_id) in enumerate(relationships):
            relation_id = f"rel_{i}_{source_id}_{target_id}"
            
            # Resolve source/target entity info
            source_entity = self.entity_kv_store.get(source_id)
            target_entity = self.entity_kv_store.get(target_id)
            
            if not source_entity or not target_entity:
                continue
            
            # 
            content_parts = [
                f"Relation type: {relation_type}",
                f"Source entity: {source_entity.entity_name} ({source_entity.entity_type})",
                f"Target entity: {target_entity.entity_name} ({target_entity.entity_type})"
            ]
            
            # ()
            index_keys = self._generate_relation_index_keys(
                source_entity, target_entity, relation_type
            )
            
            # 
            relation_kv = RelationKeyValue(
                relation_id=relation_id,
                index_keys=index_keys,
                value_content='\n'.join(content_parts),
                relation_type=relation_type,
                source_entity=source_id,
                target_entity=target_id,
                metadata={
                    "source_name": source_entity.entity_name,
                    "target_name": target_entity.entity_name,
                    "created_from_graph": True
                }
            )
            
            self.relation_kv_store[relation_id] = relation_kv
            
            # 
            for key in index_keys:
                self.key_to_relations[key].append(relation_id)
        
        logger.info(f"Relation key-value creation complete: {len(self.relation_kv_store)} relations")
        return self.relation_kv_store
    
    def _generate_relation_index_keys(self, source_entity: EntityKeyValue, 
                                    target_entity: EntityKeyValue, 
                                    relation_type: str) -> List[str]:
        """
        ,
        """
        keys = [relation_type]  # 
        
        # 
        if relation_type == "REQUIRES":
            keys.extend([
                "ingredients",
                "recipe ingredients",
                f"{source_entity.entity_name} ingredients",
                target_entity.entity_name
            ])
        elif relation_type in ["CONTAINS_STEP", "HAS_STEP"]:
            keys.extend([
                "steps",
                "cooking steps",
                f"{source_entity.entity_name} steps",
                "instructions"
            ])
        elif relation_type == "BELONGS_TO_CATEGORY":
            keys.extend([
                "category",
                "dish category",
                target_entity.entity_name
            ])
        
        # LLM()
        if getattr(self.config, 'enable_llm_relation_keys', False):
            enhanced_keys = self._llm_enhance_relation_keys(source_entity, target_entity, relation_type)
            keys.extend(enhanced_keys)
        
        # 
        return list(set(keys))
    
    def _llm_enhance_relation_keys(self, source_entity: EntityKeyValue, 
                                 target_entity: EntityKeyValue, 
                                 relation_type: str) -> List[str]:
        """
        LLM,
        """
        prompt = f"""
        Analyze the relationship below and generate 3-5 topic keywords for retrieval.

        Source: {source_entity.entity_name} ({source_entity.entity_type})
        Target: {target_entity.entity_name} ({target_entity.entity_type})
        Relation: {relation_type}

        Return JSON: {{\"keywords\": [\"keyword1\", \"keyword2\", \"keyword3\"]}}
        """
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=200
            )
            
            result = json.loads(response.choices[0].message.content.strip())
            return result.get("keywords", [])
            
        except Exception as e:
            logger.error(f"LLM relation-key enhancement failed: {e}")
            return []
    
    def deduplicate_entities_and_relations(self):
        """
        ,
        """
        logger.info("Starting entity/relation deduplication...")
        
        # :
        name_to_entities = defaultdict(list)
        for entity_id, entity_kv in self.entity_kv_store.items():
            name_to_entities[entity_kv.entity_name].append(entity_id)
        
        # 
        entities_to_remove = []
        for name, entity_ids in name_to_entities.items():
            if len(entity_ids) > 1:
                # ,
                primary_id = entity_ids[0]
                primary_entity = self.entity_kv_store[primary_id]
                
                for entity_id in entity_ids[1:]:
                    duplicate_entity = self.entity_kv_store[entity_id]
                    # 
                    primary_entity.value_content += f"\n\nAdditional info: {duplicate_entity.value_content}"
                    # 
                    entities_to_remove.append(entity_id)
        
        # 
        for entity_id in entities_to_remove:
            del self.entity_kv_store[entity_id]
        
        # :--
        relation_signature_to_ids = defaultdict(list)
        for relation_id, relation_kv in self.relation_kv_store.items():
            signature = f"{relation_kv.source_entity}_{relation_kv.target_entity}_{relation_kv.relation_type}"
            relation_signature_to_ids[signature].append(relation_id)
        
        # 
        relations_to_remove = []
        for signature, relation_ids in relation_signature_to_ids.items():
            if len(relation_ids) > 1:
                # ,
                for relation_id in relation_ids[1:]:
                    relations_to_remove.append(relation_id)
        
        # 
        for relation_id in relations_to_remove:
            del self.relation_kv_store[relation_id]
        
        # 
        self._rebuild_key_mappings()
        
        logger.info(
            f"Deduplication complete - removed {len(entities_to_remove)} duplicate entities, "
            f"{len(relations_to_remove)} duplicate relations"
        )
    
    def _rebuild_key_mappings(self):
        """/"""
        self.key_to_entities.clear()
        self.key_to_relations.clear()
        
        # 
        for entity_id, entity_kv in self.entity_kv_store.items():
            for key in entity_kv.index_keys:
                self.key_to_entities[key].append(entity_id)
        
        # 
        for relation_id, relation_kv in self.relation_kv_store.items():
            for key in relation_kv.index_keys:
                self.key_to_relations[key].append(relation_id)
    
    def get_entities_by_key(self, key: str) -> List[EntityKeyValue]:
        """"""
        entity_ids = self.key_to_entities.get(key, [])
        return [self.entity_kv_store[eid] for eid in entity_ids if eid in self.entity_kv_store]
    
    def get_relations_by_key(self, key: str) -> List[RelationKeyValue]:
        """"""
        relation_ids = self.key_to_relations.get(key, [])
        return [self.relation_kv_store[rid] for rid in relation_ids if rid in self.relation_kv_store]
    

    
    def get_statistics(self) -> Dict[str, Any]:
        """"""
        return {
            "total_entities": len(self.entity_kv_store),
            "total_relations": len(self.relation_kv_store),
            "total_entity_keys": sum(len(kv.index_keys) for kv in self.entity_kv_store.values()),
            "total_relation_keys": sum(len(kv.index_keys) for kv in self.relation_kv_store.values()),
            "entity_types": {
                "Recipe": len([kv for kv in self.entity_kv_store.values() if kv.entity_type == "Recipe"]),
                "Ingredient": len([kv for kv in self.entity_kv_store.values() if kv.entity_type == "Ingredient"]),
                "CookingStep": len([kv for kv in self.entity_kv_store.values() if kv.entity_type == "CookingStep"])
            }
        } 
