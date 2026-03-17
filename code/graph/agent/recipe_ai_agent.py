#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepSeek-based recipe parsing AI Agent
"""

import os
import json
import re
import time
from openai import OpenAI
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import pandas as pd
import csv
from datetime import datetime

@dataclass
class IngredientInfo:
    """"""
    name: str
    amount: str = ""
    unit: str = ""
    category: str = ""
    is_main: bool = True  # 
    
@dataclass
class CookingStep:
    """"""
    step_number: int
    description: str
    methods: List[str]  # 
    tools: List[str]    # 
    time_estimate: str = ""  # 
    
@dataclass
class RecipeInfo:
    """"""
    name: str = ""
    difficulty: int = 0  # 0 = unknown / not provided
    category: str = ""
    cuisine_type: str = ""
    prep_time: str = ""
    cook_time: str = ""
    servings: str = ""
    ingredients: List[IngredientInfo] = None
    steps: List[CookingStep] = None
    tags: List[str] = None
    nutrition_info: Dict = None
    
    def __post_init__(self):
        if self.ingredients is None:
            self.ingredients = []
        if self.steps is None:
            self.steps = []
        if self.tags is None:
            self.tags = []
        if self.nutrition_info is None:
            self.nutrition_info = {}

class DeepseekRecipeAgent:
    """DeepSeek-based recipe parsing agent (English recipes)."""
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        heuristics_path: Optional[str] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # Directory name -> English category (faiss normalized folders)
        self.directory_category_mapping = {
            "APPETIZERS": "Appetizers",
            "BREAKFAST": "Breakfast",
            "DESSERTS": "Desserts",
            "DRINKS": "Drinks",
            "ENTREES": "Entrees",
            "SIDES": "Sides",
            "SAUCES": "Sauces",
            "SNACKS": "Snacks",
        }
        
        # Exclude directories
        self.excluded_directories = [
            "template",
            ".github",
            "tips",
            "starsystem",
            ".ipynb_checkpoints",
            "COOKWARE",
            "cookware",
            "images",
        ]
        
        # Ingredient categories (English heuristics)
        self.ingredient_categories = {
            "produce": [
                "onion", "garlic", "tomato", "pepper", "bell pepper", "jalapeno", "chili",
                "cilantro", "parsley", "basil", "thyme", "rosemary", "oregano", "mint", "dill",
                "lettuce", "spinach", "kale", "cabbage", "carrot", "celery", "potato",
                "sweet potato", "yam", "ginger", "scallion", "green onion", "leek",
                "mushroom", "zucchini", "squash", "eggplant", "cucumber", "avocado",
                "lime", "lemon", "orange", "apple", "pineapple", "banana", "grape",
                "strawberry", "blueberry", "raspberry", "blackberry", "peach", "pear",
                "corn", "broccoli", "cauliflower", "brussels sprouts", "asparagus",
                "peas", "green beans", "chive"
            ],
            "protein": [
                "chicken", "beef", "pork", "turkey", "lamb", "fish", "salmon", "tuna",
                "shrimp", "crab", "lobster", "bacon", "ham", "sausage", "egg", "tofu",
                "tempeh", "beans", "lentil", "chickpea", "black beans", "kidney beans",
                "white beans", "chickpeas"
            ],
            "dairy": [
                "milk", "cheese", "butter", "cream", "yogurt", "sour cream",
                "cream cheese", "heavy cream", "half and half", "parmesan", "cheddar",
                "mozzarella", "ricotta", "feta", "ghee"
            ],
            "starch": [
                "rice", "pasta", "noodle", "flour", "bread", "tortilla", "bun", "dough",
                "oats", "barley", "quinoa", "cornmeal", "couscous", "breadcrumb",
                "crackers", "bagel", "pancake mix"
            ],
            "seasoning": [
                "salt", "pepper", "soy sauce", "vinegar", "oil", "sugar", "spice",
                "paprika", "cumin", "chili powder", "garlic powder", "onion powder",
                "curry", "turmeric", "cinnamon", "nutmeg", "clove", "cloves", "bay leaf",
                "bay leaves", "mustard", "ketchup", "mayo", "mayonnaise", "hot sauce",
                "sriracha", "worcestershire", "fish sauce", "sesame oil", "olive oil",
                "lemon juice", "lime juice", "honey", "molasses", "brown sugar",
                "maple syrup"
            ],
        }
        
        # Cooking methods (English)
        self.cooking_methods = [
            "chop", "slice", "dice", "mince", "peel", "grate", "mash",
            "whisk", "beat", "fold", "toss", "mix", "stir",
            "stir-fry", "stir fry", "saute", "sear", "brown",
            "boil", "simmer", "poach", "blanch", "steam",
            "fry", "deep-fry", "deep fry", "shallow fry",
            "bake", "roast", "grill", "broil", "smoke", "braise", "stew",
            "reduce", "caramelize", "deglaze", "marinate", "soak",
            "preheat", "chill", "freeze", "melt", "combine"
        ]
        
        # Cooking tools (English)
        self.cooking_tools = [
            "skillet", "frying pan", "pan", "saucepan", "pot", "stockpot", "dutch oven",
            "oven", "stovetop", "grill", "smoker", "slow cooker", "pressure cooker",
            "instant pot", "air fryer", "microwave", "blender", "food processor", "mixer",
            "whisk", "spatula", "tongs", "ladle", "cutting board", "knife", "chef knife",
            "paring knife", "baking sheet", "sheet pan", "roasting pan", "casserole dish",
            "baking dish", "bowl", "mixing bowl", "measuring cup", "measuring cups",
            "measuring spoon", "measuring spoons", "grater", "peeler", "strainer",
            "colander", "sieve", "rolling pin"
        ]

        # Optional: load dataset-specific heuristics
        if heuristics_path:
            self._load_heuristics(heuristics_path)

    def _normalize_for_match(self, text: str) -> str:
        if not text:
            return ""
        text = text.lower()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return " ".join(text.split())

    def _merge_list(self, base: List[str], extra: List[str]) -> List[str]:
        seen = set(base)
        for item in extra or []:
            if not item:
                continue
            if item not in seen:
                base.append(item)
                seen.add(item)
        return base

    def _load_heuristics(self, heuristics_path: str) -> None:
        """Load dataset-specific heuristics from JSON (if provided)."""
        try:
            if not os.path.exists(heuristics_path):
                print(f"⚠️ Heuristics file not found: {heuristics_path}")
                return
            with open(heuristics_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Merge ingredient categories
            ing_cats = data.get("ingredient_categories", {})
            if isinstance(ing_cats, dict):
                for cat, items in ing_cats.items():
                    if not isinstance(items, list):
                        continue
                    if cat in self.ingredient_categories:
                        self.ingredient_categories[cat] = self._merge_list(
                            self.ingredient_categories[cat], items
                        )
                    else:
                        self.ingredient_categories[cat] = items

            # Merge methods/tools
            methods = data.get("cooking_methods", [])
            if isinstance(methods, list):
                self.cooking_methods = self._merge_list(self.cooking_methods, methods)

            tools = data.get("cooking_tools", [])
            if isinstance(tools, list):
                self.cooking_tools = self._merge_list(self.cooking_tools, tools)

            print(f"✅ Loaded heuristics: {heuristics_path}")
        except Exception as e:
            print(f"⚠️ Failed to load heuristics from {heuristics_path}: {e}")

    def _find_keywords(self, text: str, keywords: List[str]) -> List[str]:
        if not text:
            return []
        norm_text = f" {self._normalize_for_match(text)} "
        hits = []
        seen = set()
        for kw in keywords:
            kw_norm = self._normalize_for_match(kw)
            if not kw_norm:
                continue
            if f" {kw_norm} " in norm_text and kw not in seen:
                seen.add(kw)
                hits.append(kw)
        return hits

    def _infer_ingredient_category(self, ingredient_name: str) -> str:
        name = (ingredient_name or "").lower()
        for category, keywords in self.ingredient_categories.items():
            for kw in keywords:
                if kw in name:
                    return category
        return "other"

    def _infer_methods_from_text(self, text: str) -> List[str]:
        return self._find_keywords(text, self.cooking_methods)

    def _infer_tools_from_text(self, text: str) -> List[str]:
        return self._find_keywords(text, self.cooking_tools)
    
    def call_llm_api(self, messages: List[Dict], max_retries: int = 3) -> str:
        """Call DeepSeek API (OpenAI-compatible)."""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.3,
                    max_tokens=2048,
                    stream=False
                )
                
                return response.choices[0].message.content
                    
            except Exception as e:
                print(f"API ( {attempt + 1}): {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 
                    
        raise Exception("LLM API call failed")
    
    def infer_category_from_path(self, file_path: str) -> str:
        """"""
        path_parts = file_path.replace('\\', '/').split('/')
        
        for part in path_parts:
            key = part.upper()
            if key in self.directory_category_mapping:
                return self.directory_category_mapping[key]
        
        return ""  # ,

    def _safe_json_load(self, text: str) -> dict:
        """Best-effort JSON loader for model outputs."""
        import json
        import re

        if text is None:
            raise json.JSONDecodeError("Empty response", "", 0)

        cleaned = text.strip()
        if cleaned.startswith("```"):
            # remove code fences
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)
            cleaned = cleaned.strip()

        # Extract the first JSON object if extra text exists
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start:end + 1]

        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

        return json.loads(cleaned)
    
    def extract_recipe_info(self, markdown_content: str, file_path: str = "") -> RecipeInfo:
        """AI"""
        
        # 
        inferred_category = self.infer_category_from_path(file_path)
        
        # Build prompt for English recipes
        category_hint = f" (category inferred from path: {inferred_category})" if inferred_category else ""
        
        prompt = f"""
Analyze the following standardized English recipe Markdown and return structured JSON only.

File path: {file_path}{category_hint}
Recipe content:
{markdown_content}

## Document structure
The recipe follows a fixed format with these headings:
- # Dish Name
- ## Description (optional)
- ## Ingredients (bullet list)
- ## Instructions (numbered list)
- ## Notes (optional)

## Extraction rules
1. Name: from the H1 title.
2. Category: use the inferred category from the file path if provided; otherwise infer or leave empty.
3. Difficulty: not available in this dataset, always return 0.
4. Ingredients: parse list items from Ingredients. If amount/unit is unclear, leave them empty.
5. Steps: parse numbered steps from Instructions.
6. Tags: concise keywords from Notes (tips, tricks).
7. Keep JSON valid. No markdown, no extra text.

Return JSON in this schema:
{{
  "name": "Dish name",
  "difficulty": 0,
  "category": "{inferred_category if inferred_category else 'Appetizers/Breakfast/Desserts/Drinks/Entrees/Sides/Sauces/Snacks (comma-separated for multi-category)'}",
  "cuisine_type": "Cuisine type if known, else empty",
  "prep_time": "Prep time if known, else empty",
  "cook_time": "Cook time if known, else empty",
  "servings": "Servings if known, else empty",
  "ingredients": [
    {{
      "name": "ingredient name",
      "amount": "amount as string",
      "unit": "unit",
      "category": "produce/protein/dairy/starch/seasoning/other",
      "is_main": true/false
    }}
  ],
  "steps": [
    {{
      "step_number": 1,
      "description": "step text",
      "methods": ["cook methods used"],
      "tools": ["tools used"],
      "time_estimate": "time mentioned in step if any"
    }}
  ],
  "tags": ["short tags from notes"],
  "nutrition_info": {{
    "calories": "",
    "protein": "",
    "carbs": "",
    "fat": ""
  }}
}}
"""

        messages = [
            {"role": "system", "content": "You are a precise recipe analysis assistant. Output strict JSON only."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self.call_llm_api(messages)

            # Parse JSON safely (strip fences, fix trailing commas)
            recipe_data = self._safe_json_load(response)
            
            # RecipeInfo
            try:
                difficulty_val = int(recipe_data.get("difficulty", 0))
            except Exception:
                difficulty_val = 0
            recipe_info = RecipeInfo(
                name=recipe_data.get("name", ""),
                difficulty=difficulty_val,
                category=recipe_data.get("category", ""),
                cuisine_type=recipe_data.get("cuisine_type", ""),
                prep_time=recipe_data.get("prep_time", ""),
                cook_time=recipe_data.get("cook_time", ""),
                servings=recipe_data.get("servings", ""),
                nutrition_info=recipe_data.get("nutrition_info", {})
            )
            
            # 
            for ing_data in recipe_data.get("ingredients", []):
                ing_name = ing_data.get("name", "")
                ing_category = ing_data.get("category", "")
                if not ing_category:
                    ing_category = self._infer_ingredient_category(ing_name)
                ingredient = IngredientInfo(
                    name=ing_name,
                    amount=ing_data.get("amount", ""),
                    unit=ing_data.get("unit", ""),
                    category=ing_category,
                    is_main=ing_data.get("is_main", True)
                )
                recipe_info.ingredients.append(ingredient)
            
            # 
            for step_data in recipe_data.get("steps", []):
                description = step_data.get("description", "")
                methods = step_data.get("methods", []) or []
                tools = step_data.get("tools", []) or []
                if not methods:
                    methods = self._infer_methods_from_text(description)
                if not tools:
                    tools = self._infer_tools_from_text(description)
                step = CookingStep(
                    step_number=step_data.get("step_number", 0),
                    description=description,
                    methods=methods,
                    tools=tools,
                    time_estimate=step_data.get("time_estimate", "")
                )
                recipe_info.steps.append(step)
            
            # 
            recipe_info.tags = recipe_data.get("tags", [])
            
            return recipe_info
            
        except json.JSONDecodeError as e:
            print(f"JSON: {e}")
            print(f": {response}")
            return self._fallback_parse(markdown_content, file_path)
        except Exception as e:
            print(f"AI: {e}")
            return self._fallback_parse(markdown_content, file_path)
    
    def _fallback_parse(self, content: str, file_path: str = "") -> RecipeInfo:
        """Fallback parser for standardized English recipes."""
        lines = content.strip().split('\n')
        
        # Extract name
        name = ""
        for line in lines:
            if line.startswith('# '):
                name = line[2:].strip()
                break
        
        # Default difficulty (no explicit rating in English files)
        difficulty = 0
        
        # Infer category from path if possible
        category = self.infer_category_from_path(file_path) or "Other"
        
        # Parse ingredients and steps from headings
        ingredients: List[IngredientInfo] = []
        steps: List[CookingStep] = []
        in_ingredients = False
        in_instructions = False
        step_num = 0
        
        for line in lines:
            if line.strip().lower() == "## ingredients":
                in_ingredients = True
                in_instructions = False
                continue
            if line.strip().lower() == "## instructions":
                in_instructions = True
                in_ingredients = False
                continue
            if line.startswith("## "):
                in_ingredients = False
                in_instructions = False
            
            if in_ingredients:
                item = line.strip()
                if not item:
                    continue
                item = re.sub(r"^[-*+]\s+", "", item)
                ingredients.append(IngredientInfo(
                    name=item,
                    category=self._infer_ingredient_category(item)
                ))
            elif in_instructions:
                item = line.strip()
                if not item:
                    continue
                m = re.match(r"^\d+\.\s+(.*)$", item)
                if m:
                    item = m.group(1).strip()
                step_num += 1
                steps.append(CookingStep(
                    step_number=step_num,
                    description=item,
                    methods=self._infer_methods_from_text(item),
                    tools=self._infer_tools_from_text(item)
                ))
        
        return RecipeInfo(
            name=name or "Unknown Recipe",
            difficulty=difficulty,
            category=category,
            ingredients=ingredients,
            steps=steps
        )

class RecipeKnowledgeGraphBuilder:
    """ - """
    
    def __init__(self, ai_agent: DeepseekRecipeAgent, output_dir: str = "./ai_output", batch_size: int = 20):
        self.ai_agent = ai_agent
        self.concepts = []
        self.relationships = []
        self.concept_id_counter = 201000000
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.progress_file = os.path.join(output_dir, "progress.json")
        self.processed_files = set()
        self.current_batch = 0
        
        # 
        os.makedirs(output_dir, exist_ok=True)
        
        # 
        self._init_predefined_concepts()
        self._init_relationship_mappings()
    
    def _init_relationship_mappings(self):
        """"""
        self.relationship_type_mapping = {
            "requires": "REQUIRES",
            "contains_step": "CONTAINS_STEP",
            "belongs_to_category": "BELONGS_TO_CATEGORY"
        }
    
    def _init_predefined_concepts(self):
        """"""
        self.predefined_concepts = [
            # Root concept
            {
                "concept_id": "100000000",
                "concept_type": "Root",
                "name": "Culinary Concepts",
                "fsn": "Culinary Concepts (Root)",
                "preferred_term": "Culinary Concepts",
            },
            # Top-level concepts
            {
                "concept_id": "200000000",
                "concept_type": "Recipe",
                "name": "Recipe",
                "fsn": "Recipe (Concept)",
                "preferred_term": "Recipe",
            },
            {
                "concept_id": "300000000",
                "concept_type": "Ingredient",
                "name": "Ingredient",
                "fsn": "Ingredient (Concept)",
                "preferred_term": "Ingredient",
            },
            {
                "concept_id": "400000000",
                "concept_type": "CookingMethod",
                "name": "Cooking Method",
                "fsn": "Cooking Method (Concept)",
                "preferred_term": "Cooking Method",
            },
            {
                "concept_id": "500000000",
                "concept_type": "CookingTool",
                "name": "Cooking Tool",
                "fsn": "Cooking Tool (Concept)",
                "preferred_term": "Cooking Tool",
            },
            # Recipe categories (use Category label for GraphRAG)
            {
                "concept_id": "710000000",
                "concept_type": "Category",
                "name": "Appetizers",
                "fsn": "Appetizers (Recipe Category)",
                "preferred_term": "Appetizers",
            },
            {
                "concept_id": "720000000",
                "concept_type": "Category",
                "name": "Breakfast",
                "fsn": "Breakfast (Recipe Category)",
                "preferred_term": "Breakfast",
            },
            {
                "concept_id": "730000000",
                "concept_type": "Category",
                "name": "Desserts",
                "fsn": "Desserts (Recipe Category)",
                "preferred_term": "Desserts",
            },
            {
                "concept_id": "740000000",
                "concept_type": "Category",
                "name": "Drinks",
                "fsn": "Drinks (Recipe Category)",
                "preferred_term": "Drinks",
            },
            {
                "concept_id": "750000000",
                "concept_type": "Category",
                "name": "Entrees",
                "fsn": "Entrees (Recipe Category)",
                "preferred_term": "Entrees",
            },
            {
                "concept_id": "760000000",
                "concept_type": "Category",
                "name": "Sides",
                "fsn": "Sides (Recipe Category)",
                "preferred_term": "Sides",
            },
            {
                "concept_id": "770000000",
                "concept_type": "Category",
                "name": "Sauces",
                "fsn": "Sauces (Recipe Category)",
                "preferred_term": "Sauces",
            },
            {
                "concept_id": "780000000",
                "concept_type": "Category",
                "name": "Snacks",
                "fsn": "Snacks (Recipe Category)",
                "preferred_term": "Snacks",
            },
        ]
    
    def save_progress(self, current_file: str = None, total_files: int = 0, processed_count: int = 0):
        """"""
        progress_data = {
            "processed_files": list(self.processed_files),
            "current_file": current_file,
            "total_files": total_files,
            "processed_count": processed_count,
            "current_batch": self.current_batch,
            "concept_id_counter": self.concept_id_counter,
            "timestamp": datetime.now().isoformat(),
            "concepts_count": len(self.concepts),
            "relationships_count": len(self.relationships)
        }
        
        with open(self.progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)
    
    def load_progress(self) -> Dict:
        """"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    progress_data = json.load(f)
                
                self.processed_files = set(progress_data.get("processed_files", []))
                self.current_batch = progress_data.get("current_batch", 0)
                self.concept_id_counter = progress_data.get("concept_id_counter", 201000000)
                
                return progress_data
            except Exception as e:
                print(f":  - {str(e)}")
                return {}
        return {}
    
    def save_batch_data(self, batch_num: int = None):
        """"""
        if batch_num is None:
            batch_num = self.current_batch
            
        batch_output_dir = os.path.join(self.output_dir, f"batch_{batch_num:03d}")
        os.makedirs(batch_output_dir, exist_ok=True)
        
        # 
        if self.concepts:
            concepts_df = pd.DataFrame(self.concepts)
            concepts_file = os.path.join(batch_output_dir, "concepts.csv")
            concepts_df.to_csv(concepts_file, index=False, encoding='utf-8')
        
        # 
        if self.relationships:
            relationships_df = pd.DataFrame(self.relationships)
            relationships_file = os.path.join(batch_output_dir, "relationships.csv")
            relationships_df.to_csv(relationships_file, index=False, encoding='utf-8')
        
        print(f" {batch_num} ")
        
        return batch_output_dir
    
    def merge_all_batches(self):
        """"""
        print("...")
        
        all_concepts = []
        all_relationships = []
        
        # 
        batch_dirs = [d for d in os.listdir(self.output_dir) 
                     if d.startswith("batch_") and os.path.isdir(os.path.join(self.output_dir, d))]
        batch_dirs.sort()
        
        for batch_dir in batch_dirs:
            batch_path = os.path.join(self.output_dir, batch_dir)
            
            # 
            concepts_file = os.path.join(batch_path, "concepts.csv")
            if os.path.exists(concepts_file):
                batch_concepts = pd.read_csv(concepts_file)
                all_concepts.append(batch_concepts)
            
            # 
            relationships_file = os.path.join(batch_path, "relationships.csv")
            if os.path.exists(relationships_file):
                batch_relationships = pd.read_csv(relationships_file)
                all_relationships.append(batch_relationships)
        
        # 
        if all_concepts:
            final_concepts = pd.concat(all_concepts, ignore_index=True)
            if "concept_id" in final_concepts.columns:
                final_concepts = final_concepts.drop_duplicates(subset=["concept_id"], keep="first")
            final_concepts.to_csv(os.path.join(self.output_dir, "concepts.csv"), 
                                index=False, encoding='utf-8')
            print(f": {len(final_concepts)} ")
        
        if all_relationships:
            final_relationships = pd.concat(all_relationships, ignore_index=True)
            if "relationship_id" in final_relationships.columns:
                final_relationships = final_relationships.drop_duplicates(subset=["relationship_id"], keep="first")
            final_relationships.to_csv(os.path.join(self.output_dir, "relationships.csv"), 
                                     index=False, encoding='utf-8')
            print(f": {len(final_relationships)} ")
        
        return len(final_concepts) if all_concepts else 0, len(final_relationships) if all_relationships else 0
    
    def generate_concept_id(self) -> str:
        """ID"""
        self.concept_id_counter += 1
        return str(self.concept_id_counter)
    
    def process_recipe(self, markdown_content: str, file_path: str) -> Dict:
        """"""
        # 
        
        # AI
        recipe_info = self.ai_agent.extract_recipe_info(markdown_content, file_path)
        
        # ID
        recipe_id = self.generate_concept_id()
        
        # 
        recipe_concept = {
            "concept_id": recipe_id,
            "concept_type": "Recipe",
            "name": recipe_info.name,
            "fsn": f"{recipe_info.name} (Recipe)",
            "preferred_term": recipe_info.name,
            "synonyms": self._generate_recipe_synonyms(recipe_info.name, recipe_info.category),
            "category": recipe_info.category,
            "difficulty": recipe_info.difficulty if recipe_info.difficulty > 0 else "",
            "cuisine_type": recipe_info.cuisine_type,
            "prep_time": recipe_info.prep_time,
            "cook_time": recipe_info.cook_time,
            "servings": recipe_info.servings,
            "tags": ",".join(recipe_info.tags),
            "file_path": file_path
        }
        
        self.concepts.append(recipe_concept)
        
        # 
        for ingredient in recipe_info.ingredients:
            ing_id = self.generate_concept_id()
            ing_concept = {
                "concept_id": ing_id,
                "concept_type": "Ingredient",
                "name": ingredient.name,
                "fsn": f"{ingredient.name} (Ingredient)",
                "preferred_term": ingredient.name,
                "synonyms": self._generate_ingredient_synonyms(ingredient.name),
                "category": ingredient.category,
                "amount": ingredient.amount,
                "unit": ingredient.unit,
                "is_main": ingredient.is_main
            }
            self.concepts.append(ing_concept)
            
            # :
            self.relationships.append({
                "relationship_id": f"R_{len(self.relationships) + 1:06d}",
                "source_id": recipe_id,
                "target_id": ing_id,
                "relationship_type": self.relationship_type_mapping["requires"],
                "amount": ingredient.amount,
                "unit": ingredient.unit
            })
        
        # 
        for step in recipe_info.steps:
            step_id = self.generate_concept_id()
            step_concept = {
                "concept_id": step_id,
                "concept_type": "CookingStep",
                "name": f"Step {step.step_number}",
                "fsn": f"Step {step.step_number} (Cooking Step)",
                "preferred_term": f"Step {step.step_number}",
                "description": step.description,
                "step_number": step.step_number,
                "methods": ",".join(step.methods),
                "tools": ",".join(step.tools),
                "time_estimate": step.time_estimate
            }
            self.concepts.append(step_concept)
            
            # :
            self.relationships.append({
                "relationship_id": f"R_{len(self.relationships) + 1:06d}",
                "source_id": recipe_id,
                "target_id": step_id,
                "relationship_type": self.relationship_type_mapping["contains_step"],
                "step_order": step.step_number
            })
        
        # Add category relations (English categories)
        category_mapping = {
            "Appetizers": "710000000",
            "Breakfast": "720000000",
            "Desserts": "730000000",
            "Drinks": "740000000",
            "Entrees": "750000000",
            "Sides": "760000000",
            "Sauces": "770000000",
            "Snacks": "780000000",
        }
        
        # ()
        categories = [cat.strip() for cat in recipe_info.category.split(',') if cat.strip()]
        category_lookup = {k.lower(): v for k, v in category_mapping.items()}
        
        for category in categories:
            cat_id = category_lookup.get(category.lower())
            if cat_id:
                self.relationships.append({
                    "relationship_id": f"R_{len(self.relationships) + 1:06d}",
                    "source_id": recipe_id,
                    "target_id": cat_id,
                    "relationship_type": self.relationship_type_mapping["belongs_to_category"]
                })
        
        # Difficulty is not present in the English dataset; skip difficulty relations.
        
        return recipe_concept
    
    def _generate_recipe_synonyms(self, name: str, category: str) -> List[str]:
        """Generate simple English synonyms for recipe names."""
        synonyms = set()
        base = (name or "").strip()
        if not base:
            return []

        lower = base.lower()
        if lower != base:
            synonyms.add(lower)

        if "&" in base:
            synonyms.add(base.replace("&", "and"))
            synonyms.add(base.replace("&", "and").lower())
        if " and " in lower:
            synonyms.add(lower.replace(" and ", " & "))

        no_punct = re.sub(r"[^\w\s-]", "", lower).strip()
        if no_punct and no_punct != lower:
            synonyms.add(no_punct)

        unique_synonyms = [s for s in synonyms if s]
        return self._categorize_synonyms_by_language(unique_synonyms)
    
    def _categorize_synonyms_by_language(self, synonyms: List[str]) -> List[dict]:
        """"""
        categorized = []
        
        for synonym in synonyms:
            # 
            if self._is_english(synonym):
                categorized.append({
                    "term": synonym,
                    "language": "en",
                    "language_code": "en-US"
                })
            elif self._is_chinese(synonym):
                categorized.append({
                    "term": synonym, 
                    "language": "zh",
                    "language_code": "zh-CN"
                })
            else:
                # Default to English
                categorized.append({
                    "term": synonym,
                    "language": "en", 
                    "language_code": "en-US"
                })
        
        return categorized
    
    def _is_english(self, text: str) -> bool:
        """"""
        import re
        # 
        english_chars = re.findall(r'[a-zA-Z\s\-]', text)
        return len(english_chars) / len(text) > 0.7 if text else False
    
    def _is_chinese(self, text: str) -> bool:
        """"""
        import re
        # 
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        return len(chinese_chars) > 0
    
    def _format_synonyms_for_neo4j(self, synonyms) -> str:
        """Neo4j"""
        import pandas as pd
        import json
        import numpy as np

        # Handle None/NaN/empty safely (avoid ambiguous truth values)
        if synonyms is None:
            return ""
        if isinstance(synonyms, float) and pd.isna(synonyms):
            return ""
        if isinstance(synonyms, (np.ndarray, pd.Series)):
            if synonyms.size == 0:
                return ""
        if isinstance(synonyms, (list, tuple)) and len(synonyms) == 0:
            return ""

        # ,JSON
        if isinstance(synonyms, str):
            if synonyms.strip() == "[]" or synonyms.strip() == "":
                return ""
            try:
                synonyms = json.loads(synonyms)
            except (json.JSONDecodeError, ValueError):
                # JSON,
                return synonyms.strip()

        # ,
        if not isinstance(synonyms, (list, tuple)):
            return ""

        formatted_terms = []
        for synonym_data in synonyms:
            if isinstance(synonym_data, dict):
                # :
                term = synonym_data.get('term', '')
                lang = synonym_data.get('language', 'zh')
                if term:
                    formatted_terms.append(f"{term}({lang})")
            else:
                # :
                if synonym_data and str(synonym_data).strip():
                    formatted_terms.append(str(synonym_data).strip())

        return "|".join(formatted_terms)
    
    def _generate_ingredient_synonyms(self, name: str) -> List[str]:
        """Generate simple English synonyms for ingredient names."""
        base = (name or "").strip()
        if not base:
            return []
        synonyms = set()
        lower = base.lower()
        if lower != base:
            synonyms.add(lower)
        no_punct = re.sub(r"[^\w\s-]", "", lower).strip()
        if no_punct and no_punct != lower:
            synonyms.add(no_punct)
        return self._categorize_synonyms_by_language(list(synonyms))
    
    def batch_process_recipes(self, recipe_dir: str, resume: bool = True) -> Tuple[int, int]:
        """ - """
        import glob
        
        # 
        progress_data = {}
        if resume:
            progress_data = self.load_progress()
            if progress_data:
                processed_count = progress_data.get("processed_count", 0)
                print(f",: {processed_count} ")
                
                confirm = input("\n? (Y/n): ").strip().lower()
                if confirm == 'n':
                    print("...")
                    self.processed_files.clear()
                    self.current_batch = 0
                    self.concept_id_counter = 201000000
                    # 
                    if os.path.exists(self.progress_file):
                        os.remove(self.progress_file)
                else:
                    print("...")
        
        # dishes
        dishes_dir = os.path.join(recipe_dir, "dishes")
        if not os.path.exists(dishes_dir):
            # dishes,()
            dishes_dir = recipe_dir
            print(f"dishes,: {recipe_dir}")
        else:
            print(f": {dishes_dir}")
        
        recipe_files = glob.glob(os.path.join(dishes_dir, "**/*.md"), recursive=True)
        
        # 
        filtered_files = []
        for recipe_file in recipe_files:
            relative_path = os.path.relpath(recipe_file, recipe_dir)
            path_parts = relative_path.replace('\\', '/').split('/')
            
            # 
            if any(excluded in path_parts for excluded in self.ai_agent.excluded_directories):
                continue
                
            filtered_files.append(recipe_file)
        
        recipe_files = filtered_files
        
        # 
        remaining_files = []
        for recipe_file in recipe_files:
            relative_path = os.path.relpath(recipe_file, recipe_dir)
            if relative_path not in self.processed_files:
                remaining_files.append(recipe_file)
        
        total_files = len(recipe_files)
        remaining_count = len(remaining_files)
        already_processed = len(self.processed_files)
        
        print(f"📊 :")
        print(f"   - : {total_files}")
        print(f"   - : {already_processed}")
        print(f"   - : {remaining_count}")
        
        if remaining_count == 0:
            print("✅ !")
            return already_processed, 0
        
        processed_count = already_processed
        failed_count = 0
        current_batch_count = 0
        
        try:
            for i, recipe_file in enumerate(remaining_files):
                try:
                    with open(recipe_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    relative_path = os.path.relpath(recipe_file, recipe_dir)
                    
                    # 
                    self.process_recipe(content, relative_path)
                    
                    # 
                    self.processed_files.add(relative_path)
                    processed_count += 1
                    current_batch_count += 1
                    
                    # 
                    if processed_count % 20 == 0:
                        progress = (processed_count / total_files) * 100
                        print(f": {processed_count}/{total_files} ({progress:.1f}%)")
                    
                    # (5)
                    if processed_count % 5 == 0:
                        self.save_progress(relative_path, total_files, processed_count)
                    
                    # 
                    if current_batch_count >= self.batch_size:
                        self.save_batch_data()

                        # 
                        self.concepts.clear()
                        self.relationships.clear()
                        self.current_batch += 1
                        current_batch_count = 0
                        
                except Exception as e:
                    failed_count += 1
                    print(f"❌ : {recipe_file} - {str(e)}")
                    continue
            
            # ()
            if current_batch_count > 0:
                self.save_batch_data()
            
            # 
            self.save_progress("COMPLETED", total_files, processed_count)
            
            print(f":  {processed_count - already_processed} , {failed_count} ")
            
        except KeyboardInterrupt:
            print(f",: {processed_count}/{total_files}")

            # 
            if current_batch_count > 0:
                self.save_batch_data()

            # 
            self.save_progress("INTERRUPTED", total_files, processed_count)
            
        return processed_count, failed_count
    
    def export_to_csv(self, output_dir: str):
        """CSV"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 
        concepts_df = pd.DataFrame(self.concepts)
        concepts_df.to_csv(os.path.join(output_dir, "concepts.csv"), 
                          index=False, encoding='utf-8')
        
        # 
        relationships_df = pd.DataFrame(self.relationships)
        relationships_df.to_csv(os.path.join(output_dir, "relationships.csv"), 
                               index=False, encoding='utf-8')
        
        print(f"CSV: {output_dir}")
        print(f"- : {len(self.concepts)}")
        print(f"- : {len(self.relationships)}")
    
    def export_to_rf2_format(self, output_dir: str):
        """RF2"""
        os.makedirs(output_dir, exist_ok=True)
        
        # ()
        all_concepts = list(self.predefined_concepts) + self.concepts
        
        # 1.  (rf2_concept.txt)
        concept_headers = ["id", "effectiveTime", "active", "moduleId", "definitionStatusId"]
        with open(os.path.join(output_dir, "rf2_concept.txt"), 'w', encoding='utf-8') as f:
            f.write('\t'.join(concept_headers) + '\n')
            for concept in all_concepts:
                f.write(f"{concept['concept_id']}\t20241201\t1\t900000000\t900000000\n")
        
        # 2.  (rf2_description.txt) - 
        desc_headers = ["id", "effectiveTime", "active", "moduleId", "conceptId", 
                       "languageCode", "typeId", "term", "caseSignificanceId"]
        
        desc_id_counter = 1
        with open(os.path.join(output_dir, "rf2_description.txt"), 'w', encoding='utf-8') as f:
            f.write('\t'.join(desc_headers) + '\n')
            
            for concept in all_concepts:
                concept_id = concept['concept_id']
                
                #  (FSN)
                if 'fsn' in concept and concept['fsn']:
                    f.write(f"D{desc_id_counter:06d}\t20241201\t1\t900000000\t{concept_id}\t"
                           f"en-US\t900000003\t{concept['fsn']}\t900000000\n")
                    desc_id_counter += 1
                
                #  (PT)
                if 'preferred_term' in concept and concept['preferred_term']:
                    f.write(f"D{desc_id_counter:06d}\t20241201\t1\t900000000\t{concept_id}\t"
                           f"en-US\t900000001\t{concept['preferred_term']}\t900000000\n")
                    desc_id_counter += 1
                
                #  (Synonyms) - 
                if 'synonyms' in concept and concept['synonyms']:
                    for synonym_data in concept['synonyms']:
                        if isinstance(synonym_data, dict):
                            # :
                            term = synonym_data['term']
                            lang_code = synonym_data['language_code']
                        else:
                            # :
                            term = synonym_data
                            lang_code = "en-US"  # Default language for this dataset
                        
                        f.write(f"D{desc_id_counter:06d}\t20241201\t1\t900000000\t{concept_id}\t"
                               f"{lang_code}\t900000002\t{term}\t900000000\n")
                        desc_id_counter += 1
        
        # 3.  (rf2_relationship.txt)
        rel_headers = ["id", "effectiveTime", "active", "moduleId", "sourceId", 
                      "destinationId", "relationshipGroup", "typeId", "characteristicTypeId", "modifierId"]
        
        with open(os.path.join(output_dir, "rf2_relationship.txt"), 'w', encoding='utf-8') as f:
            f.write('\t'.join(rel_headers) + '\n')
            
            rel_id_counter = 1
            for relationship in self.relationships:
                f.write(f"R{rel_id_counter:06d}\t20241201\t1\t900000000\t"
                       f"{relationship['source_id']}\t{relationship['target_id']}\t0\t"
                       f"{relationship['relationship_type']}\t900000000\t900000000\n")
                rel_id_counter += 1
        
        print(f"RF2: {output_dir}")
        print(f"- rf2_concept.txt: {len(all_concepts)} ")
        print(f"- rf2_description.txt: ")
        print(f"- rf2_relationship.txt: {len(self.relationships)} ")
    
    def export_to_neo4j_csv(self, output_dir: str, merge_batches: bool = True):
        """Neo4jCSV - """
        os.makedirs(output_dir, exist_ok=True)
        import csv
        import json
        
        # 
        final_concepts = []
        final_relationships = []
        
        if merge_batches:
            # 
            total_concepts, total_relationships = self.merge_all_batches()
            
            # ,
            if total_concepts > 0:
                concepts_df = pd.read_csv(os.path.join(output_dir, "concepts.csv"))
                final_concepts = concepts_df.to_dict('records')
            else:
                final_concepts = self.concepts
                
            if total_relationships > 0:
                relationships_df = pd.read_csv(os.path.join(output_dir, "relationships.csv"))
                final_relationships = relationships_df.to_dict('records')
            else:
                final_relationships = self.relationships
        else:
            # 
            final_concepts = self.concepts
            final_relationships = self.relationships
        
        # 
        nodes_data = []
        
        # 
        for predefined_concept in self.predefined_concepts:
            node = {
                "nodeId": predefined_concept["concept_id"],
                "labels": predefined_concept["concept_type"],
                "name": predefined_concept["name"],
                "preferredTerm": predefined_concept.get("preferred_term", ""),
                "fsn": predefined_concept.get("fsn", ""),
                "conceptType": predefined_concept["concept_type"],
                "synonyms": self._format_synonyms_for_neo4j(predefined_concept.get("synonyms", []))
            }
            nodes_data.append(node)
        
        # 
        for concept in final_concepts:
            node = {
                "nodeId": concept["concept_id"],
                "labels": concept["concept_type"],
                "name": concept["name"],
                "preferredTerm": concept.get("preferred_term", ""),
                "category": concept.get("category", ""),
                "conceptType": concept["concept_type"],
                "synonyms": self._format_synonyms_for_neo4j(concept.get("synonyms", []))
            }
            
            # 
            if concept["concept_type"] == "Recipe":
                node.update({
                    "cuisineType": concept.get("cuisine_type", ""),
                    "prepTime": concept.get("prep_time", ""),
                    "cookTime": concept.get("cook_time", ""),
                    "servings": concept.get("servings", ""),
                    "tags": concept.get("tags", ""),
                    "filePath": concept.get("file_path", "")
                })
            elif concept["concept_type"] == "Ingredient":
                node.update({
                    "amount": concept.get("amount", ""),
                    "unit": concept.get("unit", ""),
                    "isMain": concept.get("is_main", "")
                })
            elif concept["concept_type"] == "CookingStep":
                node.update({
                    "description": concept.get("description", ""),
                    "stepNumber": concept.get("step_number", ""),
                    "methods": concept.get("methods", ""),
                    "tools": concept.get("tools", ""),
                    "timeEstimate": concept.get("time_estimate", "")
                })
            
            nodes_data.append(node)
        
        def _clean_csv_value(val):
            if val is None:
                return ""
            if isinstance(val, (list, dict)):
                try:
                    return json.dumps(val, ensure_ascii=False)
                except Exception:
                    return str(val)
            if isinstance(val, str):
                # Normalize newlines and quotes for Neo4j LOAD CSV
                v = val.replace("\r\n", "\n").replace("\r", "\n")
                v = v.replace("\n", "\\n")
                v = v.replace('"', "'")
                return v
            return val

        nodes_data = [{k: _clean_csv_value(v) for k, v in node.items()} for node in nodes_data]
        # 
        nodes_df = pd.DataFrame(nodes_data)
        if "nodeId" in nodes_df.columns:
            nodes_df = nodes_df.drop_duplicates(subset=["nodeId"], keep="first")
        nodes_df.to_csv(
            os.path.join(output_dir, "nodes.csv"),
            index=False,
            encoding='utf-8',
            quoting=csv.QUOTE_ALL
        )
        
        # 
        relationships_data = []
        for rel in final_relationships:
            relationship = {
                "startNodeId": rel["source_id"],
                "endNodeId": rel["target_id"],
                "relationshipType": rel["relationship_type"],
                "relationshipId": rel["relationship_id"]
            }
            
            # 
            for key, value in rel.items():
                if key not in ["source_id", "target_id", "relationship_type", "relationship_id"]:
                    relationship[key] = value
            
            relationships_data.append(relationship)
        
        relationships_data = [
            {k: _clean_csv_value(v) for k, v in rel.items()} for rel in relationships_data
        ]
        # 
        relationships_df = pd.DataFrame(relationships_data)
        if "relationshipId" in relationships_df.columns:
            relationships_df = relationships_df.drop_duplicates(subset=["relationshipId"], keep="first")
        relationships_df.to_csv(
            os.path.join(output_dir, "relationships.csv"),
            index=False,
            encoding='utf-8',
            quoting=csv.QUOTE_ALL
        )
        
        # Neo4j
        import_script = f"""
// Neo4j import script (GraphRAG schema)

// Nodes (use label from CSV)
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
CALL apoc.create.node([row.labels], {{
    nodeId: row.nodeId,
    name: row.name,
    preferredTerm: row.preferredTerm,
    fsn: row.fsn,
    conceptType: row.conceptType,
    category: row.category,
    cuisineType: row.cuisineType,
    prepTime: row.prepTime,
    cookTime: row.cookTime,
    servings: row.servings,
    tags: row.tags,
    filePath: row.filePath,
    amount: row.amount,
    unit: row.unit,
    isMain: CASE WHEN row.isMain = '' THEN null ELSE toBoolean(row.isMain) END,
    description: row.description,
    stepNumber: CASE WHEN row.stepNumber = '' THEN null ELSE toInteger(row.stepNumber) END,
    methods: row.methods,
    tools: row.tools,
    timeEstimate: row.timeEstimate
}}) YIELD node
RETURN count(node);

// Indexes
CREATE INDEX recipe_node_id IF NOT EXISTS FOR (r:Recipe) ON (r.nodeId);
CREATE INDEX ingredient_node_id IF NOT EXISTS FOR (i:Ingredient) ON (i.nodeId);
CREATE INDEX step_node_id IF NOT EXISTS FOR (s:CookingStep) ON (s.nodeId);
CREATE INDEX category_node_id IF NOT EXISTS FOR (c:Category) ON (c.nodeId);

// Relationships (type from CSV)
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (start {{nodeId: row.startNodeId}})
MATCH (end {{nodeId: row.endNodeId}})
CALL apoc.create.relationship(start, row.relationshipType, {{
    relationshipId: row.relationshipId,
    amount: row.amount,
    unit: row.unit,
    stepOrder: CASE WHEN row.step_order = '' THEN null ELSE toInteger(row.step_order) END
}}, end) YIELD rel
RETURN count(rel);
"""
        
        with open(os.path.join(output_dir, "neo4j_import.cypher"), 'w', encoding='utf-8') as f:
            f.write(import_script)
        
        print(f"Neo4j CSV: {output_dir}")
        print(f"- : {len(nodes_data)}")
        print(f"- : {len(relationships_data)}")

def main():
    """"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI')
    parser.add_argument('recipe_dir', help='')
    parser.add_argument('-k', '--api-key', required=True, help='DeepSeek API')
    parser.add_argument('-o', '--output', default='./ai_output', help='')
    parser.add_argument('--format', choices=['csv', 'neo4j'], default='neo4j', 
                       help=' (csv  neo4j)')
    parser.add_argument('--base-url', default='https://api.deepseek.com/v1', 
                       help='DeepSeek APIURL')
    
    args = parser.parse_args()
    
    # 
    if not os.path.exists(args.recipe_dir):
        print(f":  - {args.recipe_dir}")
        return
    
    # AI agent
    print("DeepSeek AI Agent...")
    ai_agent = DeepseekRecipeAgent(args.api_key, args.base_url)
    
    # 
    builder = RecipeKnowledgeGraphBuilder(ai_agent, args.output)
    
    # 
    print(f": {args.recipe_dir}")
    processed, failed = builder.batch_process_recipes(args.recipe_dir)
    
    print(f"\n:")
    print(f"- : {processed} ")
    print(f"- : {failed} ")
    
    # 
    if args.format == 'neo4j':
        builder.export_to_neo4j_csv(args.output)
    else:
        builder.export_to_csv(args.output)

if __name__ == "__main__":
    # 
    if len(os.sys.argv) == 1:
        print("AI")
        print("DeepSeek API")
        print(":")
        print("python recipe_ai_agent.py /path/to/recipes -k YOUR_API_KEY")
    else:
        main() 
