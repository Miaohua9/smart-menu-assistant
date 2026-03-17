#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build dataset-specific heuristic lists from normalized English recipes.
Outputs a JSON file with:
- ingredient_categories (expanded per category)
- cooking_methods
- cooking_tools
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = (BASE_DIR / "heuristics_graph.json").resolve()
EXCLUDED_DATASET_DIRS = {
    "COOKWARE",
    "cookware",
    ".ipynb_checkpoints",
    "template",
    ".github",
    "tips",
    "starsystem",
    "images",
}


def resolve_data_dir() -> Path:
    """Resolve dataset path from common repo layouts."""
    candidates = [
        # repo_root/data/...
        (BASE_DIR / "../../../data/faiss/cook/dishes_normalized").resolve(),
        (BASE_DIR / "../../../../data/faiss/cook/dishes_normalized").resolve(),
        # from current working directory
        (Path.cwd() / "data/faiss/cook/dishes_normalized").resolve(),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    # fallback to first candidate for error messaging
    return candidates[0]

# Seed categories (used to classify discovered ingredients)
SEED_INGREDIENT_CATEGORIES = {
    "produce": [
        "onion", "garlic", "tomato", "pepper", "jalapeno", "cilantro", "basil", "lettuce",
        "carrot", "potato", "spinach", "ginger", "lime", "lemon", "avocado"
    ],
    "protein": [
        "chicken", "beef", "pork", "turkey", "fish", "salmon", "shrimp", "egg", "tofu",
        "beans", "lentil", "chickpea"
    ],
    "dairy": ["milk", "cheese", "butter", "cream", "yogurt", "sour cream"],
    "starch": ["rice", "pasta", "noodle", "flour", "bread", "tortilla", "oats"],
    "seasoning": [
        "salt", "pepper", "oil", "vinegar", "sugar", "soy sauce", "paprika", "cumin",
        "garlic powder", "onion powder", "chili powder", "hot sauce"
    ],
}

METHOD_SEED = [
    "chop", "slice", "dice", "mince", "mix", "stir", "whisk", "beat",
    "boil", "simmer", "saute", "stir-fry", "fry", "deep-fry", "bake", "roast",
    "grill", "steam", "braise", "blend", "preheat", "marinate", "reduce"
]

TOOL_SEED = [
    "skillet", "pan", "pot", "oven", "knife", "cutting board", "spatula", "bowl",
    "mixing bowl", "blender", "food processor", "grill", "baking sheet", "sheet pan",
    "roasting pan", "saucepan", "whisk", "tongs"
]

STOPWORDS = {
    "and", "or", "with", "to", "for", "of", "the", "a", "an", "in", "into", "on",
    "over", "under", "at", "by", "from", "as", "is", "are", "be", "this", "that",
    "then", "when", "once", "until", "about", "after", "before", "while", "just",
    "more", "less", "optional", "taste", "xor"
}

UNITS = [
    "tsp", "tbsp", "tbps", "tbsps", "tablespoon", "tablespoons", "teaspoon", "teaspoons",
    "cup", "cups", "oz", "ounce", "ounces", "lb", "lbs", "pound", "pounds",
    "g", "gram", "grams", "kg", "ml", "l", "liter", "liters",
    "pinch", "dash", "clove", "cloves", "slice", "slices"
]

DESCRIPTORS = [
    "fresh", "ground", "large", "small", "medium", "extra", "extra-virgin",
    "diced", "minced", "chopped", "sliced", "crushed", "grated", "peeled",
    "optional", "to", "taste", "pinch", "dash"
]


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    return " ".join(text.split())


def clean_ingredient_line(text: str) -> str:
    """Remove quantities/units and noisy tokens from ingredient lines."""
    t = normalize(text)
    if not t:
        return ""

    # remove parenthetical notes
    t = re.sub(r"\([^)]*\)", " ", t)
    t = normalize(t)

    # remove leading quantity like "1 1/2", "1/2", "2"
    t = re.sub(r"^(\d+\s+\d+/\d+|\d+/\d+|\d+(\.\d+)?)\s+", "", t)

    # remove leading unit
    for u in UNITS:
        if t.startswith(u + " "):
            t = t[len(u) + 1 :]
            break

    # remove optional / to taste
    t = re.sub(r"\b(optional|to taste|as needed|if desired)\b", " ", t)
    t = normalize(t)

    # remove numeric tokens, units, descriptors
    tokens = []
    for tok in t.split():
        if tok in STOPWORDS:
            continue
        if tok in DESCRIPTORS:
            continue
        if tok in UNITS:
            continue
        if any(ch.isdigit() for ch in tok):
            continue
        if len(tok) <= 1:
            continue
        if re.match(r"^\d+(/\d+)?$", tok):
            continue
        tokens.append(tok)

    # keep short noun phrase (<=4 words)
    if not tokens:
        return ""
    if len(tokens) > 4:
        tokens = tokens[:4]
    return " ".join(tokens)


def clean_tool_phrase(text: str) -> str:
    t = normalize(text)
    if not t:
        return ""
    tokens = [tok for tok in t.split() if tok not in STOPWORDS]
    if not tokens:
        return ""
    if len(tokens) > 3:
        tokens = tokens[:3]
    return " ".join(tokens)


def parse_markdown(md_path: Path):
    text = md_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    ingredients = []
    instructions = []

    in_ing = False
    in_inst = False

    for line in lines:
        line_stripped = line.strip()
        if line_stripped.lower() == "## ingredients":
            in_ing = True
            in_inst = False
            continue
        if line_stripped.lower() == "## instructions":
            in_inst = True
            in_ing = False
            continue
        if line_stripped.startswith("## "):
            in_ing = False
            in_inst = False
            continue

        if in_ing and line_stripped.startswith(("-", "*", "+")):
            item = re.sub(r"^[-*+]\s+", "", line_stripped)
            item = clean_ingredient_line(item)
            if item:
                ingredients.append(item)

        if in_inst and line_stripped:
            step = re.sub(r"^\d+\.\s*", "", line_stripped)
            step = normalize(step)
            if step:
                instructions.append(step)

    return ingredients, instructions


def infer_ingredient_category(name: str) -> str:
    # Priority: seasoning -> dairy -> protein -> starch -> produce
    priority = ["seasoning", "dairy", "protein", "starch", "produce"]
    for category in priority:
        for kw in SEED_INGREDIENT_CATEGORIES.get(category, []):
            if kw in name:
                return category
    return "other"


def extract_tools(step: str):
    found = []
    for tool in TOOL_SEED:
        if tool in step:
            found.append(tool)
    return found


def extract_methods(step: str):
    methods = []
    tokens = step.split()
    if tokens:
        first = tokens[0]
        if first in METHOD_SEED:
            methods.append(first)
    for m in METHOD_SEED:
        if m in step and m not in methods:
            methods.append(m)
    return methods


def main():
    data_dir = resolve_data_dir()
    output_path = Path(DEFAULT_OUTPUT)

    ingredient_counter = Counter()
    method_counter = Counter()
    tool_counter = Counter()
    categorized_ingredients = defaultdict(set)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {data_dir}")

    for md in data_dir.rglob("*.md"):
        lower_parts = {part.lower() for part in md.parts}
        if any(excluded.lower() in lower_parts for excluded in EXCLUDED_DATASET_DIRS):
            continue
        ingredients, instructions = parse_markdown(md)
        for ing in ingredients:
            ingredient_counter[ing] += 1
            cat = infer_ingredient_category(ing)
            categorized_ingredients[cat].add(ing)

        for step in instructions:
            for method in extract_methods(step):
                if method:
                    method_counter[method] += 1
            for tool in extract_tools(step):
                if tool:
                    tool_counter[tool] += 1

    # Build output lists (top N)
    cooking_methods = [m for m, _ in method_counter.most_common(200)]
    cooking_tools = [t for t, _ in tool_counter.most_common(200)]

    ingredient_categories = {}
    for cat, items in categorized_ingredients.items():
        # keep most frequent terms in each category
        items = sorted(items, key=lambda x: ingredient_counter[x], reverse=True)
        ingredient_categories[cat] = items[:300]

    output = {
        "ingredient_categories": ingredient_categories,
        "cooking_methods": cooking_methods,
        "cooking_tools": cooking_tools,
        "stats": {
            "ingredients": sum(ingredient_counter.values()),
            "unique_ingredients": len(ingredient_counter),
            "unique_methods": len(method_counter),
            "unique_tools": len(tool_counter)
        }
    }

    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
