#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI runner for the AI recipe graph builder.
Supports both positional and flag-based usage.
"""

import argparse
import json
import os
import sys
from recipe_ai_agent import DeepseekRecipeAgent, RecipeKnowledgeGraphBuilder

PLACEHOLDER_KEYS = {
    "",
    "<YOUR_DEEPSEEK_API_KEY>",
    "YOUR_DEEPSEEK_API_KEY_HERE",
}


def load_config() -> dict:
    """Load config.json if present; otherwise return defaults."""
    config_file = "config.json"
    if os.path.exists(config_file):
        with open(config_file, "r", encoding="utf-8") as f:
            return json.load(f)
    print("Warning: config.json not found. Using defaults.")
    return {
        "llm": {
            "provider": "deepseek",
            "api_key": "",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
        },
        "processing": {"batch_size": 20, "resume": True},
        "output": {"format": "neo4j", "directory": "./ai_output_graph"},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Recipe Knowledge Graph Builder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_ai_agent.py test
  python run_ai_agent.py /path/to/data/faiss/cook/dishes_normalized
  python run_ai_agent.py --input /path/to/data/faiss/cook/dishes_normalized --output ./ai_output_graph --yes
""",
    )
    parser.add_argument(
        "recipe_dir",
        nargs="?",
        help="Recipe directory path (legacy positional mode). Use 'test' for test mode.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run single-recipe parsing test and exit.",
    )
    parser.add_argument(
        "--input",
        dest="input_dir",
        help="Recipe directory path.",
    )
    parser.add_argument(
        "--output",
        dest="output_dir",
        help="Output directory (overrides config.output.directory).",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "neo4j", "rf2"],
        help="Export format (overrides config.output.format).",
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        help="LLM API key. If omitted, environment/config values are used.",
    )
    parser.add_argument(
        "--base-url",
        dest="base_url",
        help="OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--model",
        dest="model",
        help="Model name.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt.",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        help="Resume from progress file.",
    )
    resume_group.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Start from scratch (ignore progress file).",
    )
    parser.set_defaults(resume=None)
    return parser.parse_args()


def resolve_api_key(args: argparse.Namespace, config: dict) -> str:
    llm_cfg = config.get("llm", {})
    candidates = [
        (args.api_key or "").strip(),
        os.getenv("DEEPSEEK_API_KEY", "").strip(),
        os.getenv("OPENAI_API_KEY", "").strip(),
        os.getenv("LLM_API_KEY", "").strip(),
        str(llm_cfg.get("api_key", "")).strip(),
    ]
    for key in candidates:
        if key and key not in PLACEHOLDER_KEYS:
            return key

    # Fallback to prompt for interactive usage.
    key = input("Enter API key: ").strip()
    if not key:
        print("Error: API key is required.")
        sys.exit(1)
    return key


def resolve_recipe_dir(args: argparse.Namespace, config: dict) -> str:
    config_input = (config.get("input", {}) or {}).get("recipe_dir", "").strip()
    recipe_dir = (
        (args.input_dir or "").strip()
        or ((args.recipe_dir or "").strip() if (args.recipe_dir or "").strip() != "test" else "")
        or config_input
    )
    if not recipe_dir:
        recipe_dir = input("Enter recipe directory path: ").strip()
    if not os.path.exists(recipe_dir):
        print(f"Error: directory not found - {recipe_dir}")
        sys.exit(1)
    return recipe_dir


def test_single_recipe(api_key: str, base_url: str, model: str) -> bool:
    """Smoke-test parsing on one sample recipe."""
    test_recipe = """# Angry Guacamole

## Description
Spicy, creamy guacamole with adjustable heat.

## Ingredients
- 6 ripe avocados
- 4 bunches cilantro
- 6 jalapeños
- 1 large red onion
- 1 lime
- Sea salt
- Garlic powder

## Instructions
1. Process cilantro, onion, and chilies in a food processor.
2. Scoop avocados into a bowl and mix by hand.
3. Season with garlic powder, salt, and lime juice.
4. Serve immediately.

## Notes
- Adjust heat by adding more jalapeños.
"""
    print("=== Single recipe parse test ===")
    try:
        agent = DeepseekRecipeAgent(api_key, base_url=base_url, model=model)
        recipe_info = agent.extract_recipe_info(test_recipe, "APPETIZERS/Angry_Guacamole.md")
        print(
            f"Test OK: {recipe_info.name} "
            f"({len(recipe_info.ingredients)} ingredients, {len(recipe_info.steps)} steps)"
        )
        return True
    except Exception as exc:
        print(f"Test failed: {exc}")
        return False


def main() -> None:
    args = parse_args()

    # Backward compatibility: `python run_ai_agent.py test`
    if (args.recipe_dir or "").strip().lower() == "test":
        args.test = True

    config = load_config()
    llm_cfg = config.get("llm", {})
    output_cfg = config.get("output", {})
    processing_cfg = config.get("processing", {})

    api_key = resolve_api_key(args, config)
    base_url = (args.base_url or llm_cfg.get("base_url") or "https://api.deepseek.com/v1").strip()
    model = (args.model or llm_cfg.get("model") or "deepseek-chat").strip()

    if args.test:
        ok = test_single_recipe(api_key, base_url, model)
        sys.exit(0 if ok else 1)

    recipe_dir = resolve_recipe_dir(args, config)
    output_dir = (args.output_dir or output_cfg.get("directory") or "./ai_output_graph").strip()
    output_format = (args.format or output_cfg.get("format") or "neo4j").strip()
    batch_size = int(processing_cfg.get("batch_size", 20))
    resume_flag = processing_cfg.get("resume", True) if args.resume is None else args.resume
    heuristics_path = (
        config.get("heuristics_path")
        or (config.get("input", {}) or {}).get("heuristics_path")
        or ""
    )

    print("AI Recipe Knowledge Graph Builder")
    print("=" * 50)
    print("Config:")
    print(f"- Base URL: {base_url}")
    print(f"- Model: {model}")
    print(f"- API key: {api_key[:8]}...")
    print(f"- Recipe dir: {recipe_dir}")
    print(f"- Output format: {output_format}")
    print(f"- Output dir: {output_dir}")
    print(f"- Batch size: {batch_size}")
    print(f"- Resume: {resume_flag}")

    if not args.yes:
        confirm = input("\nStart processing? (y/N): ").strip().lower()
        if confirm != "y":
            print("Cancelled")
            return

    try:
        print("\nInitializing AI agent...")
        ai_agent = DeepseekRecipeAgent(
            api_key=api_key,
            base_url=base_url,
            model=model,
            heuristics_path=heuristics_path,
        )

        builder = RecipeKnowledgeGraphBuilder(ai_agent, output_dir, batch_size)
        print("\nProcessing recipes...")
        processed, failed = builder.batch_process_recipes(recipe_dir, resume=resume_flag)
        print(f"Result: {processed} succeeded, {failed} failed")

        print(f"Exporting data (format: {output_format})...")
        if output_format == "neo4j":
            builder.export_to_neo4j_csv(output_dir)
            print(f"Neo4j files generated: {output_dir}")
        elif output_format == "rf2":
            builder.export_to_rf2_format(output_dir)
            print(f"RF2 files generated: {output_dir}")
        else:
            builder.export_to_csv(output_dir)
            print(f"CSV files generated: {output_dir}")

        print("Done!")
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as exc:
        print(f"\nError: {exc}")
        print("Please check API key, network, and recipe file format.")
        sys.exit(1)


if __name__ == "__main__":
    main()
