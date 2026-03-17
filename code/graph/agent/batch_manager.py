#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch processing manager for English recipes.
Handles checkpoints, resume, and batch merges.
"""

import os
import json
import sys
import argparse
from datetime import datetime
from recipe_ai_agent import DeepseekRecipeAgent, RecipeKnowledgeGraphBuilder

def load_config():
    """"""
    config_file = "config.json"
    if os.path.exists(config_file):
        with open(config_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        print("❌ config.json not found")
        sys.exit(1)

def show_progress_status(output_dir: str):
    """Show processing progress"""
    progress_file = os.path.join(output_dir, "progress.json")
    
    if not os.path.exists(progress_file):
        print("📋 No progress file found")
        return
    
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            progress_data = json.load(f)
        
        print("Progress status:")
        print(f"Total files: {progress_data.get('total_files', 'N/A')}, processed: {progress_data.get('processed_count', 0)}")

        status = progress_data.get('current_file', 'N/A')
        if status == 'COMPLETED':
            print("Status: completed")
        elif status == 'INTERRUPTED':
            print("Status: interrupted")
        else:
            print("Status: running")
            
        # 
        batch_dirs = [d for d in os.listdir(output_dir) 
                     if d.startswith("batch_") and os.path.isdir(os.path.join(output_dir, d))]
        
        if batch_dirs:
            print(f"Batches saved: {len(batch_dirs)}")
        
    except Exception as e:
        print(f"❌ Failed to read progress file: {str(e)}")

def clean_progress(output_dir: str):
    """Clear progress file to restart"""
    progress_file = os.path.join(output_dir, "progress.json")
    
    if os.path.exists(progress_file):
        confirm = input("⚠️  Clear progress file? (y/N): ").strip().lower()
        if confirm == 'y':
            os.remove(progress_file)
            print("✅ Progress file removed")
        else:
            print("Cancelled")
    else:
        print("📋 No progress file found")

def clean_batches(output_dir: str):
    """Remove all batch data"""
    batch_dirs = [d for d in os.listdir(output_dir) 
                 if d.startswith("batch_") and os.path.isdir(os.path.join(output_dir, d))]
    
    if not batch_dirs:
        print("📁 No batch data found")
        return
    
    print(f"Found {len(batch_dirs)} batch directories:")
    for batch_dir in sorted(batch_dirs):
        print(f"   - {batch_dir}")
    
    confirm = input("\n⚠️  Delete all batch data? (y/N): ").strip().lower()
    if confirm == 'y':
        import shutil
        for batch_dir in batch_dirs:
            batch_path = os.path.join(output_dir, batch_dir)
            shutil.rmtree(batch_path)
            print(f"🗑️  Deleted: {batch_dir}")
        print("✅ All batch data removed")
    else:
        print("Cancelled")

def merge_batches(output_dir: str):
    """Merge all batch data"""
    config = load_config()
    llm_cfg = config.get("llm", {})
    # Merge/export does not call the LLM; allow a placeholder key.
    api_key = (
        llm_cfg.get("api_key")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or "DUMMY_API_KEY"
    )
    
    try:
        ai_agent = DeepseekRecipeAgent(
            api_key,
            llm_cfg.get("base_url", "https://api.deepseek.com/v1"),
            llm_cfg.get("model", "deepseek-chat")
        )
        builder = RecipeKnowledgeGraphBuilder(ai_agent, output_dir)
        
        print("Merging batch data...")
        total_concepts, total_relationships = builder.merge_all_batches()

        if total_concepts > 0 or total_relationships > 0:
            print(f"Merged: {total_concepts} concepts, {total_relationships} relationships")

            # Neo4j
            format_type = config["output"].get("format", "neo4j")
            if format_type == "neo4j":
                builder.export_to_neo4j_csv(output_dir, merge_batches=False)
        else:
            print("No valid batch data found")
            
    except Exception as e:
        print(f"❌ Merge failed: {str(e)}")

def continue_processing(recipe_dir: str, output_dir: str):
    """Continue a previously interrupted run"""
    config = load_config()
    llm_cfg = config.get("llm", {})
    api_key = llm_cfg.get("api_key")
    
    if not api_key:
        print("❌ API key missing in config")
        return
    
    try:
        ai_agent = DeepseekRecipeAgent(
            api_key,
            llm_cfg.get("base_url", "https://api.deepseek.com/v1"),
            llm_cfg.get("model", "deepseek-chat")
        )
        batch_size = config.get("processing", {}).get("batch_size", 20)
        builder = RecipeKnowledgeGraphBuilder(ai_agent, output_dir, batch_size)
        
        print("Resuming processing...")
        processed, failed = builder.batch_process_recipes(recipe_dir, resume=True)

        print(f"Done: total {processed}, failed {failed}")

        # 
        print("Auto-merging batches...")
        merge_batches(output_dir)
        
    except Exception as e:
        print(f"❌ Processing failed: {str(e)}")

def show_batch_details(output_dir: str, batch_num: int = None):
    """Show batch details"""
    batch_dirs = [d for d in os.listdir(output_dir) 
                 if d.startswith("batch_") and os.path.isdir(os.path.join(output_dir, d))]
    
    if not batch_dirs:
        print("📁 No batch data found")
        return
    
    batch_dirs.sort()
    
    if batch_num is not None:
        target_batch = f"batch_{batch_num:03d}"
        if target_batch not in batch_dirs:
            print(f"❌ Batch not found: {batch_num}")
            return
        batch_dirs = [target_batch]
    
    import pandas as pd
    
    for batch_dir in batch_dirs:
        print(f"\n📁 {batch_dir}:")
        batch_path = os.path.join(output_dir, batch_dir)
        
        # 
        concepts_file = os.path.join(batch_path, "concepts.csv")
        if os.path.exists(concepts_file):
            df = pd.read_csv(concepts_file)
            print(f"   Concepts: {len(df)}")
            
            # 
            if 'concept_type' in df.columns:
                type_counts = df['concept_type'].value_counts()
                for concept_type, count in type_counts.items():
                    print(f"     - {concept_type}: {count}")
        
        # 
        relationships_file = os.path.join(batch_path, "relationships.csv")
        if os.path.exists(relationships_file):
            df = pd.read_csv(relationships_file)
            print(f"   Relationships: {len(df)}")
            
            # 
            if 'relationship_type' in df.columns:
                type_counts = df['relationship_type'].value_counts()
                for rel_type, count in type_counts.items():
                    print(f"     - {rel_type}: {count}")

def main():
    """"""
    parser = argparse.ArgumentParser(
        description='Batch manager for recipe processing (checkpoints + resume)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python batch_manager.py status
  python batch_manager.py continue /path/to/data/faiss/cook/dishes_normalized
  python batch_manager.py merge
  python batch_manager.py clean-progress
  python batch_manager.py clean-batches
  python batch_manager.py details
  python batch_manager.py details -b 1
        """)
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # status command
    subparsers.add_parser('status', help='Show progress status')
    
    # continue command
    continue_parser = subparsers.add_parser('continue', help='Resume processing')
    continue_parser.add_argument('recipe_dir', help='Recipe directory path')
    
    # merge command
    subparsers.add_parser('merge', help='Merge all batch data')
    
    # clean command
    subparsers.add_parser('clean-progress', help='Remove progress file')
    subparsers.add_parser('clean-batches', help='Remove all batch data')
    
    # details command
    details_parser = subparsers.add_parser('details', help='Show batch details')
    details_parser.add_argument('-b', '--batch', type=int, help='Batch number')
    
    # global args
    parser.add_argument('-o', '--output', default='./ai_output_graph', help='Output directory')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)
    
    print("🛠️  Batch Manager")
    print("=" * 50)
    
    try:
        if args.command == 'status':
            show_progress_status(args.output)
        elif args.command == 'continue':
            continue_processing(args.recipe_dir, args.output)
        elif args.command == 'merge':
            merge_batches(args.output)
        elif args.command == 'clean-progress':
            clean_progress(args.output)
        elif args.command == 'clean-batches':
            clean_batches(args.output)
        elif args.command == 'details':
            show_batch_details(args.output, args.batch)
            
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Operation failed: {str(e)}")

if __name__ == "__main__":
    main() 
