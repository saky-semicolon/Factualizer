#!/usr/bin/env python
"""
Evaluation Script

This script evaluates the compressed summaries using ROUGE and
factual consistency metrics.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --input results/phase4_compressed.pkl
    python scripts/evaluate.py --input results/phase4_compressed.pkl --output results/metrics.csv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from tqdm import tqdm

from factualizer.config import Config
from factualizer.data.loader import load_processed
from factualizer.evaluation.metrics import Evaluator, compute_aggregate_metrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate compressed summaries"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="results/phase4_compressed.pkl",
        help="Input compressed results path"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/evaluation_metrics.csv",
        help="Output path for per-sample metrics"
    )
    parser.add_argument(
        "--summary-output",
        type=str,
        default="results/aggregate_metrics.json",
        help="Output path for aggregate metrics"
    )
    parser.add_argument(
        "--group-by",
        type=str,
        default="language",
        help="Column to group results by"
    )
    return parser.parse_args()


def main():
    """Main evaluation entry point."""
    args = parse_args()
    
    config = Config()
    
    # Load compressed results
    logger.info(f"Loading compressed results from {args.input}")
    try:
        df = load_processed(args.input)
    except FileNotFoundError:
        logger.error(f"Input file not found: {args.input}")
        logger.info("Run compression first: python scripts/train.py")
        sys.exit(1)
    
    # Validate required columns
    required_cols = ["document", "summary", "compressed_summary"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        logger.error(f"Missing required columns: {missing}")
        sys.exit(1)
    
    # Filter out failed samples
    df_eval = df[df["compressed_summary"].notna() & (df["compressed_summary"] != "")].copy()
    logger.info(f"Evaluating {len(df_eval)} samples (skipped {len(df) - len(df_eval)} failed)")
    
    # Initialize evaluator
    evaluator = Evaluator(config)
    
    # Compute metrics per sample
    all_metrics = []
    
    for idx, row in tqdm(df_eval.iterrows(), total=len(df_eval), desc="Evaluating"):
        try:
            source_graph = row.get("knowledge_graph", None)
            metrics = evaluator.evaluate(
                source=row["document"],
                reference=row["summary"],
                prediction=row["compressed_summary"],
                source_graph=source_graph
            )
            metrics["language"] = row.get("language", "unknown")
            metrics["celex_id"] = row.get("celex_id", "")
            all_metrics.append(metrics)
        except Exception as e:
            logger.warning(f"Error evaluating sample {idx}: {e}")
    
    if not all_metrics:
        logger.error("No samples were successfully evaluated")
        sys.exit(1)
    
    # Create metrics DataFrame
    df_metrics = pd.DataFrame(all_metrics)
    
    # Save per-sample metrics
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df_metrics.to_csv(args.output, index=False)
    logger.info(f"Saved per-sample metrics to {args.output}")
    
    # Compute aggregate metrics
    aggregate = compute_aggregate_metrics(all_metrics)
    
    # Also compute per-language aggregates
    language_aggregates = {}
    for lang in df_metrics["language"].unique():
        lang_metrics = [m for m in all_metrics if m.get("language") == lang]
        language_aggregates[lang] = compute_aggregate_metrics(lang_metrics)
    
    summary_results = {
        "overall": aggregate,
        "by_language": language_aggregates,
        "sample_count": len(all_metrics)
    }
    
    # Save aggregate metrics
    with open(args.summary_output, "w") as f:
        json.dump(summary_results, f, indent=2)
    logger.info(f"Saved aggregate metrics to {args.summary_output}")
    
    # Display results
    print(f"\n{'=' * 70}")
    print("ENHANCED EVALUATION RESULTS (Q1 Journal Performance)")
    print(f"{'=' * 70}")
    print(f"  Samples evaluated: {len(all_metrics)}")
    print()
    print("  ROUGE Scores (mean ± std):")
    print(f"    ROUGE-1 F1: {aggregate['rouge1_f1']['mean']:.4f} ± {aggregate['rouge1_f1']['std']:.4f}")
    print(f"    ROUGE-2 F1: {aggregate['rouge2_f1']['mean']:.4f} ± {aggregate['rouge2_f1']['std']:.4f}")
    print(f"    ROUGE-L F1: {aggregate['rougeL_f1']['mean']:.4f} ± {aggregate['rougeL_f1']['std']:.4f}")
    
    # BERTScore (if available)
    if 'bertscore_f1' in aggregate:
        print()
        print("  BERTScore (semantic similarity):")
        print(f"    BERTScore F1: {aggregate['bertscore_f1']['mean']:.4f} ± {aggregate['bertscore_f1']['std']:.4f}")
    
    print()
    print("  Factual Consistency:")
    print(f"    Entity Precision: {aggregate['entity_precision']['mean']:.4f} ± {aggregate['entity_precision']['std']:.4f}")
    print(f"    Entity Recall: {aggregate['entity_recall']['mean']:.4f} ± {aggregate['entity_recall']['std']:.4f}")
    print(f"    Entity F1: {aggregate['entity_f1']['mean']:.4f} ± {aggregate['entity_f1']['std']:.4f}")
    
    # Semantic coverage (if available)
    if 'semantic_entity_coverage' in aggregate:
        print(f"    Semantic Coverage: {aggregate['semantic_entity_coverage']['mean']:.4f} ± {aggregate['semantic_entity_coverage']['std']:.4f}")
    
    print()
    print("  Compression:")
    print(f"    Compression Ratio: {aggregate['compression_ratio']['mean']:.2f}x")
    print(f"{'=' * 70}")
    
    # Per-language breakdown
    if len(language_aggregates) > 1:
        print("\n  Per-Language Results:")
        print("  " + "-" * 66)
        for lang, lang_agg in language_aggregates.items():
            print(f"  {lang.upper()}: ROUGE-1={lang_agg['rouge1_f1']['mean']:.3f}, "
                  f"Entity-F1={lang_agg['entity_f1']['mean']:.3f}")
        print("  " + "-" * 66)
    
    print(f"\n✅ Evaluation complete!")
    print(f"   Per-sample metrics: {args.output}")
    print(f"   Aggregate metrics: {args.summary_output}")


if __name__ == "__main__":
    main()
