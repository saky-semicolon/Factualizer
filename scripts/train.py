#!/usr/bin/env python
"""
Training / Compression Script

This script runs the fact-preserving compression pipeline on the
preprocessed EUR-Lex-Sum dataset.

Usage:
    python scripts/train.py --sample_size 20
    python scripts/train.py --input results/train_processed.pkl --output results/phase4.pkl
    python scripts/train.py --sample_size 5 --dry_run
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from tqdm import tqdm

from factualizer.config import Config
from factualizer.data.loader import load_processed, save_processed
from factualizer.models.compression import FactPreservingCompressor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run fact-preserving compression pipeline"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="results/train_processed.pkl",
        help="Input processed data path"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/phase4_compressed.pkl",
        help="Output path for compressed results"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=20,
        help="Number of samples to process (0 = all)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run on 2 samples without saving"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (auto-detect if not specified)"
    )
    return parser.parse_args()


def main():
    """Main training/compression entry point."""
    args = parse_args()
    
    config = Config(seed=args.seed)
    
    # Load data
    logger.info(f"Loading data from {args.input}")
    try:
        df = load_processed(args.input)
    except FileNotFoundError:
        logger.error(f"Input file not found: {args.input}")
        logger.info("Run preprocessing first: python scripts/preprocess.py")
        sys.exit(1)
    
    # Sample data
    if args.dry_run:
        sample_size = 2
        logger.info("DRY RUN: Processing 2 samples only")
    elif args.sample_size > 0:
        sample_size = min(args.sample_size, len(df))
    else:
        sample_size = len(df)
    
    df_sample = df.sample(sample_size, random_state=config.seed).copy()
    logger.info(f"Processing {len(df_sample)} samples")
    
    # Initialize compressor
    logger.info("Initializing compression model...")
    compressor = FactPreservingCompressor(config=config, device=args.device)
    
    # Run compression pipeline
    summaries = []
    knowledge_graphs = []
    errors = []
    
    for idx, row in tqdm(df_sample.iterrows(), total=len(df_sample), desc="Compressing"):
        try:
            summary, kg = compressor.compress(
                document=row["document"],
                language=row["language"]
            )
            summaries.append(summary)
            knowledge_graphs.append(kg)
            errors.append(None)
        except Exception as e:
            logger.warning(f"Error processing sample {idx}: {e}")
            summaries.append("")
            knowledge_graphs.append(None)
            errors.append(str(e))
    
    # Add results to dataframe
    df_sample["compressed_summary"] = summaries
    df_sample["knowledge_graph"] = knowledge_graphs
    df_sample["error"] = errors
    
    # Report results
    successful = sum(1 for e in errors if e is None)
    failed = sum(1 for e in errors if e is not None)
    
    print(f"\n{'=' * 60}")
    print("COMPRESSION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Total samples: {len(df_sample)}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"{'=' * 60}\n")
    
    # Save results
    if not args.dry_run:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        save_processed(df_sample, args.output)
        logger.info(f"Saved results to {args.output}")
        print(f"✅ Results saved to {args.output}")
    else:
        print("✅ Dry run complete (results not saved)")


if __name__ == "__main__":
    main()
