#!/usr/bin/env python
"""
Data Preprocessing Script

This script loads and preprocesses the EUR-Lex-Sum dataset for the
Factualizer pipeline.

Usage:
    python scripts/preprocess.py --split train --languages english french german
    python scripts/preprocess.py --split train --output results/train_processed.pkl
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from factualizer.config import Config
from factualizer.data.loader import load_split, compute_lengths, save_processed, get_statistics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess EUR-Lex-Sum dataset for Factualizer"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation", "test"],
        help="Dataset split to process"
    )
    parser.add_argument(
        "--languages",
        type=str,
        nargs="+",
        default=["english", "french", "german"],
        help="Languages to include"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for processed data (default: results/{split}_processed.pkl)"
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Override dataset root path"
    )
    parser.add_argument(
        "--show-stats",
        action="store_true",
        help="Display dataset statistics"
    )
    return parser.parse_args()


def main():
    """Main preprocessing entry point."""
    args = parse_args()
    
    # Configure
    config = Config()
    if args.dataset_root:
        config.dataset_root = args.dataset_root
    config.languages = args.languages
    
    logger.info(f"Processing {args.split} split for languages: {args.languages}")
    
    # Load data
    df = load_split(args.split, config=config, languages=args.languages)
    
    if len(df) == 0:
        logger.error("No data loaded. Check dataset path and language files.")
        sys.exit(1)
    
    logger.info(f"Loaded {len(df)} samples")
    
    # Compute lengths
    df = compute_lengths(df)
    
    # Display statistics if requested
    if args.show_stats:
        print("\n" + "=" * 60)
        print("DATASET STATISTICS")
        print("=" * 60)
        stats = get_statistics(df)
        print(stats.to_string())
        print("=" * 60 + "\n")
    
    # Save processed data
    output_path = args.output or f"{config.output_dir}/{args.split}_processed.pkl"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    save_processed(df, output_path)
    logger.info(f"Saved processed data to {output_path}")
    
    print(f"\n✅ Preprocessing complete!")
    print(f"   Samples: {len(df)}")
    print(f"   Output: {output_path}")


if __name__ == "__main__":
    main()
