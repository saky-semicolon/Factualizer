"""
Data Loader Module for EUR-Lex-Sum Dataset

This module provides utilities for loading and preprocessing the EUR-Lex-Sum
multilingual legal summarization dataset.

Reference:
    EUR-Lex-Sum: A Multi- and Cross-lingual Dataset for Long-form Summarization
    in the Legal Domain (ACL 2023)
"""

import json
import logging
import os
from typing import List, Optional

import numpy as np
import pandas as pd

from factualizer.config import Config, default_config

logger = logging.getLogger(__name__)


def load_split(
    split: str,
    config: Optional[Config] = None,
    languages: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Load a dataset split from the EUR-Lex-Sum dataset.
    
    Args:
        split: Dataset split to load ('train', 'validation', or 'test')
        config: Configuration object (uses default if None)
        languages: List of languages to load (uses config default if None)
    
    Returns:
        DataFrame with columns: language, celex_id, document, summary
    
    Raises:
        ValueError: If split is not one of 'train', 'validation', 'test'
    
    Example:
        >>> df_train = load_split('train')
        >>> print(df_train.columns)
        Index(['language', 'celex_id', 'document', 'summary'], dtype='object')
    """
    if split not in ('train', 'validation', 'test'):
        raise ValueError(f"Invalid split: {split}. Must be 'train', 'validation', or 'test'")
    
    if config is None:
        config = default_config
    
    if languages is None:
        languages = config.languages
    
    rows = []
    missing_docs = 0
    
    for lang in languages:
        file_path = os.path.join(config.dataset_root, lang, f"{split}.json")
        
        if not os.path.exists(file_path):
            logger.warning(f"Missing file: {file_path}")
            continue
        
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse JSON line: {e}")
                    continue
                
                # EUR-Lex-Sum structure
                document = sample.get("reference", "").strip()
                summary = sample.get("summary", "").strip()
                
                if not document:
                    missing_docs += 1
                    continue
                
                rows.append({
                    "language": lang,
                    "celex_id": sample.get("celex_id"),
                    "document": document,
                    "summary": summary
                })
    
    df = pd.DataFrame(rows)
    logger.info(f"Loaded {len(df)} samples for split '{split}' | Missing documents: {missing_docs}")
    
    return df


def compute_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute document and summary lengths and compression ratios.
    
    Args:
        df: DataFrame with 'document' and 'summary' columns
    
    Returns:
        DataFrame with added columns: doc_len, summary_len, compression_ratio
    
    Example:
        >>> df = compute_lengths(df_train)
        >>> print(df[['doc_len', 'summary_len', 'compression_ratio']].mean())
    """
    df = df.copy()
    df["doc_len"] = df["document"].apply(lambda x: len(str(x).split()))
    df["summary_len"] = df["summary"].apply(lambda x: len(str(x).split()))
    df["compression_ratio"] = df["doc_len"] / df["summary_len"].replace(0, np.nan)
    return df


def get_statistics(df: pd.DataFrame, group_by: str = "language") -> pd.DataFrame:
    """
    Compute dataset statistics grouped by a column.
    
    Args:
        df: DataFrame with length columns
        group_by: Column to group by (default: 'language')
    
    Returns:
        DataFrame with mean statistics per group
    """
    df_with_lengths = compute_lengths(df) if "doc_len" not in df.columns else df
    
    stats = df_with_lengths.groupby(group_by)[[
        "doc_len", "summary_len", "compression_ratio"
    ]].agg(['mean', 'std', 'min', 'max'])
    
    return stats


def save_processed(df: pd.DataFrame, path: str) -> None:
    """
    Save processed DataFrame to disk.
    
    Args:
        df: DataFrame to save
        path: Output path (.pkl or .csv)
    """
    if path.endswith('.pkl'):
        df.to_pickle(path)
    elif path.endswith('.csv'):
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported format: {path}. Use .pkl or .csv")
    
    logger.info(f"Saved {len(df)} samples to {path}")


def load_processed(path: str) -> pd.DataFrame:
    """
    Load processed DataFrame from disk.
    
    Args:
        path: Path to .pkl or .csv file
    
    Returns:
        Loaded DataFrame
    """
    if path.endswith('.pkl'):
        return pd.read_pickle(path)
    elif path.endswith('.csv'):
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported format: {path}. Use .pkl or .csv")
