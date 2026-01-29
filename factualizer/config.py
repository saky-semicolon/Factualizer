"""
Global Configuration for Factualizer - Enhanced for Q1 Journal Performance

This module contains all configuration constants and settings used throughout
the Factualizer pipeline. Optimized for high-performance fact-preserving compression.
"""

import os
from dataclasses import dataclass, field
from typing import List, Set


@dataclass
class Config:
    """
    Enhanced Configuration class for Q1 Journal Performance.
    
    Attributes:
        seed: Random seed for reproducibility
        dataset_root: Root path for EUR-Lex-Sum dataset
        languages: List of languages to process
        entity_whitelist: Set of entity types to extract
        embedding_model: Sentence transformer model for embeddings
        english_model: T5 model for English compression
        multilingual_model: mT5 model for multilingual compression
    """
    
    # Reproducibility
    seed: int = 42
    
    # Dataset paths (Kaggle)
    dataset_root: str = "/kaggle/input/eur-lex-sum"
    
    # Languages
    languages: List[str] = field(default_factory=lambda: ["english", "french", "german"])
    
    # Entity extraction - Extended whitelist for legal domain
    entity_whitelist: Set[str] = field(default_factory=lambda: {
        "ORG", "PERSON", "GPE", "LOC", "NORP",
        "DATE", "LAW", "MONEY", "CARDINAL", "PERCENT",
        "EVENT", "PRODUCT", "WORK_OF_ART", "QUANTITY"
    })
    
    # ============================================================
    # ENHANCED MODELS FOR Q1 JOURNAL PERFORMANCE
    # ============================================================
    
    # NLP Pipeline
    spacy_model: str = "xx_ent_wiki_sm"
    
    # Embedding model for semantic similarity
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    
    # UPGRADED: Larger, more capable models
    english_model: str = "google/flan-t5-large"      # 780M params (was flan-t5-base 250M)
    multilingual_model: str = "google/mt5-base"       # Better multilingual (was mt5-small)
    
    # ============================================================
    # ENHANCED HYPERPARAMETERS
    # ============================================================
    
    # Semantic deduplication
    dedup_threshold: float = 0.85  # Slightly lower for better coverage
    
    # Self-correction loop
    max_correction_iterations: int = 5  # INCREASED from 3
    
    # Input/Output lengths - INCREASED for legal documents
    max_input_length: int = 2048   # Was 1024
    max_output_length: int = 512   # Was 256
    
    # ============================================================
    # ADVANCED GENERATION PARAMETERS
    # ============================================================
    
    # Beam search
    num_beams: int = 6             # INCREASED from 4
    length_penalty: float = 1.2    # Encourage longer outputs
    
    # Sampling parameters (for diversity)
    do_sample: bool = False        # Beam search by default
    temperature: float = 0.7       # For when sampling is enabled
    top_p: float = 0.92            # Nucleus sampling threshold
    top_k: int = 50                # Top-k sampling
    
    # Repetition control
    no_repeat_ngram_size: int = 3  # Prevent repetition
    repetition_penalty: float = 1.2
    
    # Early stopping
    early_stopping: bool = True
    
    # ============================================================
    # ENTITY MATCHING PARAMETERS
    # ============================================================
    
    # Semantic entity matching threshold
    entity_similarity_threshold: float = 0.75  # NEW: Fuzzy entity matching
    
    # Minimum entity importance (by frequency)
    min_entity_frequency: int = 1
    
    # ============================================================
    # OUTPUT CONFIGURATION
    # ============================================================
    
    output_dir: str = "results"
    
    def __post_init__(self):
        """Create output directory if it doesn't exist."""
        os.makedirs(self.output_dir, exist_ok=True)


# Default configuration instance
default_config = Config()
