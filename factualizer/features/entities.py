"""
Entity Extraction Module

This module provides utilities for extracting named entities and 
Subject-Predicate-Object (SPO) triples from text using spaCy.

The entity extraction is a key component of the factual backbone,
enabling graph-based fact verification and redundancy filtering.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import spacy
from spacy.language import Language

from factualizer.config import Config, default_config

logger = logging.getLogger(__name__)


class EntityExtractor:
    """
    Entity and relation extractor using spaCy NLP pipeline.
    
    This class provides methods for extracting named entities and
    Subject-Predicate-Object (SPO) triples from text, which form
    the basis of the knowledge graph construction.
    
    Attributes:
        nlp: spaCy Language pipeline
        entity_whitelist: Set of entity types to extract
    
    Example:
        >>> extractor = EntityExtractor()
        >>> entities = extractor.extract_entities("Apple Inc. was founded in 1976.")
        >>> print(entities)
        [{'text': 'Apple Inc.', 'label': 'ORG'}, {'text': '1976', 'label': 'DATE'}]
    """
    
    _instance: Optional['EntityExtractor'] = None
    
    def __init__(
        self,
        config: Optional[Config] = None,
        nlp: Optional[Language] = None
    ):
        """
        Initialize the EntityExtractor.
        
        Args:
            config: Configuration object
            nlp: Pre-loaded spaCy pipeline (loads default if None)
        """
        if config is None:
            config = default_config
        
        self.config = config
        self.entity_whitelist = config.entity_whitelist
        
        if nlp is not None:
            self.nlp = nlp
        else:
            self._load_nlp_pipeline()
    
    def _load_nlp_pipeline(self) -> None:
        """Load and configure the spaCy NLP pipeline."""
        logger.info(f"Loading spaCy model: {self.config.spacy_model}")
        
        try:
            # Try to load pre-trained model with NER
            base_nlp = spacy.load(self.config.spacy_model)
        except OSError:
            logger.info(f"Downloading spaCy model: {self.config.spacy_model}")
            spacy.cli.download(self.config.spacy_model)
            base_nlp = spacy.load(self.config.spacy_model)
        
        # Create optimized pipeline with only necessary components
        self.nlp = spacy.blank(base_nlp.lang)
        self.nlp.add_pipe("sentencizer")
        
        # Copy NER from base model
        if "ner" in base_nlp.pipe_names:
            ner = base_nlp.get_pipe("ner")
            self.nlp.add_pipe("ner", source=base_nlp)
        
        logger.info("NLP pipeline loaded successfully")
    
    @classmethod
    def get_instance(cls, config: Optional[Config] = None) -> 'EntityExtractor':
        """
        Get singleton instance of EntityExtractor.
        
        This avoids loading the NLP pipeline multiple times.
        
        Args:
            config: Configuration object
        
        Returns:
            Singleton EntityExtractor instance
        """
        if cls._instance is None:
            cls._instance = cls(config=config)
        return cls._instance
    
    def extract_entities(
        self,
        text: str,
        filter_whitelist: bool = True
    ) -> List[Dict[str, str]]:
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            filter_whitelist: Whether to filter by entity whitelist
        
        Returns:
            List of entity dictionaries with 'text' and 'label' keys
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            if filter_whitelist and ent.label_ not in self.entity_whitelist:
                continue
            
            entities.append({
                "text": ent.text.strip(),
                "label": ent.label_
            })
        
        return entities
    
    def extract_entity_set(
        self,
        text: str,
        lowercase: bool = True
    ) -> Set[str]:
        """
        Extract unique entity texts from text.
        
        Args:
            text: Input text
            lowercase: Whether to lowercase entity texts
        
        Returns:
            Set of entity text strings
        """
        entities = self.extract_entities(text, filter_whitelist=False)
        
        if lowercase:
            return {ent["text"].lower() for ent in entities}
        return {ent["text"] for ent in entities}
    
    def extract_spo_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract Subject-Predicate-Object triples from text.
        
        Uses dependency parsing to identify subject-verb-object patterns.
        
        Args:
            text: Input text
        
        Returns:
            List of (subject, predicate, object) tuples
        """
        doc = self.nlp(text)
        triples = []
        
        for sent in doc.sents:
            subj = None
            obj = None
            verb = None
            
            for token in sent:
                if token.dep_ in ("nsubj", "nsubjpass"):
                    subj = token.text
                elif token.dep_ in ("dobj", "pobj"):
                    obj = token.text
                elif token.pos_ == "VERB":
                    verb = token.lemma_
            
            if subj and verb and obj:
                triples.append((subj, verb, obj))
        
        return triples


# Convenience functions for module-level access
def extract_entities(text: str, config: Optional[Config] = None) -> List[Dict[str, str]]:
    """Extract named entities from text (convenience function)."""
    extractor = EntityExtractor.get_instance(config)
    return extractor.extract_entities(text)


def extract_spo_triples(text: str, config: Optional[Config] = None) -> List[Tuple[str, str, str]]:
    """Extract SPO triples from text (convenience function)."""
    extractor = EntityExtractor.get_instance(config)
    return extractor.extract_spo_triples(text)
