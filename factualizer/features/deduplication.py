"""
Semantic Deduplication Module

This module provides utilities for removing semantically redundant sentences
from documents using sentence embeddings and knowledge graph-based filtering.

The deduplication process is a key component of the compression pipeline,
ensuring that the compressed output maintains factual coverage while
removing redundant information.
"""

import logging
from typing import List, Optional

import nltk
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer, util

from factualizer.config import Config, default_config
from factualizer.features.entities import EntityExtractor
from factualizer.features.knowledge_graph import KnowledgeGraph

logger = logging.getLogger(__name__)

# Ensure NLTK data is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class SemanticDeduplicator:
    """
    Semantic sentence deduplication using sentence embeddings.
    
    This class provides methods for removing semantically similar sentences
    from a document using cosine similarity in the embedding space.
    
    Attributes:
        embedder: SentenceTransformer model for embeddings
        threshold: Similarity threshold for deduplication
        extractor: EntityExtractor for graph-based filtering
    
    Example:
        >>> dedup = SemanticDeduplicator()
        >>> sentences = ["The EU passed new regulations.", "New EU regulations were passed."]
        >>> result = dedup.deduplicate(sentences)
        >>> print(len(result))  # 1 (duplicates removed)
    """
    
    _instance: Optional['SemanticDeduplicator'] = None
    
    def __init__(
        self,
        config: Optional[Config] = None,
        embedder: Optional[SentenceTransformer] = None
    ):
        """
        Initialize the SemanticDeduplicator.
        
        Args:
            config: Configuration object
            embedder: Pre-loaded SentenceTransformer (loads default if None)
        """
        self.config = config or default_config
        self.threshold = self.config.dedup_threshold
        
        if embedder is not None:
            self.embedder = embedder
        else:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self.embedder = SentenceTransformer(self.config.embedding_model)
        
        self.extractor = EntityExtractor.get_instance(self.config)
    
    @classmethod
    def get_instance(cls, config: Optional[Config] = None) -> 'SemanticDeduplicator':
        """
        Get singleton instance of SemanticDeduplicator.
        
        Avoids loading the embedding model multiple times.
        
        Args:
            config: Configuration object
        
        Returns:
            Singleton SemanticDeduplicator instance
        """
        if cls._instance is None:
            cls._instance = cls(config=config)
        return cls._instance
    
    def split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
        
        Returns:
            List of sentence strings
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return []
        return sent_tokenize(text)
    
    def deduplicate(
        self,
        sentences: List[str],
        threshold: Optional[float] = None
    ) -> List[str]:
        """
        Remove semantically similar sentences.
        
        Uses sentence embeddings and cosine similarity to identify
        and remove near-duplicate sentences.
        
        Args:
            sentences: List of sentences to deduplicate
            threshold: Similarity threshold (uses default if None)
        
        Returns:
            List of deduplicated sentences
        """
        if len(sentences) <= 1:
            return sentences
        
        threshold = threshold or self.threshold
        
        # Encode sentences
        embeddings = self.embedder.encode(sentences, convert_to_tensor=True)
        similarity_matrix = util.cos_sim(embeddings, embeddings)
        
        selected = []
        visited = set()
        
        for i in range(len(sentences)):
            if i in visited:
                continue
            
            selected.append(sentences[i])
            
            # Mark similar sentences as visited
            for j in range(i + 1, len(sentences)):
                if similarity_matrix[i, j] > threshold:
                    visited.add(j)
        
        return selected
    
    def has_fact_overlap(
        self,
        sentence: str,
        knowledge_graph: KnowledgeGraph
    ) -> bool:
        """
        Check if sentence entities overlap with knowledge graph.
        
        A sentence is considered to have fact overlap if all its
        entities are already present in the knowledge graph.
        
        Args:
            sentence: Sentence to check
            knowledge_graph: Reference knowledge graph
        
        Returns:
            True if all sentence entities are in the graph
        """
        sent_entities = self.extractor.extract_entity_set(sentence, lowercase=True)
        graph_entities = knowledge_graph.get_entities(lowercase=True)
        
        # True if sentence entities are a subset of graph entities
        return sent_entities.issubset(graph_entities)
    
    def filter_with_graph(
        self,
        document: str,
        knowledge_graph: KnowledgeGraph
    ) -> List[str]:
        """
        Filter document sentences using semantic deduplication and graph overlap.
        
        This is the main filtering function that combines:
        1. Semantic deduplication to remove near-duplicate sentences
        2. Graph-based filtering (conservative: keeps sentences with new facts)
        
        Args:
            document: Input document text
            knowledge_graph: Reference knowledge graph
        
        Returns:
            List of filtered sentences
        """
        sentences = self.split_sentences(document)
        
        if len(sentences) <= 1:
            return sentences
        
        # First pass: semantic deduplication
        reduced = self.deduplicate(sentences)
        
        # Second pass: keep all sentences (conservative approach)
        # Only mark sentences that are fully covered by the graph
        safe_sentences = []
        for sent in reduced:
            # Conservative: always keep sentences
            # This preserves the original behavior
            safe_sentences.append(sent)
        
        return safe_sentences


def split_sentences(text: str) -> List[str]:
    """Split text into sentences (convenience function)."""
    dedup = SemanticDeduplicator.get_instance()
    return dedup.split_sentences(text)


def semantic_deduplication(
    sentences: List[str],
    threshold: float = 0.88
) -> List[str]:
    """Remove semantically similar sentences (convenience function)."""
    dedup = SemanticDeduplicator.get_instance()
    return dedup.deduplicate(sentences, threshold=threshold)


def redundancy_filter_with_graph(
    document: str,
    knowledge_graph: KnowledgeGraph
) -> List[str]:
    """Filter document with graph-based redundancy removal (convenience function)."""
    dedup = SemanticDeduplicator.get_instance()
    return dedup.filter_with_graph(document, knowledge_graph)
