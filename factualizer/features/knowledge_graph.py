"""
Knowledge Graph Module

This module provides utilities for constructing and querying knowledge graphs
from extracted entities and SPO triples. The knowledge graph serves as the
factual backbone for fact-preserving compression.

The graph structure enables:
- Fact verification during compression
- Redundancy detection based on entity overlap
- Self-correction loop feedback
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from factualizer.config import Config, default_config
from factualizer.features.entities import EntityExtractor

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """
    Knowledge Graph wrapper around NetworkX MultiDiGraph.
    
    This class provides a high-level interface for building and querying
    knowledge graphs from text. The graph stores entities as nodes and
    relations (from SPO triples) as directed edges.
    
    Attributes:
        graph: Underlying NetworkX MultiDiGraph
        extractor: EntityExtractor instance for NLP processing
    
    Example:
        >>> kg = KnowledgeGraph.from_text("Apple Inc. was founded by Steve Jobs in 1976.")
        >>> print(kg.get_entities())
        {'apple inc.', 'steve jobs', '1976'}
    """
    
    def __init__(
        self,
        graph: Optional[nx.MultiDiGraph] = None,
        extractor: Optional[EntityExtractor] = None,
        config: Optional[Config] = None
    ):
        """
        Initialize a KnowledgeGraph.
        
        Args:
            graph: Pre-built NetworkX graph (creates empty if None)
            extractor: EntityExtractor instance
            config: Configuration object
        """
        self.graph = graph if graph is not None else nx.MultiDiGraph()
        self.config = config or default_config
        self.extractor = extractor or EntityExtractor.get_instance(self.config)
    
    @classmethod
    def from_text(
        cls,
        text: str,
        config: Optional[Config] = None
    ) -> 'KnowledgeGraph':
        """
        Build a KnowledgeGraph from text.
        
        Extracts entities and SPO triples from the text and constructs
        a directed multigraph.
        
        Args:
            text: Input text to process
            config: Configuration object
        
        Returns:
            Constructed KnowledgeGraph
        """
        config = config or default_config
        extractor = EntityExtractor.get_instance(config)
        
        graph = nx.MultiDiGraph()
        
        # Add entity nodes
        for entity in extractor.extract_entities(text):
            graph.add_node(
                entity["text"],
                label=entity["label"]
            )
        
        # Add relation edges from SPO triples
        for subj, pred, obj in extractor.extract_spo_triples(text):
            graph.add_edge(subj, obj, relation=pred)
        
        return cls(graph=graph, extractor=extractor, config=config)
    
    def get_entities(self, lowercase: bool = True) -> Set[str]:
        """
        Get all entities in the knowledge graph.
        
        Args:
            lowercase: Whether to lowercase entity names
        
        Returns:
            Set of entity names
        """
        nodes = set(self.graph.nodes())
        if lowercase:
            return {str(node).lower() for node in nodes}
        return {str(node) for node in nodes}
    
    def get_triples(self) -> Set[Tuple[str, str, str]]:
        """
        Get all (subject, relation, object) triples from the graph.
        
        Returns:
            Set of (subject, relation, object) tuples
        """
        triples = set()
        for u, v, data in self.graph.edges(data=True):
            relation = data.get("relation", "")
            triples.add((u, relation, v))
        return triples
    
    def get_entity_labels(self) -> Dict[str, str]:
        """
        Get entity-to-label mapping.
        
        Returns:
            Dictionary mapping entity text to label
        """
        return {
            node: data.get("label", "UNKNOWN")
            for node, data in self.graph.nodes(data=True)
        }
    
    def contains_entity(self, entity: str, lowercase: bool = True) -> bool:
        """
        Check if an entity exists in the graph.
        
        Args:
            entity: Entity text to check
            lowercase: Whether to do case-insensitive comparison
        
        Returns:
            True if entity exists in graph
        """
        graph_entities = self.get_entities(lowercase=lowercase)
        check_entity = entity.lower() if lowercase else entity
        return check_entity in graph_entities
    
    def node_count(self) -> int:
        """Get number of nodes in the graph."""
        return self.graph.number_of_nodes()
    
    def edge_count(self) -> int:
        """Get number of edges in the graph."""
        return self.graph.number_of_edges()
    
    def subgraph(self, max_nodes: int) -> 'KnowledgeGraph':
        """
        Get a subgraph with limited nodes.
        
        Args:
            max_nodes: Maximum number of nodes to include
        
        Returns:
            New KnowledgeGraph with subset of nodes
        """
        nodes = list(self.graph.nodes())[:max_nodes]
        subgraph = self.graph.subgraph(nodes).copy()
        return KnowledgeGraph(graph=subgraph, config=self.config)
    
    def __repr__(self) -> str:
        return f"KnowledgeGraph(nodes={self.node_count()}, edges={self.edge_count()})"


def build_knowledge_graph(text: str, config: Optional[Config] = None) -> KnowledgeGraph:
    """
    Build a knowledge graph from text (convenience function).
    
    Args:
        text: Input text to process
        config: Configuration object
    
    Returns:
        Constructed KnowledgeGraph
    """
    return KnowledgeGraph.from_text(text, config=config)
