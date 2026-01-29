"""
Visualization Utilities

This module provides utilities for visualizing knowledge graphs and
compression results.
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx

from factualizer.features.knowledge_graph import KnowledgeGraph

logger = logging.getLogger(__name__)


def visualize_graph(
    knowledge_graph: KnowledgeGraph,
    max_nodes: int = 50,
    figsize: tuple = (12, 8),
    title: str = "Knowledge Graph",
    save_path: Optional[str] = None
) -> None:
    """
    Visualize a knowledge graph using matplotlib.
    
    Args:
        knowledge_graph: KnowledgeGraph to visualize
        max_nodes: Maximum number of nodes to display
        figsize: Figure size (width, height)
        title: Plot title
        save_path: Path to save figure (displays if None)
    """
    # Get subgraph if too large
    if knowledge_graph.node_count() > max_nodes:
        kg = knowledge_graph.subgraph(max_nodes)
        title = f"{title} (showing {max_nodes}/{knowledge_graph.node_count()} nodes)"
    else:
        kg = knowledge_graph
    
    graph = kg.graph
    
    if graph.number_of_nodes() == 0:
        logger.warning("Empty graph, nothing to visualize")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color nodes by entity type
    labels = kg.get_entity_labels()
    color_map = {
        "ORG": "#4CAF50",
        "PERSON": "#2196F3",
        "GPE": "#FF9800",
        "LOC": "#9C27B0",
        "DATE": "#795548",
        "LAW": "#F44336",
        "MONEY": "#00BCD4",
        "CARDINAL": "#607D8B",
        "PERCENT": "#E91E63",
        "UNKNOWN": "#9E9E9E"
    }
    
    node_colors = [color_map.get(labels.get(node, "UNKNOWN"), "#9E9E9E") for node in graph.nodes()]
    
    # Layout
    pos = nx.spring_layout(graph, k=2, iterations=50, seed=42)
    
    # Draw
    nx.draw_networkx_nodes(
        graph, pos,
        node_color=node_colors,
        node_size=1000,
        alpha=0.9,
        ax=ax
    )
    
    nx.draw_networkx_labels(
        graph, pos,
        font_size=8,
        font_weight="bold",
        ax=ax
    )
    
    nx.draw_networkx_edges(
        graph, pos,
        edge_color="#BDBDBD",
        arrows=True,
        arrowsize=15,
        ax=ax
    )
    
    # Edge labels
    edge_labels = nx.get_edge_attributes(graph, 'relation')
    nx.draw_networkx_edge_labels(
        graph, pos,
        edge_labels=edge_labels,
        font_size=7,
        ax=ax
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved figure to {save_path}")
    else:
        plt.show()


def plot_metrics_comparison(
    metrics_dict: dict,
    metric_keys: list = None,
    figsize: tuple = (12, 6),
    title: str = "Evaluation Metrics",
    save_path: Optional[str] = None
) -> None:
    """
    Plot bar chart comparing evaluation metrics.
    
    Args:
        metrics_dict: Dictionary of metric values
        metric_keys: List of metric keys to plot (all if None)
        figsize: Figure size
        title: Plot title
        save_path: Path to save figure
    """
    if metric_keys is None:
        metric_keys = [k for k in metrics_dict.keys() if isinstance(metrics_dict[k], (int, float))]
    
    values = [metrics_dict.get(k, 0) for k in metric_keys]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.bar(range(len(metric_keys)), values, color='#2196F3', alpha=0.8)
    
    ax.set_xticks(range(len(metric_keys)))
    ax.set_xticklabels(metric_keys, rotation=45, ha='right')
    ax.set_ylabel('Score')
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f'{val:.3f}',
            ha='center',
            va='bottom',
            fontsize=9
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
