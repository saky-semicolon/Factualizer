"""
Enhanced Evaluation Metrics Module for Q1 Journal Performance

This module provides comprehensive evaluation metrics:
1. ROUGE scores (1, 2, L)
2. BERTScore for semantic similarity
3. Entity-based factual consistency
4. Compression analysis
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from rouge_score import rouge_scorer

from factualizer.config import Config, default_config
from factualizer.features.entities import EntityExtractor
from factualizer.features.knowledge_graph import KnowledgeGraph

logger = logging.getLogger(__name__)

# Try to import BERTScore (optional but recommended)
try:
    from bert_score import score as bert_score
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False
    logger.warning("BERTScore not available. Install with: pip install bert-score")


class Evaluator:
    """
    Enhanced evaluation metrics for Q1 journal performance.
    
    Includes:
    - ROUGE scores (standard)
    - BERTScore (semantic similarity) - NEW
    - Entity precision/recall/F1
    - Triple-based metrics
    - Compression analysis
    """
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or default_config
        self.rouge = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        self.extractor = EntityExtractor.get_instance(self.config)
        self._bertscore_model = None
    
    def compute_rouge(
        self,
        reference: str,
        prediction: str
    ) -> Dict[str, float]:
        """Compute ROUGE scores."""
        if not reference or not prediction:
            return {
                "rouge1_precision": 0.0, "rouge1_recall": 0.0, "rouge1_f1": 0.0,
                "rouge2_precision": 0.0, "rouge2_recall": 0.0, "rouge2_f1": 0.0,
                "rougeL_precision": 0.0, "rougeL_recall": 0.0, "rougeL_f1": 0.0,
            }
        
        scores = self.rouge.score(reference, prediction)
        
        return {
            "rouge1_precision": scores['rouge1'].precision,
            "rouge1_recall": scores['rouge1'].recall,
            "rouge1_f1": scores['rouge1'].fmeasure,
            "rouge2_precision": scores['rouge2'].precision,
            "rouge2_recall": scores['rouge2'].recall,
            "rouge2_f1": scores['rouge2'].fmeasure,
            "rougeL_precision": scores['rougeL'].precision,
            "rougeL_recall": scores['rougeL'].recall,
            "rougeL_f1": scores['rougeL'].fmeasure,
        }
    
    def compute_bertscore(
        self,
        references: List[str],
        predictions: List[str],
        lang: str = "en"
    ) -> Dict[str, float]:
        """
        Compute BERTScore for semantic similarity.
        
        Returns P, R, F1 BERTScore values.
        """
        if not BERTSCORE_AVAILABLE:
            return {
                "bertscore_precision": 0.0,
                "bertscore_recall": 0.0,
                "bertscore_f1": 0.0
            }
        
        try:
            P, R, F1 = bert_score(
                predictions,
                references,
                lang=lang,
                verbose=False,
                rescale_with_baseline=True
            )
            
            return {
                "bertscore_precision": float(P.mean()),
                "bertscore_recall": float(R.mean()),
                "bertscore_f1": float(F1.mean())
            }
        except Exception as e:
            logger.warning(f"BERTScore computation failed: {e}")
            return {
                "bertscore_precision": 0.0,
                "bertscore_recall": 0.0,
                "bertscore_f1": 0.0
            }
    
    def compute_bertscore_single(
        self,
        reference: str,
        prediction: str,
        lang: str = "en"
    ) -> Dict[str, float]:
        """Compute BERTScore for a single pair."""
        if not reference or not prediction:
            return {
                "bertscore_precision": 0.0,
                "bertscore_recall": 0.0,
                "bertscore_f1": 0.0
            }
        return self.compute_bertscore([reference], [prediction], lang)
    
    def compute_entity_metrics(
        self,
        source_graph: KnowledgeGraph,
        summary_graph: KnowledgeGraph
    ) -> Dict[str, float]:
        """Compute entity-based factual consistency."""
        source_entities = source_graph.get_entities(lowercase=True)
        summary_entities = summary_graph.get_entities(lowercase=True)
        
        if len(summary_entities) == 0:
            precision = 0.0
        else:
            precision = len(summary_entities & source_entities) / len(summary_entities)
        
        if len(source_entities) == 0:
            recall = 0.0
        else:
            recall = len(summary_entities & source_entities) / len(source_entities)
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
        
        return {
            "entity_precision": precision,
            "entity_recall": recall,
            "entity_f1": f1,
            "source_entity_count": len(source_entities),
            "summary_entity_count": len(summary_entities),
            "overlap_entity_count": len(summary_entities & source_entities)
        }
    
    def compute_semantic_entity_overlap(
        self,
        source_text: str,
        summary_text: str
    ) -> Dict[str, float]:
        """
        Compute semantic entity overlap using fuzzy matching.
        """
        source_entities = self.extractor.extract_entity_set(source_text, lowercase=True)
        summary_entities = self.extractor.extract_entity_set(summary_text, lowercase=True)
        summary_text_lower = summary_text.lower()
        
        matched = 0
        for src_ent in source_entities:
            # Exact match in summary entities
            if src_ent in summary_entities:
                matched += 1
                continue
            # Substring match in summary text
            if src_ent in summary_text_lower:
                matched += 1
                continue
            # Partial match
            for sum_ent in summary_entities:
                if src_ent in sum_ent or sum_ent in src_ent:
                    matched += 1
                    break
        
        coverage = matched / len(source_entities) if source_entities else 1.0
        
        return {
            "semantic_entity_coverage": coverage,
            "source_entities_found": matched,
            "source_entities_total": len(source_entities)
        }
    
    def compute_triple_metrics(
        self,
        source_graph: KnowledgeGraph,
        summary_graph: KnowledgeGraph
    ) -> Dict[str, float]:
        """Compute triple-based factual consistency."""
        source_triples = source_graph.get_triples()
        summary_triples = summary_graph.get_triples()
        
        if len(summary_triples) == 0:
            precision = 0.0
        else:
            precision = len(summary_triples & source_triples) / len(summary_triples)
        
        if len(source_triples) == 0:
            recall = 0.0
        else:
            recall = len(summary_triples & source_triples) / len(source_triples)
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
        
        return {
            "triple_precision": precision,
            "triple_recall": recall,
            "triple_f1": f1,
            "source_triple_count": len(source_triples),
            "summary_triple_count": len(summary_triples)
        }
    
    def compute_compression_ratio(
        self,
        source: str,
        summary: str
    ) -> Dict[str, float]:
        """Compute compression metrics."""
        source_len = len(source.split())
        summary_len = len(summary.split())
        
        ratio = source_len / summary_len if summary_len > 0 else 0.0
        
        return {
            "source_word_count": source_len,
            "summary_word_count": summary_len,
            "compression_ratio": ratio
        }
    
    def evaluate(
        self,
        source: str,
        reference: str,
        prediction: str,
        source_graph: Optional[KnowledgeGraph] = None,
        language: str = "en"
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation with all metrics.
        """
        metrics = {}
        
        # ROUGE
        rouge_metrics = self.compute_rouge(reference, prediction)
        metrics.update(rouge_metrics)
        
        # BERTScore (if available)
        if BERTSCORE_AVAILABLE:
            bert_metrics = self.compute_bertscore_single(reference, prediction, language[:2])
            metrics.update(bert_metrics)
        
        # Compression
        compression_metrics = self.compute_compression_ratio(source, prediction)
        metrics.update(compression_metrics)
        
        # Entity metrics
        if source_graph is None:
            source_graph = KnowledgeGraph.from_text(source, self.config)
        
        summary_graph = KnowledgeGraph.from_text(prediction, self.config)
        
        entity_metrics = self.compute_entity_metrics(source_graph, summary_graph)
        metrics.update(entity_metrics)
        
        # Semantic entity coverage
        semantic_metrics = self.compute_semantic_entity_overlap(source, prediction)
        metrics.update(semantic_metrics)
        
        # Triple metrics
        triple_metrics = self.compute_triple_metrics(source_graph, summary_graph)
        metrics.update(triple_metrics)
        
        return metrics


def evaluate_sample(
    row: Dict[str, Any],
    summary: str,
    source_graph: Optional[KnowledgeGraph] = None,
    config: Optional[Config] = None
) -> Dict[str, float]:
    """Evaluate a single sample."""
    evaluator = Evaluator(config)
    
    source = row.get("document", "")
    reference = row.get("summary", "")
    language = row.get("language", "english")
    
    return evaluator.evaluate(
        source=source,
        reference=reference,
        prediction=summary,
        source_graph=source_graph,
        language=language
    )


def compute_aggregate_metrics(
    metrics_list: List[Dict[str, float]]
) -> Dict[str, Dict[str, float]]:
    """Compute aggregate statistics."""
    if not metrics_list:
        return {}
    
    all_keys = metrics_list[0].keys()
    aggregated = {}
    
    for key in all_keys:
        values = [m[key] for m in metrics_list if key in m]
        
        # Skip non-numeric values
        if not values or not isinstance(values[0], (int, float)):
            continue
        
        numeric_values = [v for v in values if v is not None and isinstance(v, (int, float))]
        
        if not numeric_values:
            continue
        
        aggregated[key] = {
            "mean": float(np.mean(numeric_values)),
            "std": float(np.std(numeric_values)),
            "min": float(np.min(numeric_values)),
            "max": float(np.max(numeric_values))
        }
    
    return aggregated
