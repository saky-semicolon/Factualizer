# Factualizer

**Graph-Guided Fact-Preserving Compression for Multilingual Legal Summarization**

A modular Python framework for fact-preserving document compression using knowledge graph-guided self-correction loops.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt
python -m spacy download xx_ent_wiki_sm

# Preprocess data
python scripts/preprocess.py --split train --languages english french german

# Run compression
python scripts/train.py --sample_size 20

# Evaluate
python scripts/evaluate.py
```

## 📁 Project Structure

```
Factualizer/
├── factualizer/                  # Main package
│   ├── config.py                 # Configuration
│   ├── data/loader.py            # Data loading utilities
│   ├── features/
│   │   ├── entities.py           # Entity extraction
│   │   ├── knowledge_graph.py    # KG construction
│   │   └── deduplication.py      # Semantic deduplication
│   ├── models/compression.py     # Fact-preserving compression
│   ├── evaluation/metrics.py     # ROUGE & factual metrics
│   └── utils/visualization.py    # Graph visualization
├── scripts/
│   ├── preprocess.py             # Data preprocessing CLI
│   ├── train.py                  # Compression pipeline CLI
│   └── evaluate.py               # Evaluation CLI
├── main.ipynb                    # Orchestration notebook
└── requirements.txt              # Dependencies
```

## ✨ Novel Contributions

1. **Self-Correcting Summarization Loop** - Iterative refinement using knowledge graph feedback
2. **Cross-Lingual Factual Consistency** - Unified pipeline for EN/FR/DE legal documents
3. **Graph-Guided Redundancy Filtering** - Entity-aware sentence deduplication
4. **Hybrid Architecture** - Combining symbolic (KG) and neural (transformers) approaches

## 📊 Metrics

The evaluation framework provides:

- **ROUGE Scores**: ROUGE-1, ROUGE-2, ROUGE-L (precision, recall, F1)
- **Factual Consistency**: Entity precision, recall, F1 based on knowledge graph overlap
- **Compression Analysis**: Word count reduction and compression ratio

## 🔧 Configuration

Modify `factualizer/config.py` to customize:

- Dataset paths
- Model selection (Flan-T5 for English, mT5 for multilingual)
- Hyperparameters (deduplication threshold, max iterations, etc.)

## 📄 License

MIT License
