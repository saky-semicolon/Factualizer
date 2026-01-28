# Graph-Guided Multilingual Factual Compression

## Research Project Overview
This notebook implements the full pipeline for **Graph-Guided Multilingual Factual Compression**, targeting long legal documents from the **EUR-Lex-Sum** dataset. The objective is to compress documents across **English, French, and German** while preserving **100% factual integrity**, minimizing hallucinations, and enabling cross-lingual generalization.

---

## High-Level Pipeline
1. Data Loading & Multilingual EDA
2. Text Preprocessing & Normalization
3. Factual Backbone Construction (Knowledge Graph)
4. Redundancy & Semantic Deduplication
5. Graph-Guided Compression with Self-Correction
6. Cross-Lingual & Cross-Domain Validation
7. Evaluation & Benchmarking

---

## Phase 1: Data Acquisition, EDA & Preprocessing
### Purpose
Prepare a clean, structured, and language-aware corpus suitable for factual graph construction and compression.

### Dataset
**EUR-Lex-Sum**
- Languages: English, French, German
- Splits: train / validation / test
- Fields: `celex_id`, `reference`, `summary`

### Tasks in this Phase
- Dataset loading with fault-tolerant JSON parsing
- Exploratory Data Analysis (EDA)
- Document & summary length statistics
- Compression ratio estimation
- Text normalization and cleaning
- Sentence segmentation

---

## Phase 2: Factual Backbone Construction (Semantic Knowledge Graph)
### Purpose
Construct a **document-level factual skeleton** to preserve meaning and prevent hallucinations during compression.

### Components
#### 2.1 Multilingual Entity Extraction
- Tooling: spaCy multilingual pipeline
- Entity categories:
  - LAW
  - ORGANIZATION
  - PERSON
  - LOCATION
  - DATE
  - CASE-REFERENCE
  - NUMERIC-FACT

#### 2.2 Relation & SPO Triple Extraction
- Dependency-based Subject–Predicate–Object extraction
- Clause-level relation inference
- Relation types include:
  - applies_to
  - issued_by
  - refers_to
  - defines
  - penalizes

#### 2.3 Knowledge Graph Construction
- Nodes: entities
- Edges: SPO relations
- Graph type: directed multigraph

This graph acts as the **ground-truth factual backbone**.

---

## Phase 3: Redundancy & Semantic Deduplication
### Purpose
Remove repetitive or paraphrased content while ensuring factual completeness.

### Steps
- Sentence embedding generation (multilingual SBERT / MiniLM)
- Cosine similarity–based redundancy detection
- Threshold-based clustering (similarity > 0.88)
- Graph-aligned safety check to ensure no fact loss

This phase reduces input size **before** compression without sacrificing facts.

---

## Phase 4: Hybrid Fact-Preserving Compression & Self-Correction Loop
### Purpose
Generate compressed text while enforcing factual correctness using symbolic verification.

### 4.1 Initial LLM-Based Compression
Models evaluated:
- FLAN-T5 (English)
- mT5 / mBART (Multilingual)

Instruction constraints:
- Preserve legal meaning
- Avoid abstraction without evidence
- Retain all factual entities and relations

### 4.2 Factual Consistency Validation
Each generated summary is validated against the knowledge graph:
- Missing fact detection
- Contradiction detection
- Hallucination detection (new entities/relations)

### 4.3 Self-Correction Loop
If inconsistencies are found:
```
Graph → Missing / Distorted Facts → Refinement Prompt → Regeneration
```
The loop continues until:
- All graph facts are preserved
- Hallucination score = 0
- Compression target is met

This establishes **hallucination-constrained summarization**.

---

## Phase 5: Cross-Lingual & Cross-Domain Validation
### Cross-Lingual Evaluation
- Train on English
- Test on French & German
- Measure factual alignment and semantic consistency

### Cross-Domain Evaluation
- Small out-of-domain subset (policy / scientific text)
- Test robustness beyond legal domain

---

## Phase 6: Evaluation & Benchmarking
### 6.1 Factual Preservation Metrics
- Fact-Consistency Score
- Missing Fact Rate
- Hallucination Rate
- Entity Coverage Ratio

### 6.2 Compression Quality Metrics
- Compression Ratio
- ROUGE-1 / ROUGE-2 / ROUGE-L
- Information Retention Score

### 6.3 Human Expert Evaluation
- Completeness
- Correctness
- Logical clarity

### Baselines
- PEGASUS
- BERTSUM
- Vanilla T5 / mT5

---

## Research Contributions
- Graph-guided factual compression framework
- SPO-level symbolic grounding
- Hallucination-controlled LLM generation
- Multilingual and cross-lingual robustness
- Hybrid neuro-symbolic architecture

---

## Intended Outcome
A **publication-ready**, reproducible, and interpretable system suitable for **Q1 NLP venues**, demonstrating reliable factual compression across languages.

