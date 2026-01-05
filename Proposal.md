### Graph-Guided Multilingual Factual Semantic Compression Using Large Language Models with Hallucination-Aware Refinement

#### 1. Introduction

<p align="justify"> The increasing volume of long, information-dense documents in domains such as law, policy, and scientific research has created a critical need for automated methods that can compress text while fully preserving factual integrity. Existing summarization and compression approaches—particularly LLM-based abstractive methods—often reduce redundancy but may introduce factual omissions, distortions, or hallucinations, making them unsuitable for high-stakes applications where semantic accuracy is essential. This problem becomes even more challenging in multilingual settings, where factual meaning must remain consistent across languages. </p>

<p align="justify">This research addresses this gap by proposing a Graph-Guided Factual Semantic Compression framework that integrates Knowledge Graph–based factual constraints with LLM-driven compression and an iterative fact-verification loop. The objective is to develop a system that (i) removes redundancy while retaining all factual relationships, (ii) minimizes hallucination through graph-aligned guidance, and (iii) demonstrates robustness across English, French, and German legal documents in the EUR-Lex dataset. The framework additionally evaluates and compares multiple multilingual summarization models within the same pipeline to analyze architectural performance variations. </p>

<p align="justify">The novel contribution of this work lies in combining symbolic semantic representation (Knowledge Graphs) with neural generative compression (LLMs) to create a hybrid, fact-preserving methodology. Unlike conventional summarization systems, the proposed model treats compression as a fact-constrained semantic reduction task, ensuring factual completeness, consistency, and cross-lingual reliability. This research advances the field toward more trustworthy and controllable LLM-based document compression for real-world, high-accuracy applications. </p>

#### 2. Literature Review

<p align="justify"> Multilingual large language models (LLMs) have enabled strong cross-lingual transfer by learning shared representations across languages. However, recent studies show that factual knowledge encoded by these models is often inconsistent across languages, which can negatively affect reliability in multilingual applications such as summarization and factual reasoning. Increasing model scale improves factual recall but does not guarantee cross-lingual factual alignment, revealing structural limitations in multilingual representation learning [1]. </p>

<p align="justify"> Hallucination remains a core challenge in multilingual summarization and generation tasks. Research demonstrates that LLMs may produce fluent but unsupported content, especially when transferring knowledge across languages. To address this, new multilingual faithfulness metrics and mitigation techniques have been proposed, showing that English-centric evaluation tools are insufficient for multilingual scenarios [2]. Complementary work further highlights systematic variation in factual accuracy across languages in long-form generation, motivating the need for multilingual factuality benchmarks and evaluation frameworks [3]. </p>

<p align="justify"> Multilingual fact-checking research reinforces these findings. Benchmarks evaluating factual verification across languages reveal that even advanced LLMs exhibit performance disparities linked to language resource availability, underscoring the importance of explicit fact-verification mechanisms in multilingual NLP [4]. Meanwhile, studies on cross-lingual knowledge representation show that shared embedding spaces do not necessarily yield aligned factual behavior, especially for linguistically distant languages [5]. </p>

<p align="justify"> To support rigorous assessment, new datasets such as Poly-FEVER provide multilingual factual verification benchmarks designed to test hallucination detection and factual grounding across languages [6]. Related work on factual dialogue summarization demonstrates that models can achieve improved factual consistency when guided by structured supervision or hybrid symbolic-neural workflows, suggesting a pathway toward reducing hallucinations [7]. </p>
  
<p align="justify"> Taken together, prior work indicates that while multilingual LLMs enable broad linguistic coverage, they still lack robust factual preservation and hallucination control in cross-lingual contexts. Recent analyses further show that factual accuracy depends on the language of inquiry, rather than the underlying knowledge alone [8]. These insights motivate approaches that integrate knowledge graphs, redundancy filtering, and fact-verification loops to ensure faithful multilingual compression and summarization [9], [10]. </p>

#### 3. Proposed Methodology: Hybrid Fact-Preserving Semantic Compression

This study proposes a hybrid, fact-preserving semantic compression framework that combines **knowledge-graph-guided factual grounding**, **redundancy filtering**, and **LLM-based generation** with **hallucination-control feedback loops**.

## Methodology Overview
The framework is organized into six core phases:
1. **Data Preparation**
2. **Factual Backbone Construction**
3. **Redundancy Filtering**
4. **Hybrid Compression and Self-Correction**
5. **Multilingual Transfer Validation**
6. **Evaluation and Benchmarking**

## Phase 1: Data Acquisition and Preprocessing
The **EUR-Lex-Sum** dataset is used as the primary benchmark, covering English, French, and German. Each language subset contains `train.json`, `validation.json`, and `test.json` files structured as long legal documents with reference summaries.

### 1.1 Dataset Loading
All language splits are loaded and parsed into document–summary pairs.

### 1.2 Exploratory Data Analysis (EDA)
* **Document length distribution**
* **Summary length distribution**
* **Baseline compression ratio**
* **Vocabulary and entity diversity** across languages

### 1.3 Text Preprocessing
* Normalization of special symbols, whitespace, and formatting.
* Sentence segmentation.
* Paragraph chunking for long-sequence models.

### 1.4 Language-Aware Tokenization
* **English:** Standard tokenizer.
* **French/German:** Multilingual tokenizer (XLM-R or mBART family).

## Phase 2: Factual Backbone Construction (Semantic Knowledge Graph)
This phase builds a document-level factual skeleton to preserve meaning during compression and prevent hallucination.

### 2.1 Multilingual Entity Extraction (NER)
**Tools:** `spaCy` / `XLM-R` multilingual NER  
**Entity Categories:**
* `LAW`, `ORGANIZATION`, `PERSON`, `LOCATION`, `DATE`, `CASE-REFERENCE`, `NUMERIC-FACT`

### 2.2 Relation Extraction
Relations derived from syntactic dependencies and clause semantics:
* `applies_to`, `issued_by`, `refers_to`, `defines`, `penalizes`

### 2.3 Semantic Graph Construction
Entities become nodes, and relations become edges, forming a factual backbone graph:
> **Workflow:** Document → Sentences → Extracted Facts → Knowledge Graph

## Phase 3: Redundancy & Overlap Detection (Semantic Deduplication)
Redundant content is filtered before compression to optimize efficiency.

* **Sentence Embedding Generation:** Sentence-BERT / multilingual MiniLM embeddings.
* **Semantic Similarity Measurement:** Cosine similarity to detect paraphrase-level redundancy.
* **Threshold-Based Deduplication:** Similarity $> 0.88$ → group as redundant clusters; retain one representative sentence.
* **Graph-Aligned Safety Check:** Remove a sentence **only if** its facts already exist in the Knowledge Graph.

## Phase 4: Hybrid Fact-Preserving Compression & Self-Correction Loop
This is the core novelty of the framework.

### 4.1 Initial LLM-Based Compression
**Evaluated Models:**
* `FLAN-T5` (English)
* `mT5` / `mBART` (Multilingual)
* `LLaMA` / `GPT-style` models

**Model Instructions:**
1. Shorten without removing facts.
2. Avoid abstraction without evidence.
3. Preserve legal meaning and case references.

### 4.2 Factual Consistency Validation Layer
Compressed output is verified against the knowledge graph:
* **Missing Fact Detection:** Facts in graph but absent in output.
* **Contradiction / Distortion Detection:** Mismatched entities or altered relations.
* **Hallucination Detection:** New entities or relations absent in source.

### 4.3 Self-Correction Feedback Loop
> **Loop Logic:** Graph → Identify missing/incorrect facts → Refinement prompt → Corrected compression.

The loop continues until all facts are preserved, the hallucination score is $0$, and the compression threshold is satisfied.

## Phase 5: Cross-Domain and Cross-Lingual Transfer Validation
* **Cross-Domain:** Small subset from a different domain (e.g., scientific or policy text).
* **Cross-Lingual:** English-trained model evaluated on French & German subsets to demonstrate semantic consistency.

## Phase 6: Evaluation and Benchmarking

### 1. Factual Preservation Metrics
* Fact-Consistency Score
* Missing Fact Rate
* Hallucination Rate
* Entity-Coverage Ratio

### 2. Compression Quality Metrics
* Compression Ratio
* ROUGE-1 / ROUGE-2 / ROUGE-L
* Information Retention Score

### 3. Human Expert Evaluation
(Legal/Linguistic reviewers)
* Completeness, Correctness, and Logical Clarity.

### Baselines for Comparison
* `Pegasus`, `BERTSUM`, vanilla `T5` / `mT5` summarization.

## Summary of Methodological Contribution
This methodology delivers:
* **Knowledge-graph-guided** factual compression.
* **Redundancy-aware** semantic filtering.
* **LLM generation** with automated verification loops.
* **Multilingual robustness** and significantly reduced hallucination risk.

#### 4. Conclusion



#### References

[1] J. Qi, R. Fernández, and A. Bisazza, “Cross-Lingual Consistency of Factual Knowledge in Multilingual Language Models,” EMNLP, 2023. </br>
[2] Y. Qiu, Y. Ziser, A. Korhonen, et al., “Detecting and Mitigating Hallucinations in Multilingual Summarisation,” EMNLP, 2023. </br>
[3] S. Min et al., “Multi-FAct: Assessing Factuality of Multilingual LLMs,” arXiv preprint, 2024. </br>
[4] A. Singhal, T. Law, C. Kassner, et al., “Multilingual Fact-Checking using LLMs,” NLP4PI Workshop, 2024. </br>
[5] M. Ifergan, L. Choshen, et al., “Beneath the Surface of Consistency: Exploring Cross-lingual Knowledge Representation Sharing in LLMs,” arXiv preprint, 2024. </br>
[6] H. Zhang, S. Anjum, et al., “Poly-FEVER: A Multilingual Fact Verification Benchmark,” arXiv preprint, 2025. </br>
[7] R. Zhu, J. H. Lau, and J. Qi, “Factual Dialogue Summarization via Learning from LLMs,” arXiv preprint, 2024. </br>
[8] T. Aggarwal, K. Tanmay, et al., “Language Models’ Factuality Depends on the Language of Inquiry,” arXiv preprint, 2025. </br>
[9] A. Y. Lin et al., “Evaluating Hallucination in Multilingual Generation,” arXiv preprint, 2024. </br>
[10] A. Gupta et al., “Cross-Lingual Factual Evaluation of Large Language Models,” arXiv preprint, 2024.
