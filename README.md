# Oncology Ontology-Guided Retrieval-Augmented Generation (RAG)

An end-to-end Retrieval-Augmented Generation (RAG) system for clinical oncology literature, combining dense semantic embeddings (`all-MiniLM-L6-v2`), sparse lexical matching (`TF-IDF`), and domain-specific oncology ontology concept expansion with deterministic answer generation (`HuggingFaceTB/SmolLM2-360M-Instruct`).

## Key Highlights
- **Corpus:** 11 authoritative oncology guidelines segmented into **517 overlapping 500-word chunks** (100-word overlap, 384-D `float32` embeddings).
- **Retrieval Benchmark (20-Question Evaluation):**
  - **Hybrid (`70:30`):** **85.00% Precision@3**, `8.54 ms` latency
  - **Semantic (`all-MiniLM-L6-v2`):** **83.33% Precision@3**, `0.07239` BLEU-4
  - **Lexical (`TF-IDF`):** **76.67% Precision@3**, `0.25649` ROUGE-L, `0.97 ms` latency
- **LLM-as-a-Judge Weight Ablation (`gemma4:latest`):**
  - Established **`65% Semantic + 25% Lexical + 10% Ontology` (`65:25:10`)** as the optimal production split (**75.56% P@3** vs. `73.33%` baseline), preventing cross-cancer concept drift.
- **Interactive Deliverables:**
  - `app.py`: Live Streamlit workbench with adjustable retrieval weights and side-by-side retriever comparison.
  - `oncology_rag_chatbot.html`: Standalone browser-based Oncology RAG assistant with expandable Top-$K$ source citations.
  - `oncology_rag_complete_deck.html`: 15-slide Review 03 presentation deck.
  - `oncology_rag_project_report.html`: Comprehensive technical project report.

## Repository Structure
```text
├── app.py                              # Interactive Streamlit live demo
├── requirements.txt                    # Python dependencies
├── src/                                # Core ingestion, retrieval, ontology, and ablation scripts
├── processed_data/                     # Chunked corpus JSON metadata
├── results/                            # Benchmark and ablation evaluation metrics
├── oncology_rag_chatbot.html           # Standalone web chatbot deliverable
├── oncology_rag_complete_deck.html     # Final review slide deck
└── oncology_rag_project_report.html    # Full project documentation
