# Diagnostic Odyssey: Clinical Graph-RAG System

A low-latency Clinical Decision Support System (CDSS) that mitigates LLM hallucinations by integrating a Neo4j Knowledge Graph with Llama-3.3-70b via Groq LPUs.

## Architecture Highlights
* **Data Extraction:** Processed unstructured clinical notes using BioBERT on A100-SXM4 GPUs for deterministic entity extraction.
* **Semantic Vectorization:** Utilized `all-MiniLM-L6-v2` to generate 384-dimensional embeddings, preventing database RAM saturation.
* **Knowledge Graph:** Mapped patient-disease-symptom relationships in Neo4j for multi-hop spatial and vector retrieval.
* **Safety Dashboard:** Live NLP evaluation (BLEU, Consistency, Reading Ease) to guarantee factual grounding and clinical safety.

## Tech Stack
* **Backend:** FastAPI, Python, NLTK
* **Database:** Neo4j (Graph & Vector)
* **AI/ML:** Llama-3.3-70b (Groq), BioBERT, Sentence-Transformers
* **Frontend:** HTML/JS, Vis.js
