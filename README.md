# ⚕️ Diagnostic Odyssey — Hybrid Graph-RAG Clinical Decision Support System

> **An end-to-end, evidence-grounded Clinical Decision Support System (CDSS) fusing a 75.4M-edge Neo4j Knowledge Graph (built from 2.65M MIMIC-IV notes) with live PubMed literature and automated RAG evaluation.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Neo4j](https://img.shields.io/badge/Neo4j-75.4M%20Edges-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![HuggingFace](https://img.shields.io/badge/NER-d4data%2Fbiomedical--ner--all-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/d4data/biomedical-ner-all)
[![Embeddings](https://img.shields.io/badge/Vectors-all--MiniLM--L6--v2%20(384d)-4B8BBE)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Groq](https://img.shields.io/badge/Inference-Groq%20LPU-F55036)](https://groq.com/)

## 🌐 Live Demo

**[diagnostic-odyssey-mu.vercel.app](https://diagnostic-odyssey-mu.vercel.app)**

The demo runs on a smaller, mtsamples-focused subset of the graph (62,529 nodes, 340,000 relationships) on Neo4j Aura Free, with a FastAPI backend on Render, a Redis cache and the frontend on Vercel. It uses `openai/gpt-oss-120b` on Groq and falls back to `openai/gpt-oss-20b`.

- The first request after an idle period can take about a minute.
- It runs on free-tier quotas, so analyses may be rate limited.
- Submitted text is stored, so do not enter real patient information.

---

## ✨ Key Highlights

- **Large-Scale Clinical Graph Engineering:** Processed **2,648,609** de-identified MIMIC-IV discharge and radiology notes on NVIDIA A100 GPUs into a Neo4j graph with **245,948 patients**, **1,112,284 unique medical entities**, and **75,445,785 relationships**.
- **Deterministic Extraction + Dense Vectorization:** Separated entity extraction (`d4data/biomedical-ner-all`, confidence `> 0.85`) from LLM reasoning and embedded **100%** of entity nodes with **384-d `all-MiniLM-L6-v2`** vectors.
- **Dual-Context Hybrid Retrieval:** Grounds every diagnostic report in **local institutional memory** (Neo4j Cypher, `0.61s` avg traversal) plus **live global literature** (NCBI PubMed E-utilities, `retmax=3`, sorted by `pub date`).
- **Statistical & Real-Time Evaluation:** Ships with a **6-metric live evaluation panel** on every API call and a reproducible **5-system, 20-patient multi-specialty benchmark** with Wilcoxon signed-rank and paired t-tests.
- **Full-Stack Clinical Workspace:** FastAPI backend + Tailwind CSS dashboard featuring drag-and-drop note ingestion, structured 6-section Markdown reports, PDF export, context-grounded follow-up chat, and interactive `vis-network` graph rendering.

---

## 📌 Problem & Solution

Roughly 80% of clinical data is locked in unstructured free-text discharge summaries and radiology reports. Passing raw notes straight to general-purpose LLMs creates two high-stakes risks: **hallucinated clinical claims** and **no grounding in institutional patient history or current peer-reviewed literature**.

**Diagnostic Odyssey** decouples extraction, memory, retrieval, and synthesis:

1. **Extract:** Specialized biomedical NER (`d4data/biomedical-ner-all`) extracts normalized clinical entities offline in GPU batches (`batch_size=256`, `score > 0.85`).
2. **Store & Embed:** Entities, patients, and notes are bulk-loaded into Neo4j (`IN TRANSACTIONS OF 10000 ROWS`) and enriched with 384-d `all-MiniLM-L6-v2` embeddings.
3. **Retrieve (Dual Context):** For an incoming clinical note, the backend extracts the primary condition (`T=0.1`) and fetches both historical hospital cases from Neo4j (`LIMIT 3`) and recent PubMed articles (`retmax=3`).
4. **Synthesize & Audit:** An LLM on Groq (configurable via `GROQ_MODEL`; originally built on `llama-3.3-70b-versatile`, updated default `openai/gpt-oss-120b`) generates a strict 6-heading clinical report (`T=0.2`), scored immediately across 6 automated NLP/RAG metrics and rendered alongside a live graph view.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Offline[Offline MIMIC-IV Ingestion Pipeline]
        M["MIMIC-IV Discharge and Radiology (2.65M Notes)"] --> N["Regex De-masking and Cleaning"]
        N --> O["GPU NER Batching (biomedical-ner-all, score above 0.85)"]
        O --> P["Neo4j Bulk Import (10,000 rows per tx)"]
        P --> Q["384-d Vectorization (all-MiniLM-L6-v2)"]
    end

    subgraph Online[Online Dual-Context Graph-RAG Pipeline]
        A["Clinical Note Input (Text / .txt / .csv)"] --> B["Condition Extraction (GROQ_MODEL, T=0.1)"]
        A --> C["Local Graph Write (Patient to Note to Entity)"]
        B --> D["Local Memory: Neo4j Cypher (LIMIT 3)"]
        B --> E["Global Literature: PubMed Entrez (retmax=3)"]
        D --> F["Hybrid Context Fusion"]
        E --> F
        A --> F
        F --> G["Diagnostic Report (GROQ_MODEL, T=0.2)"]
        G --> H["6-Metric Live Audit (FC, AR, CR, LD, BLEU, FRE)"]
        G --> I["Web UI (Report, PDF, Chat, Vis.js Graph)"]
    end

    Q -.-> D
```

---

## 📊 Knowledge Graph Scale (MIMIC-IV)

Constructed offline from MIMIC-IV `discharge.csv.gz` (`331,793` raw notes / `145,914` unique discharge patients) and `radiology.csv.gz` (`2,321,355` raw reports):

| Graph Component | Count | Details |
| :--- | ---: | :--- |
| **`Patient` Nodes** | **245,948** | Unique patient IDs linked across discharge & radiology records |
| **`ClinicalNote` Nodes** | **2,648,609** | `2,316,825` Radiology + `331,784` Discharge notes |
| **`MedicalEntity` Nodes** | **1,112,284** | Confidence-filtered (`score > 0.85`); 100% embedded (384-d) |
| **Total Relationships** | **75,445,785** | `(:Patient)-[:HAS_NOTE]->(:ClinicalNote)-[:MENTIONS]->(:MedicalEntity)` |

**Offline Pipeline Runtimes (1× NVIDIA A100-SXM4-80GB):**
- Discharge NER (`331,793` notes → CSV): **`132.21 min`**
- Radiology NER (chunked at 10k notes/chunk): **`~97.6 s / 10k notes`** (first 4 logged chunks)
- 384-d Entity Vectorization + GPU Neo4j Write (`1,112,284` entities): **`34.75 min`**
- Embedding Backup CSV Export (`9.41 GB`): **`18.97 min`**

---

## 📈 Benchmarks & Evaluation

### 1. Reproducible Multi-Specialty Benchmark (`N = 20` Unseen MTSamples Notes)
Evaluated across **7 medical specialties** (*Allergy/Immunology, Bariatrics, Cardiovascular/Pulmonary, Dentistry, General Medicine, Neurology, Urology*) against live Neo4j (`17/20` cases with ≥1 hit) and live PubMed (`20/20` cases with ≥1 hit), using `openai/gpt-oss-120b` (primary) and `openai/gpt-oss-20b` (compact `B4` sibling):

| System | `FC_dual` | `FC_own` | `AR` | `CR` | `LD` | `BLEU` | `ROUGE1_F1` | `FRE` | Avg Words |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_Standalone_70B` (note only) | `0.0561 ± 0.0180` | `0.1933 ± 0.0491` | `0.9733 ± 0.0654` | `0.0000 ± 0.0000` | `0.4285 ± 0.0459` | `0.0056 ± 0.0036` | `0.3462 ± 0.0385` | `4.97 ± 8.62` | `639.4 ± 161.3` |
| `B2_PubMed_Only_70B` | `0.0861 ± 0.0276` | `0.0767 ± 0.0186` | `1.0000 ± 0.0000` | `0.5345 ± 0.1674` | `0.4383 ± 0.0369` | `0.0102 ± 0.0077` | `0.3631 ± 0.0472` | `5.29 ± 8.90` | `692.9 ± 173.8` |
| `B3_Graph_Only_70B` | `0.0592 ± 0.0267` | `0.0186 ± 0.0294` | `0.9745 ± 0.0629` | `0.1071 ± 0.2205` | `0.4329 ± 0.0365` | `0.0068 ± 0.0069` | `0.3509 ± 0.0486` | `6.82 ± 9.32` | `642.0 ± 148.4` |
| `B4_DualContext_8B` (`gpt-oss-20b`) | `0.1741 ± 0.0438` | `0.1741 ± 0.0438` | `1.0000 ± 0.0000` | `0.5595 ± 0.1643` | `0.5027 ± 0.0351` | `0.0285 ± 0.0247` | `0.4385 ± 0.0560` | `5.22 ± 7.32` | `405.4 ± 69.6` |
| **`Proposed_Diagnostic_Odyssey_70B`** | **`0.0916 ± 0.0303`** | **`0.0916 ± 0.0303`** | **`0.9900 ± 0.0447`** | **`0.5595 ± 0.1643`** | **`0.4403 ± 0.0431`** | **`0.0102 ± 0.0066`** | **`0.3768 ± 0.0416`** | **`5.82 ± 8.24`** | **`670.5 ± 172.3`** |

**Key Findings:**
- **Significant grounding gain over standalone & graph-only baselines:** Dual-context retrieval significantly improves `FC_dual` over `B1` (`+0.0354`, Wilcoxon `p = 1.91e-6`) and `B3` (`+0.0324`, Wilcoxon `p = 1.91e-6`), and `BLEU` over `B1` (`p = 0.0083`) and `B3` (`p = 0.0297`).
- **Length vs. lexical-overlap tradeoff:** The compact `20B` model achieves higher unigram-overlap `FC_dual` (`0.1741`) largely due to concise outputs (`405.4` words vs. `670.5` words for `120B`), illustrating why length-normalized lexical metrics should be interpreted alongside clinical completeness.

### 2. Per-Stage Online Latency (Mean ± Std across `N = 20`)

| Pipeline Stage | Latency (s) |
| :--- | :---: |
| Condition Extraction (`T=0.1`) | `4.428 ± 4.252` |
| Neo4j Traversal (`LIMIT 3`) | `0.612 ± 1.081` |
| Live PubMed Fetch (`retmax=3`) | `3.622 ± 0.947` |
| LLM Synthesis — Compact (`gpt-oss-20b`) | `1.475 ± 0.345` |
| LLM Synthesis — Proposed (`gpt-oss-120b`) | `9.277 ± 5.872` |
| 6-Metric Automated Audit | `0.0565 ± 0.0858` |
| **End-to-End Total — Dual-Context (Compact / Proposed)** | **`10.170 ± 4.251` / `17.982 ± 8.578`** |

### 3. Approach A vs. B Case Study (`10000032-DS-21`)
From [`evaluation_metrics.ipynb`](evaluation_metrics.ipynb):

| Pipeline | BLEU Score | ROUGE-1 (F1) | Delta |
| :--- | :---: | :---: | :--- |
| Approach A (Raw Note → LLM) | `0.0380` | `0.4255` | Baseline |
| **Approach B (Graph-RAG → LLM)** | **`0.0497`** | **`0.4412`** | **`+3.68%` relative ROUGE-1 gain** |

### 4. Live 6-Metric Audit Panel
Every `/analyze-patient` response computes real-time metrics using `nltk.word_tokenize`, `sentence_bleu`, and `textstat`:
1. **Factual Consistency (FC)** — Token-set overlap between output and retrieved context
2. **Answer Relevancy (AR)** — Query keyword coverage in the generated report
3. **Context Relevance (CR)** — Query keyword coverage in retrieved Neo4j + PubMed context
4. **Lexical Diversity (LD)** — Type-token ratio of generated output
5. **BLEU Score** — Smoothed unigram/n-gram overlap
6. **Flesch Reading Ease (FRE)** — Clinical readability score

*(Also includes a 4-way prompt ablation across Zero-Shot, Persona, Chain-of-Thought, and Strict JSON templates in [`prompt_approaches.ipynb`](prompt_approaches.ipynb) and [`Evaluation_Report.html`](Evaluation_Report.html).)*

---

## ⚙️ Technical Stack & Configuration

| Layer | Technology / Model | Configuration |
| :--- | :--- | :--- |
| **Biomedical NER** | `d4data/biomedical-ner-all` | `aggregation_strategy="simple"`, `batch_size=256`, `score > 0.85` |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | 384-d vectors; GPU `UNWIND` `batch_size=1000` |
| **Knowledge Graph** | Neo4j 5.x (`neo4j==5.28.3`) | Unique constraints on `Patient.id`, `ClinicalNote.id`, `MedicalEntity.name` |
| **Bulk Ingestion** | Cypher `LOAD CSV ... IN TRANSACTIONS` | `10,000` rows/tx (topology); `2,000` rows/tx (embeddings) |
| **Global Retrieval** | NCBI Entrez (`biopython`) | `esearch` + `efetch`, `retmax=3`, `sort="pub date"` |
| **LLM Inference** | Groq Cloud API (`GROQ_MODEL`) | Configurable env var (`T=0.1` extract, `T=0.2` report, `T=0.3` chat) |
| **Local Fallback** | Ollama (`llama3`) + Streamlit | Comparative side-by-side demo (`app_demo.py`) |
| **Backend / Frontend** | FastAPI + Tailwind CSS + `vis-network` | Marked.js Markdown rendering & `html2pdf.js` PDF export |

---

## 🖥️ Web Application Features

- **Hybrid Input Workspace:** Paste raw clinical notes or drag-and-drop `.txt` / `.csv` files.
- **Structured 6-Section Clinical Report:** *Patient Summary*, *Key Symptoms & Problems*, *Potential Diagnosis*, *Treatment & Recommendations*, *Relevance of Past Hospital History*, and clickable *PubMed PMID References* — exportable to PDF.
- **Follow-Up Consult Chat (`POST /chat`):** Context-grounded Q&A anchored to the active patient note, graph context, and retrieved literature.
- **Live Knowledge Graph Explorer (`GET /graph-data`):** Interactive `vis-network` graph showing live `Patient` ↔ `MedicalEntity` connections from Neo4j.

---

## 📂 Repository Structure

```text
├── backend/
│   ├── main.py                      # FastAPI API (/analyze-patient, /chat, /graph-data)
│   └── split_csv.py                 # Generates unseen patient .txt files from mtsamples.csv
├── frontend/
│   └── index.html                   # Single-page UI (Tailwind, Marked.js, Vis.js, html2pdf)
├── unified_preprocessing.ipynb      # Chunked regex de-masking & cleaning for MIMIC-IV notes
├── approach_B_biobert_RU.ipynb      # Full-scale GPU NER, Neo4j build, 384-d embeddings, Hybrid RAG
├── approach_A_baseline_RU.ipynb     # Groq baseline & prompt ablation notebook
├── approach_B_biobert.ipynb         # Single-note BioBERT NER prototype
├── approach_B_knowledge_graph.ipynb # Single-note Neo4j graph construction prototype
├── prompt_approaches.ipynb          # 4-prompt ablation (PCTF, Zero-Shot, CoT, Strict JSON)
├── evaluation_metrics.ipynb         # Approach A vs. B BLEU / ROUGE-1 evaluation
├── app_demo.py                      # Streamlit demo (Ollama Llama-3 vs. Neo4j Graph-RAG)
├── Evaluation_Report.html           # Rendered prompt ablation comparison table
└── requirements.txt                 # Core Python dependencies
```

---

## 🚀 Quick Start

### Prerequisites
- Python **3.9+**
- Running **Neo4j** instance (`bolt://localhost:7687`)
- **Groq API Key** and optional **NCBI Entrez API Key**

### 1. Clone & Install

```bash
git clone https://github.com/vanshajtyagi001/Diagnostic-Odyssey-MIMIC.git
cd Diagnostic-Odyssey-MIMIC

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install fastapi uvicorn groq biopython nltk textstat python-dotenv sentence-transformers scipy rouge-score
```

### 2. Configure `.env`

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
NEO4J_PASSWORD=your_neo4j_password
ENTREZ_API_KEY=your_ncbi_entrez_api_key
```

Download NLTK tokenizers (first run):
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 3. Run the Backend & Frontend

**Terminal 1 — FastAPI Backend (`:8000`):**
```bash
uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend Dashboard (`:5500`):**
```bash
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open **http://127.0.0.1:5500/**, paste a clinical note or drop a `.txt` file, and click **Execute AI Analysis**.

*(Optional)* Local Ollama + Neo4j Streamlit demo:
```bash
streamlit run app_demo.py
```

---

## 🔒 Data Privacy & Clinical Disclaimer

- **Data Privacy:** Raw MIMIC-IV datasets (`citi data/`), extracted CSVs (`*.csv`, `*.gz`), spreadsheets (`*.xlsx`), and `.env` secrets are excluded via `.gitignore` in accordance with PhysioNet credentialed data usage rules.
- **Research Disclaimer:** Diagnostic Odyssey is a **Clinical Decision Support System (CDSS) research prototype** built for educational and experimental evaluation. It does not replace physician judgment and must not be used for autonomous clinical diagnosis or prescribing.
