# ⚕️ Diagnostic Odyssey — Hybrid Graph-RAG Clinical Decision Support System

> **Bridging unstructured EHR notes, a 75M-edge Neo4j Clinical Knowledge Graph, and live PubMed literature to ground LLM diagnostic reasoning and reduce clinical hallucinations.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge%20Graph-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![HuggingFace](https://img.shields.io/badge/NER-d4data%2Fbiomedical--ner--all-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/d4data/biomedical-ner-all)
[![Groq](https://img.shields.io/badge/LLM-Llama%203.3%2070B%20(Groq)-F55036)](https://groq.com/)

---

## 📌 Overview

Roughly 80% of clinical information is locked in unstructured free-text discharge summaries and radiology reports. Feeding raw clinical notes directly into general-purpose LLMs introduces two major risks: **hallucinated clinical claims** and **zero grounding in institutional patient history or up-to-date medical literature**.

**Diagnostic Odyssey** solves this with an end-to-end **Hybrid Graph-RAG** pipeline built on **2.64M+ MIMIC-IV clinical notes**:

1. **Biomedical NER Extraction:** Extracts structured clinical entities (diseases, symptoms, medications, procedures, lab values) from raw discharge and radiology notes using `d4data/biomedical-ner-all`.
2. **Large-Scale Knowledge Graph (Neo4j):** Maps patients, clinical notes, and normalized medical entities into a connected graph with **75.4M+ relationships** and **384-d `all-MiniLM-L6-v2` entity embeddings**.
3. **Dual-Source Hybrid Retrieval:** Combines **local hospital memory** (historical patient cases from Neo4j) with **global biomedical evidence** (live PubMed articles via NCBI Entrez).
4. **Structured Clinical Synthesis & Evaluation:** Generates strictly formatted diagnostic reports via **Llama-3.3-70B (`llama-3.3-70b-versatile`)** on Groq, scores every response across **6 automated NLP/RAG metrics**, and exposes an interactive web workspace with PDF export, follow-up Q&A, and live graph visualization.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Clinical Note Input<br/>(Text / .txt / .csv)"] --> B["Primary Condition Extraction<br/>(Llama-3.3-70B, T=0.1)"]
    A --> C["Local Graph Write<br/>(Patient → Note → Entity)"]
    B --> D["Local Memory Retrieval<br/>Neo4j Cypher (LIMIT 3)"]
    B --> E["Global Literature Retrieval<br/>PubMed Entrez API (retmax=3)"]
    D --> F["Hybrid Context Fusion"]
    E --> F
    A --> F
    F --> G["Diagnostic Report Generation<br/>(Llama-3.3-70B, T=0.2)"]
    G --> H["6-Metric Evaluator<br/>(FC, AR, CR, TTR, BLEU, Flesch)"]
    G --> I["Interactive UI<br/>(Markdown, PDF Export, Chat, Vis.js Graph)"]

    subgraph Offline Graph Construction [Offline MIMIC-IV Ingestion Pipeline]
        M["MIMIC-IV Discharge + Radiology<br/>(2.65M Notes)"] --> N["Regex De-masking & Cleaning"]
        N --> O["GPU NER Batching<br/>(d4data/biomedical-ner-all, score > 0.85)"]
        O --> P["Neo4j Bulk Import<br/>(IN TRANSACTIONS OF 10,000)"]
        P --> Q["384-d Vectorization<br/>(all-MiniLM-L6-v2)"]
    end
```

---

## 📊 Knowledge Graph Scale (MIMIC-IV)

Built offline on A100 GPU infrastructure from MIMIC-IV `discharge.csv.gz` (`331,793` notes / `145,914` unique patients) and `radiology.csv.gz` (`2,321,355` reports), then materialized in Neo4j:

| Graph Component | Count | Details |
| :--- | ---: | :--- |
| **`Patient` Nodes** | **245,948** | Unique patient identifiers linked across visits |
| **`ClinicalNote` Nodes** | **2,648,609** | `2,316,825` Radiology + `331,784` Discharge notes |
| **`MedicalEntity` Nodes** | **1,112,284** | Filtered (`score > 0.85`), 100% embedded with 384-d vectors |
| **Total Relationships** | **75,445,785** | `(:Patient)-[:HAS_NOTE]->(:ClinicalNote)-[:MENTIONS]->(:MedicalEntity)` |

---

## ⚙️ Hyperparameters & Technical Stack

| Component | Configuration / Model | Notes |
| :--- | :--- | :--- |
| **Biomedical NER** | `d4data/biomedical-ner-all` | `aggregation_strategy="simple"`, `batch_size=256`, confidence `> 0.85` |
| **Entity Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | 384-dimensional embeddings (`batch_size=1000` for GPU write-back) |
| **Graph Database** | Neo4j (`neo4j==5.28.3`) | Unique constraints on `Patient.id`, `ClinicalNote.id`, `MedicalEntity.name` |
| **Bulk Ingestion** | Cypher `LOAD CSV ... IN TRANSACTIONS` | `10,000` rows/tx (graph topology); `2,000` rows/tx (embedding import) |
| **Retrieval Counts** | Neo4j `LIMIT 3` (API) / `LIMIT 5` (Notebook) | Paired with live PubMed `esearch` + `efetch` (`retmax=3`, sorted by `pub date`) |
| **LLM Engine** | Groq `llama-3.3-70b-versatile` | `T=0.1` (entity extraction), `T=0.2` (clinical report), `T=0.3` (follow-up chat) |
| **Local Fallback / Demo** | Ollama (`llama3`) + Streamlit | Used in offline PoC & comparative demo (`app_demo.py`) |
| **Backend & Frontend** | FastAPI + Tailwind CSS + `vis-network` | Marked.js Markdown rendering & `html2pdf.js` report export |

---

## 📈 Evaluation & Ablation Results

### 1. Approach A (Raw Note → LLM) vs. Approach B (Graph-RAG → LLM)
Evaluated on MIMIC-IV case `10000032-DS-21` ([`evaluation_metrics.ipynb`](evaluation_metrics.ipynb)):

| Pipeline | BLEU Score | ROUGE-1 (F1) | Outcome |
| :--- | :---: | :---: | :--- |
| **Approach A** (Zero-Shot Raw Note) | `0.0380` | `0.4255` | Baseline unstructured output |
| **Approach B** (Knowledge Graph-RAG) | **`0.0497`** | **`0.4412`** | **+3.7% relative gain** in diagnostic information coverage |

### 2. Automated 6-Metric RAG Dashboard
Every report generated by `/analyze-patient` in [`backend/main.py`](backend/main.py) is scored in real time across six lexical/readability metrics:

1. **Factual Consistency** — Token overlap ratio between generated output and fused Neo4j + PubMed + patient context
2. **Answer Relevancy** — Query keyword coverage in the generated report
3. **Context Relevance** — Query keyword coverage in the retrieved Neo4j + PubMed context
4. **Lexical Diversity (TTR)** — Type-token ratio of the generated response
5. **BLEU Score** — Smoothed n-gram overlap against retrieved context
6. **Flesch Reading Ease** — Clinical readability score via `textstat`

*(Also includes a 4-way prompt ablation study across Zero-Shot, Persona, Chain-of-Thought, and Strict JSON templates in [`prompt_approaches.ipynb`](prompt_approaches.ipynb) and [`Evaluation_Report.html`](Evaluation_Report.html).)*

---

## 🖥️ Web Application Features

* **Hybrid Input Workspace:** Paste unstructured clinical notes directly or drag-and-drop `.txt` / `.csv` files ([`frontend/index.html`](frontend/index.html)).
* **6-Section Clinical Report:** Structured output covering *Patient Summary*, *Key Symptoms & Problems*, *Potential Diagnosis*, *Treatment & Recommendations*, *Relevance of Past Hospital History*, and clickable *PubMed PMID References*, exportable as PDF.
* **Follow-Up Consult Chat (`POST /chat`):** Context-grounded doctor Q&A anchored to the active patient record and retrieved literature.
* **Live Knowledge Graph Explorer (`GET /graph-data`):** Interactive `vis-network` graph rendering recent `Patient` ↔ `MedicalEntity` connections directly from Neo4j.

---

## 📂 Repository Structure

```text
├── backend/
│   ├── main.py                      # FastAPI server (/analyze-patient, /chat, /graph-data)
│   └── split_csv.py                 # Generates sample patient .txt files from mtsamples.csv
├── frontend/
│   └── index.html                   # Single-page clinical dashboard (Tailwind, Marked, Vis.js, html2pdf)
├── unified_preprocessing.ipynb      # Chunked regex cleaning of MIMIC-IV discharge & radiology notes
├── approach_B_biobert_RU.ipynb      # Full-scale GPU NER, Neo4j ingestion, 384-d embeddings, Hybrid RAG
├── approach_A_baseline_RU.ipynb     # Groq Llama-3.3-70B baseline & prompt ablation notebook
├── approach_B_biobert.ipynb         # Single-note BioBERT NER prototype
├── approach_B_knowledge_graph.ipynb # Single-note Neo4j graph construction prototype
├── prompt_approaches.ipynb          # 4-prompt ablation (PCTF, Zero-Shot, CoT, Strict JSON)
├── evaluation_metrics.ipynb         # Quantitative BLEU / ROUGE-1 comparison (Approach A vs. B)
├── app_demo.py                      # Streamlit side-by-side demo (Ollama Llama-3 vs. Neo4j Graph-RAG)
├── Evaluation_Report.html           # Rendered prompt ablation comparison table
└── requirements.txt                 # Core Python dependencies
```

---

## 🚀 Quick Start

### Prerequisites
* Python **3.9+**
* Running **Neo4j** instance (`bolt://localhost:7687`)
* **Groq API Key** and optional **NCBI Entrez API Key**

### 1. Clone & Install Dependencies

```bash
git clone <your-repo-url>
cd Diagonistioc_odyssey_project

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install fastapi uvicorn groq biopython nltk textstat python-dotenv sentence-transformers
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
NEO4J_PASSWORD=your_neo4j_password
ENTREZ_API_KEY=your_ncbi_entrez_api_key
```

### 3. Start the Backend API

```bash
cd backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Download NLTK tokenizer data on first run if needed:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 4. Launch the Frontend

Open `frontend/index.html` directly in your browser (or serve it with `python -m http.server 5500` from `frontend/`), paste a clinical note or drop a `.txt` file, and click **Execute AI Analysis**.

*(Optional)* To run the local Ollama + Neo4j comparison UI instead:
```bash
streamlit run app_demo.py
```

---

## 🔒 Data Privacy & Clinical Disclaimer

* **Dataset Privacy:** Raw MIMIC-IV datasets (`citi data/`), extracted CSVs (`*.csv`, `*.gz`), and `.env` credentials are excluded via `.gitignore` in accordance with PhysioNet credentialed data usage rules.
* **Research Use Only:** Diagnostic Odyssey is a **Clinical Decision Support System (CDSS) prototype** built for research and educational evaluation. It does not replace physician judgment and must not be used for autonomous clinical diagnosis or treatment.
