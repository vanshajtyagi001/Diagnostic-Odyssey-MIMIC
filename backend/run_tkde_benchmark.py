"""Standalone, reproducible IEEE TKDE Section 4 benchmark script.

Reuses the exact Neo4j traversal, NCBI PubMed E-utilities retrieval, Groq LLM
prompting, and 6-metric evaluation logic from backend/main.py without modifying
any existing application files.
"""

import argparse
import csv
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nltk
import numpy as np
import pandas as pd
import textstat
from Bio import Entrez
from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError
from neo4j import GraphDatabase
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
TEST_PATIENTS_DIR = BACKEND_DIR / "test_patients"
MTSAMPLES_CSV = PROJECT_ROOT / "mtsamples.csv"
EVAL_NOTEBOOK = PROJECT_ROOT / "evaluation_metrics.ipynb"

RAW_CSV_PATH = BACKEND_DIR / "tkde_benchmark_raw.csv"
OUTPUTS_JSON_PATH = BACKEND_DIR / "tkde_benchmark_outputs.json"
SUMMARY_MD_PATH = BACKEND_DIR / "tkde_benchmark_summary.md"

DEFAULT_PRIMARY_MODEL = "llama-3.3-70b-versatile"
DEFAULT_COMPACT_MODEL = "llama-3.1-8b-instant"


def ensure_nltk_data() -> None:
    """Ensure required NLTK punkt tokenizers are available."""
    for res in ("tokenizers/punkt", "tokenizers/punkt_tab"):
        try:
            nltk.data.find(res)
        except LookupError:
            pkg = res.split("/")[-1]
            nltk.download(pkg, quiet=True)


def natural_patient_key(path: Path) -> Tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 0, path.name)


def load_test_patients(limit: int = 20) -> List[Dict[str, str]]:
    """Select N deterministically sorted non-empty patient .txt files and map specialty."""
    mts_specialties: Dict[int, str] = {}
    if MTSAMPLES_CSV.exists():
        df_mts = pd.read_csv(MTSAMPLES_CSV).dropna(subset=["transcription"]).reset_index(drop=True)
        for idx, row in df_mts.iterrows():
            mts_specialties[idx + 1] = str(row["medical_specialty"]).strip()

    candidates = sorted(TEST_PATIENTS_DIR.glob("*.txt"), key=natural_patient_key)
    selected: List[Dict[str, str]] = []
    for path in candidates:
        raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            continue
        match = re.search(r"(\d+)", path.stem)
        idx_num = int(match.group(1)) if match else -1
        specialty = mts_specialties.get(idx_num, "")
        if not specialty:
            first_line = raw_text.splitlines()[0] if raw_text else ""
            if first_line.lower().startswith("category:"):
                specialty = first_line.split(":", 1)[1].strip()
            else:
                specialty = "Unknown"
        selected.append(
            {
                "filename": path.name,
                "specialty": specialty,
                "patient_text": raw_text,
            }
        )
        if len(selected) >= limit:
            break
    return selected


def fetch_neo4j_context(driver: Any, disease_name: str) -> Tuple[str, int]:
    """Exact Neo4j Cypher traversal (LIMIT 3) matching backend/main.py."""
    query = """
    MATCH (p:Patient)-[:HAS_NOTE]->(n:ClinicalNote)-[:MENTIONS]->(e:MedicalEntity)
    WHERE toLower(e.name) CONTAINS toLower($disease_name)
    RETURN p.id AS PatientID, n.description AS Description
    LIMIT 3
    """
    with driver.session() as session:
        result = list(session.run(query, disease_name=disease_name))
        records = [f"Past Patient {r['PatientID']}: {r['Description']}" for r in result]
        if records:
            return "\n".join(records), len(records)
        return f"No past local patients found for {disease_name} in Graph.", 0


def fetch_pubmed_context(disease_name: str) -> Tuple[str, int]:
    """Exact NCBI PubMed ESearch + EFetch (retmax=3, sort='pub date') matching backend/main.py."""
    try:
        handle = Entrez.esearch(
            db="pubmed",
            term=f"{disease_name}[Title/Abstract]",
            retmax=3,
            sort="pub date",
        )
        record = Entrez.read(handle)
        handle.close()
        id_list = record.get("IdList", [])
        if not id_list:
            return "", 0
        handle = Entrez.efetch(db="pubmed", id=id_list, retmode="xml")
        papers = Entrez.read(handle)
        handle.close()
        articles = papers.get("PubmedArticle", [])
        formatted = "\n".join(
            [
                f"PMID-{p['MedlineCitation']['PMID']}: {p['MedlineCitation']['Article']['ArticleTitle']}"
                for p in articles
            ]
        )
        return formatted, len(articles)
    except Exception as exc:
        print(f"  [PubMed Warning] {disease_name}: {exc}")
        return "", 0


def call_groq_with_backoff(
    client: Groq,
    model: str,
    prompt: str,
    temperature: float,
    min_sleep_s: float = 1.8,
    max_retries: int = 5,
) -> Tuple[str, float]:
    """Call Groq chat completions with exponential backoff and polite post-call sleep.

    Returns (content, api_elapsed_seconds) excluding polite post-call sleep.
    """
    delay = 2.0
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=model,
                temperature=temperature,
            )
            elapsed_s = time.perf_counter() - t0
            content = resp.choices[0].message.content or ""
            if min_sleep_s > 0:
                time.sleep(min_sleep_s)
            return content, elapsed_s
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            is_retryable = (
                isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError))
                or "429" in msg
                or "rate" in msg
                or "timeout" in msg
                or "timed out" in msg
                or "connection" in msg
                or "503" in msg
                or "502" in msg
                or "500" in msg
            )
            if not is_retryable or attempt == max_retries - 1:
                raise
            wait_s = delay * (2 ** attempt)
            print(f"  [Groq Retry] {model} attempt {attempt + 1}/{max_retries} sleeping {wait_s:.1f}s ({exc})")
            time.sleep(wait_s)
    raise RuntimeError(f"Groq call failed after retries: {last_err}")


def build_report_prompt(total_context: str) -> str:
    """Exact diagnostic report prompt from backend/main.py."""
    return f"""Act as an Expert Clinical AI. Analyze this patient's data comprehensively. 
        
        OUTPUT FORMAT (You MUST use STRICT Markdown EXACTLY as shown below):
        
        ### 1. Patient Summary
        [Write a detailed summary here on this new line]

        ### 2. Key Symptoms & Problems
        * [Symptom 1]
        * [Symptom 2]

        ### 3. Potential Diagnosis
        [Write the detailed diagnosis reasoning here on this new line]

        ### 4. Treatment & Recommendations
        * [Treatment step 1]
        * [Treatment step 2]

        ### 5. Relevance of Past Hospital History
        [Write the relevance here on this new line]

        ### 6. Global Literature & References
        * [PMID-XXXXX](https://pubmed.ncbi.nlm.nih.gov/XXXXX/) - [Brief description]
        
        Context provided:
        {total_context}"""


def compute_rouge1_f1(reference: str, hypothesis: str) -> float:
    """Compute ROUGE-1 F1 via rouge_score if installed, else exact unigram F1."""
    if not reference.strip() or not hypothesis.strip():
        return 0.0
    if rouge_scorer is not None:
        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
        return float(scorer.score(reference, hypothesis)["rouge1"].fmeasure)
    ref_tokens = nltk.word_tokenize(reference.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    if not ref_tokens or not hyp_tokens:
        return 0.0
    from collections import Counter

    ref_counts = Counter(ref_tokens)
    hyp_counts = Counter(hyp_tokens)
    overlap = sum((ref_counts & hyp_counts).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(hyp_tokens)
    rec = overlap / len(ref_tokens)
    return 2 * prec * rec / (prec + rec)


def evaluate_output(
    y_hat: str,
    c_dual: str,
    own_retrieved_ctx: str,
    own_prompt_ctx: str,
    full_ref_ctx: str,
    query: str,
    is_standalone: bool = False,
) -> Dict[str, float]:
    """Compute all requested metrics using backend/main.py's exact tokenization & formulas."""
    ans_w = set(nltk.word_tokenize(y_hat.lower())) if y_hat else set()
    dual_w = set(nltk.word_tokenize(c_dual.lower())) if c_dual else set()
    own_ret_w = set(nltk.word_tokenize(own_retrieved_ctx.lower())) if own_retrieved_ctx else set()
    own_prompt_w = set(nltk.word_tokenize(own_prompt_ctx.lower())) if own_prompt_ctx else set()
    q_w = set(nltk.word_tokenize(query.lower())) if query else set()

    fc_dual = (len(ans_w & dual_w) / len(ans_w)) if ans_w else 0.0
    fc_own = (len(ans_w & own_ret_w) / len(ans_w)) if (ans_w and own_ret_w) else 0.0
    ar = min(len(ans_w & q_w) / len(q_w), 1.0) if q_w else 0.0
    if is_standalone:
        cr = 0.0
    else:
        cr = min(len(own_ret_w & q_w) / len(q_w), 1.0) if q_w else 0.0

    tokens = nltk.word_tokenize(y_hat) if y_hat else []
    ld = (len(set(tokens)) / len(tokens)) if tokens else 0.0

    smoothie = SmoothingFunction().method1
    bleu = (
        sentence_bleu([list(own_prompt_w)], list(ans_w), smoothing_function=smoothie)
        if own_prompt_w and ans_w
        else 0.0
    )
    rouge1_f1 = compute_rouge1_f1(full_ref_ctx, y_hat)
    try:
        fre = float(textstat.flesch_reading_ease(y_hat))
    except Exception:
        fre = 0.0

    return {
        "FC_dual": round(fc_dual, 4),
        "FC_own": round(fc_own, 4),
        "AR": round(ar, 4),
        "CR": round(cr, 4),
        "LD": round(ld, 4),
        "BLEU": round(bleu, 4),
        "ROUGE1_F1": round(rouge1_f1, 4),
        "FRE": round(fre, 2),
        "word_count": float(len(y_hat.split())),
    }


def resolve_groq_models(
    client: Groq,
    requested_primary: str,
    requested_compact: str,
    allow_fallback: bool,
) -> Tuple[str, str, List[str]]:
    """Verify active Groq models via client.models.list()."""
    active_ids = sorted([m.id for m in client.models.list().data])

    primary_model = requested_primary
    if primary_model not in active_ids:
        if not allow_fallback:
            raise RuntimeError(
                f"Requested primary Groq model '{primary_model}' is NOT active in client.models.list(). "
                f"Active models: {active_ids}. Pass --primary-model <id> or --allow-model-fallback to select an active model."
            )
        for cand in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"):
            if cand in active_ids:
                primary_model = cand
                break

    compact_model = requested_compact
    if compact_model not in active_ids:
        # Pick closest active compact general-purpose model (prefer 131K-ctx family sibling over 4K-ctx allam)
        for cand in ("llama-3.1-8b-instant", "llama3-8b-8192", "gemma2-9b-it", "openai/gpt-oss-20b", "allam-2-7b"):
            if cand in active_ids:
                compact_model = cand
                break
        if compact_model not in active_ids:
            raise RuntimeError(f"No compact fallback Groq model found in active models: {active_ids}")

    return primary_model, compact_model, active_ids


def notebook_sanity_check() -> Dict[str, Any]:
    """Run exact evaluation_metrics.ipynb calculation and return BLEU and ROUGE-1 F1 values."""
    if not EVAL_NOTEBOOK.exists():
        return {"error": f"{EVAL_NOTEBOOK} not found"}
    nb = json.loads(EVAL_NOTEBOOK.read_text(encoding="utf-8"))
    source_code = "".join(nb["cells"][0]["source"])
    # Execute cleanly in an isolated namespace to capture exact variables
    ns: Dict[str, Any] = {}
    exec(compile(source_code, str(EVAL_NOTEBOOK), "exec"), ns)
    return {
        "approach_A_BLEU": float(ns["bleu_a"]),
        "approach_A_ROUGE1_F1": float(ns["rouge_a"]["rouge1"].fmeasure),
        "approach_B_BLEU": float(ns["bleu_b"]),
        "approach_B_ROUGE1_F1": float(ns["rouge_b"]["rouge1"].fmeasure),
        "rouge1_relative_gain_pct": float(ns["rouge_improvement"]),
    }


def format_mean_std(series: pd.Series, decimals: int = 4) -> str:
    mean_v = float(series.mean())
    std_v = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"


def compute_paired_stats(
    df: pd.DataFrame, proposed_name: str, baseline_names: List[str], metrics: List[str]
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    prop_df = df[df["system"] == proposed_name].sort_values("filename")

    for base in baseline_names:
        base_df = df[df["system"] == base].sort_values("filename")
        merged = pd.merge(prop_df, base_df, on="filename", suffixes=("_prop", "_base"))
        for metric in metrics:
            x = merged[f"{metric}_prop"].to_numpy(dtype=float)
            y = merged[f"{metric}_base"].to_numpy(dtype=float)
            diff = x - y
            mean_diff = float(np.mean(diff))
            if scipy_stats is None:
                wilcox_p = "scipy_unavailable"
                t_p = "scipy_unavailable"
            else:
                if np.allclose(diff, 0.0):
                    wilcox_p = "1.0000 (all_zero_diff)"
                    t_p = "1.0000 (all_zero_diff)"
                else:
                    try:
                        _, wp = scipy_stats.wilcoxon(x, y, zero_method="wilcox")
                        wilcox_p = f"{float(wp):.4e}" if wp < 0.001 else f"{float(wp):.4f}"
                    except Exception as exc:
                        wilcox_p = f"err:{exc}"
                    try:
                        _, tp = scipy_stats.ttest_rel(x, y)
                        t_p = (
                            "nan"
                            if math.isnan(float(tp))
                            else (f"{float(tp):.4e}" if tp < 0.001 else f"{float(tp):.4f}")
                        )
                    except Exception as exc:
                        t_p = f"err:{exc}"
            rows.append(
                {
                    "comparison": f"{proposed_name} vs {base}",
                    "metric": metric,
                    "mean_diff": f"{mean_diff:+.4f}",
                    "wilcoxon_p": wilcox_p,
                    "paired_t_p": t_p,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TKDE Section 4 Benchmark")
    parser.add_argument("--n", type=int, default=20, help="Number of unseen MTSamples notes")
    parser.add_argument("--primary-model", type=str, default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--compact-model", type=str, default=DEFAULT_COMPACT_MODEL)
    parser.add_argument(
        "--allow-model-fallback",
        action="store_true",
        help="Allow fallback if requested primary model is not active on Groq",
    )
    parser.add_argument("--sleep", type=float, default=1.8, help="Polite sleep between Groq calls (s)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing tkde_benchmark_raw.csv and tkde_benchmark_outputs.json",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Generate summary report from existing completed patients without new API calls",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    ensure_nltk_data()

    groq_api_key = os.environ.get("GROQ_API_KEY")
    neo4j_password = os.environ.get("NEO4J_PASSWORD")
    if not groq_api_key or not neo4j_password:
        raise RuntimeError("Missing GROQ_API_KEY or NEO4J_PASSWORD in environment / .env")

    Entrez.email = os.environ.get("ENTREZ_EMAIL", "vanshaj.533@gmail.com")
    Entrez.api_key = os.environ.get("ENTREZ_API_KEY")

    groq_client = Groq(api_key=groq_api_key, timeout=120.0)
    primary_model, compact_model, active_models = resolve_groq_models(
        groq_client,
        args.primary_model,
        args.compact_model,
        args.allow_model_fallback,
    )
    print(f"[Model Check] Active Groq models: {active_ids_str(active_models)}")
    print(f"[Model Check] Primary (70B/Large) model: {primary_model}")
    print(f"[Model Check] Compact (8B/Small) model:  {compact_model}")

    neo4j_driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", neo4j_password))
    with neo4j_driver.session() as s:
        s.run("RETURN 1").single()
    print("[Neo4j Check] Connected to bolt://localhost:7687")

    patients = load_test_patients(limit=args.n)
    print(f"[Dataset] Loaded {len(patients)} unseen MTSamples notes.")

    systems = [
        ("B1_Standalone_70B", primary_model, "standalone"),
        ("B2_PubMed_Only_70B", primary_model, "pubmed_only"),
        ("B3_Graph_Only_70B", primary_model, "graph_only"),
        ("B4_DualContext_8B", compact_model, "dual"),
        ("Proposed_Diagnostic_Odyssey_70B", primary_model, "dual"),
    ]

    csv_fields = [
        "filename",
        "specialty",
        "q_cond",
        "neo4j_hits",
        "pubmed_hits",
        "t_extract_s",
        "t_neo4j_s",
        "t_pubmed_s",
        "system",
        "model_id",
        "t_llm_s",
        "t_eval_s",
        "t_total_s",
        "FC_dual",
        "FC_own",
        "AR",
        "CR",
        "LD",
        "BLEU",
        "ROUGE1_F1",
        "FRE",
        "word_count",
    ]
    raw_rows: List[Dict[str, Any]] = []
    outputs_archive: List[Dict[str, Any]] = []
    completed_filenames: set = set()

    if args.resume and RAW_CSV_PATH.exists() and OUTPUTS_JSON_PATH.exists():
        outputs_archive = json.loads(OUTPUTS_JSON_PATH.read_text(encoding="utf-8"))
        completed_filenames = {rec["filename"] for rec in outputs_archive if len(rec.get("systems", {})) == len(systems)}
        existing_df = pd.read_csv(RAW_CSV_PATH)
        existing_df = existing_df[existing_df["filename"].isin(completed_filenames)]
        raw_rows = existing_df.to_dict(orient="records")
        with open(RAW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in raw_rows:
                writer.writerow(r)
        print(f"[Resume] Loaded {len(completed_filenames)} completed patients: {sorted(completed_filenames)}")
    else:
        with open(RAW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()

    try:
        if args.summarize_only:
            if not (RAW_CSV_PATH.exists() and OUTPUTS_JSON_PATH.exists()):
                raise RuntimeError("Cannot run --summarize-only without existing raw CSV and outputs JSON.")
            outputs_archive = json.loads(OUTPUTS_JSON_PATH.read_text(encoding="utf-8"))
            completed_filenames = {
                rec["filename"] for rec in outputs_archive if len(rec.get("systems", {})) == len(systems)
            }
            raw_rows = pd.read_csv(RAW_CSV_PATH)
            raw_rows = raw_rows[raw_rows["filename"].isin(completed_filenames)].to_dict(orient="records")
            print(f"[Summarize Only] Using {len(completed_filenames)} completed patients.")
        else:
            for idx, p in enumerate(patients, 1):
                fname = p["filename"]
                spec = p["specialty"]
                ptext = p["patient_text"]
                if fname in completed_filenames:
                    print(f"\n[{idx}/{len(patients)}] Skipping {fname} (already completed).")
                    continue
                print(f"\n[{idx}/{len(patients)}] Processing {fname} ({spec})...")

                # Reuse cached patient retrieval if partially saved
                existing_rec = next((r for r in outputs_archive if r["filename"] == fname), None)
                if existing_rec and existing_rec.get("q_cond"):
                    q_cond = existing_rec["q_cond"]
                    c_local = existing_rec["c_local"]
                    c_global = existing_rec["c_global"]
                    neo4j_hits = int(existing_rec["neo4j_hits"])
                    pubmed_hits = int(existing_rec["pubmed_hits"])
                    t_extract_s = float(existing_rec["t_extract_s"])
                    t_neo4j_s = float(existing_rec["t_neo4j_s"])
                    t_pubmed_s = float(existing_rec["t_pubmed_s"])
                    patient_record = existing_rec
                    print(f"  [Resume Cache] Reusing q_cond='{q_cond}', neo4j_hits={neo4j_hits}, pubmed_hits={pubmed_hits}")
                else:
                    # Step 1: Condition extraction
                    extract_prompt = (
                        "Reply ONLY with the primary disease or medical condition in this text (1-3 words). "
                        f"Do not say anything else: {ptext[:1000]}"
                    )
                    q_cond_raw, t_extract_s = call_groq_with_backoff(
                        groq_client, primary_model, extract_prompt, temperature=0.1, min_sleep_s=args.sleep
                    )
                    q_cond = q_cond_raw.strip()

                    # Step 2: Neo4j traversal (LIMIT 3)
                    t0 = time.perf_counter()
                    c_local, neo4j_hits = fetch_neo4j_context(neo4j_driver, q_cond)
                    t_neo4j_s = time.perf_counter() - t0

                    # Step 3: PubMed retrieval (retmax=3)
                    t0 = time.perf_counter()
                    c_global, pubmed_hits = fetch_pubmed_context(q_cond)
                    t_pubmed_s = time.perf_counter() - t0
                    time.sleep(0.4)

                    patient_record = {
                        "filename": fname,
                        "specialty": spec,
                        "q_cond": q_cond,
                        "neo4j_hits": neo4j_hits,
                        "pubmed_hits": pubmed_hits,
                        "t_extract_s": round(t_extract_s, 4),
                        "t_neo4j_s": round(t_neo4j_s, 4),
                        "t_pubmed_s": round(t_pubmed_s, 4),
                        "c_local": c_local,
                        "c_global": c_global,
                        "systems": {},
                    }
                    outputs_archive.append(patient_record)
                    OUTPUTS_JSON_PATH.write_text(json.dumps(outputs_archive, indent=2), encoding="utf-8")

                c_dual = f"{c_local}\n{c_global}".strip()
                full_ref_ctx = f"{ptext}\n{c_dual}"
                eval_query = f"Diagnosis and treatment for {q_cond}"

                print(
                    f"  q_cond='{q_cond}' | neo4j_hits={neo4j_hits} ({t_neo4j_s:.2f}s) | "
                    f"pubmed_hits={pubmed_hits} ({t_pubmed_s:.2f}s)"
                )

                for sys_name, model_id, mode in systems:
                    if sys_name in patient_record["systems"]:
                        print(f"    -> Skipping {sys_name} (already saved).")
                        continue

                    if mode == "standalone":
                        prompt_ctx = f"Current Patient:\n{ptext}"
                        own_ret_ctx = ptext
                        is_standalone = True
                        retrieval_time_s = 0.0
                    elif mode == "pubmed_only":
                        prompt_ctx = f"Current Patient:\n{ptext}\n\nGlobal Literature:\n{c_global}"
                        own_ret_ctx = c_global
                        is_standalone = False
                        retrieval_time_s = t_extract_s + t_pubmed_s
                    elif mode == "graph_only":
                        prompt_ctx = f"Current Patient:\n{ptext}\n\nPast Hospital Graph History:\n{c_local}"
                        own_ret_ctx = c_local
                        is_standalone = False
                        retrieval_time_s = t_extract_s + t_neo4j_s
                    else:
                        prompt_ctx = (
                            f"Current Patient:\n{ptext}\n\nPast Hospital Graph History:\n{c_local}"
                            f"\n\nGlobal Literature:\n{c_global}"
                        )
                        own_ret_ctx = c_dual
                        is_standalone = False
                        retrieval_time_s = t_extract_s + t_neo4j_s + t_pubmed_s

                    report_prompt = build_report_prompt(prompt_ctx)

                    y_hat, t_llm_s = call_groq_with_backoff(
                        groq_client, model_id, report_prompt, temperature=0.2, min_sleep_s=args.sleep
                    )

                    t0 = time.perf_counter()
                    metrics = evaluate_output(
                        y_hat=y_hat,
                        c_dual=c_dual,
                        own_retrieved_ctx=own_ret_ctx,
                        own_prompt_ctx=prompt_ctx,
                        full_ref_ctx=full_ref_ctx,
                        query=eval_query,
                        is_standalone=is_standalone,
                    )
                    t_eval_s = time.perf_counter() - t0
                    t_total_s = retrieval_time_s + t_llm_s + t_eval_s

                    row = {
                        "filename": fname,
                        "specialty": spec,
                        "q_cond": q_cond,
                        "neo4j_hits": neo4j_hits,
                        "pubmed_hits": pubmed_hits,
                        "t_extract_s": round(t_extract_s, 4),
                        "t_neo4j_s": round(t_neo4j_s, 4),
                        "t_pubmed_s": round(t_pubmed_s, 4),
                        "system": sys_name,
                        "model_id": model_id,
                        "t_llm_s": round(t_llm_s, 4),
                        "t_eval_s": round(t_eval_s, 4),
                        "t_total_s": round(t_total_s, 4),
                        **metrics,
                    }
                    raw_rows.append(row)

                    with open(RAW_CSV_PATH, "a", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=csv_fields)
                        writer.writerow(row)

                    patient_record["systems"][sys_name] = {
                        "model_id": model_id,
                        "metrics": metrics,
                        "t_llm_s": round(t_llm_s, 4),
                        "t_eval_s": round(t_eval_s, 4),
                        "t_total_s": round(t_total_s, 4),
                        "output": y_hat,
                    }
                    OUTPUTS_JSON_PATH.write_text(json.dumps(outputs_archive, indent=2), encoding="utf-8")
                    print(
                        f"    -> {sys_name}: FC_dual={metrics['FC_dual']:.3f}, FC_own={metrics['FC_own']:.3f}, "
                        f"AR={metrics['AR']:.3f}, CR={metrics['CR']:.3f}, BLEU={metrics['BLEU']:.4f}, "
                        f"t_llm={t_llm_s:.2f}s"
                    )
    finally:
        neo4j_driver.close()

    df = pd.DataFrame(raw_rows)
    patient_df = df.drop_duplicates(subset=["filename"])
    specialties = sorted(patient_df["specialty"].unique().tolist())
    neo4j_ge1 = int((patient_df["neo4j_hits"] >= 1).sum())
    pubmed_ge1 = int((patient_df["pubmed_hits"] >= 1).sum())
    cond_list = [
        f"{r['filename']} ({r['specialty']}): `{r['q_cond']}` [Neo4j={int(r['neo4j_hits'])}, PubMed={int(r['pubmed_hits'])}]"
        for _, r in patient_df.iterrows()
    ]

    # Build 5 Markdown report sections
    lines: List[str] = []
    lines.append("## 1. Run Metadata & Sample Coverage")
    lines.append(f"- **Primary Model ID (B1, B2, B3, Proposed, Extraction):** `{primary_model}`")
    lines.append(f"- **Compact Model ID (B4):** `{compact_model}`")
    lines.append(f"- **Unseen Notes Evaluated ($N$):** `{len(patient_df)}`")
    lines.append(f"- **Specialties Covered ({len(specialties)}):** {', '.join(specialties)}")
    lines.append(f"- **Cases with $\\ge 1$ Neo4j Hit:** `{neo4j_ge1} / {len(patient_df)}`")
    lines.append(f"- **Cases with $\\ge 1$ PubMed Hit:** `{pubmed_ge1} / {len(patient_df)}`")
    lines.append("- **Extracted Primary Conditions (`q_cond`):**")
    for item in cond_list:
        lines.append(f"  - {item}")

    lines.append("\n## 2. Main Baseline Comparison Table (Mean ± Std across N={})".format(len(patient_df)))
    lines.append("| System | FC_dual | FC_own | AR | CR | LD | BLEU | ROUGE1_F1 | FRE | Avg_Words |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sys_name, _, _ in systems:
        sdf = df[df["system"] == sys_name]
        lines.append(
            "| {sys} | {fc_d} | {fc_o} | {ar} | {cr} | {ld} | {bleu} | {r1} | {fre} | {wc} |".format(
                sys=sys_name,
                fc_d=format_mean_std(sdf["FC_dual"], 4),
                fc_o=format_mean_std(sdf["FC_own"], 4),
                ar=format_mean_std(sdf["AR"], 4),
                cr=format_mean_std(sdf["CR"], 4),
                ld=format_mean_std(sdf["LD"], 4),
                bleu=format_mean_std(sdf["BLEU"], 4),
                r1=format_mean_std(sdf["ROUGE1_F1"], 4),
                fre=format_mean_std(sdf["FRE"], 2),
                wc=format_mean_std(sdf["word_count"], 1),
            )
        )

    lines.append("\n## 3. Paired Statistical Significance Table")
    lines.append("| Comparison | Metric | Mean Diff (Proposed - Baseline) | Wilcoxon p-value | Paired t-test p-value |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    stat_rows = compute_paired_stats(
        df,
        "Proposed_Diagnostic_Odyssey_70B",
        ["B1_Standalone_70B", "B2_PubMed_Only_70B", "B3_Graph_Only_70B", "B4_DualContext_8B"],
        ["FC_dual", "AR", "CR", "BLEU"],
    )
    for sr in stat_rows:
        lines.append(
            f"| {sr['comparison']} | {sr['metric']} | {sr['mean_diff']} | {sr['wilcoxon_p']} | {sr['paired_t_p']} |"
        )

    lines.append("\n## 4. Per-Stage Online Latency Table (Mean ± Std in seconds)")
    lines.append("| Stage / System | Latency (s) |")
    lines.append("| :--- | :---: |")
    lines.append(f"| Condition Extraction (`t_extract_s`) | {format_mean_std(patient_df['t_extract_s'], 3)} |")
    lines.append(f"| Neo4j Traversal (`t_neo4j_s`, LIMIT 3) | {format_mean_std(patient_df['t_neo4j_s'], 3)} |")
    lines.append(f"| PubMed Fetch (`t_pubmed_s`, retmax=3) | {format_mean_std(patient_df['t_pubmed_s'], 3)} |")
    for sys_name, _, _ in systems:
        sdf = df[df["system"] == sys_name]
        lines.append(f"| Groq Synthesis — {sys_name} (`t_llm_s`) | {format_mean_std(sdf['t_llm_s'], 3)} |")
    lines.append(f"| 6-Metric Audit (`t_eval_s`, across all runs) | {format_mean_std(df['t_eval_s'], 4)} |")
    for sys_name, _, _ in systems:
        sdf = df[df["system"] == sys_name]
        lines.append(f"| End-to-End Total — {sys_name} (`t_total_s`) | {format_mean_std(sdf['t_total_s'], 3)} |")

    lines.append("\n## 5. Notebook Sanity Check (`evaluation_metrics.ipynb`, Note `10000032-DS-21`)")
    nb_check = notebook_sanity_check()
    if "error" in nb_check:
        lines.append(f"- Error: {nb_check['error']}")
    else:
        lines.append(
            f"- **Approach A (Standard Baseline):** `BLEU = {nb_check['approach_A_BLEU']:.6f}` | "
            f"`ROUGE-1 (F1) = {nb_check['approach_A_ROUGE1_F1']:.6f}`"
        )
        lines.append(
            f"- **Approach B (Graph-Enhanced RAG):** `BLEU = {nb_check['approach_B_BLEU']:.6f}` | "
            f"`ROUGE-1 (F1) = {nb_check['approach_B_ROUGE1_F1']:.6f}` "
            f"(`+{nb_check['rouge1_relative_gain_pct']:.2f}%` relative gain)"
        )

    summary_md = "\n".join(lines) + "\n"
    SUMMARY_MD_PATH.write_text(summary_md, encoding="utf-8")
    print("\n" + "=" * 72)
    print(summary_md)
    print("=" * 72)
    print(f"Saved: {RAW_CSV_PATH}, {OUTPUTS_JSON_PATH}, {SUMMARY_MD_PATH}")


def active_ids_str(ids: List[str]) -> str:
    return ", ".join(ids)


if __name__ == "__main__":
    main()
