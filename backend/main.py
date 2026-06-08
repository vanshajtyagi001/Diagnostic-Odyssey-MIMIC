from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from neo4j import GraphDatabase
from Bio import Entrez
import nltk
import textstat
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import uuid
import os
from dotenv import load_dotenv
load_dotenv()

# --- 1. CREDENTIALS ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD") 
Entrez.email = "vanshaj.533@gmail.com"
Entrez.api_key = os.environ.get("ENTREZ_API_KEY") 

# --- 2. SETUP CLIENTS ---
groq_client = Groq(api_key=GROQ_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# --- 3. HELPER FUNCTIONS ---
def save_to_neo4j(text, disease):
    query = """
    MERGE (e:MedicalEntity {name: toLower($disease)})
    CREATE (p:Patient {id: $p_id})
    CREATE (n:ClinicalNote {description: $text, type: "Uploaded/Typed File"})
    MERGE (p)-[:HAS_NOTE]->(n)
    MERGE (n)-[:MENTIONS]->(e)
    """
    try:
        with driver.session() as session:
            session.run(query, disease=disease, p_id=str(uuid.uuid4())[:8], text=text[:500])
            print(f" Added new patient with '{disease}' to Knowledge Graph!")
    except Exception as e:
        print("Neo4j Save Error:", e)

def fetch_neo4j_context(disease_name):
    query = """
    MATCH (p:Patient)-[:HAS_NOTE]->(n:ClinicalNote)-[:MENTIONS]->(e:MedicalEntity)
    WHERE toLower(e.name) CONTAINS toLower($disease_name)
    RETURN p.id AS PatientID, n.description AS Description
    LIMIT 3
    """
    try:
        with driver.session() as session:
            result = session.run(query, disease_name=disease_name)
            records = [f"Past Patient {r['PatientID']}: {r['Description']}" for r in result]
            if records:
                return "\n".join(records)
            return f"No past local patients found for {disease_name} in Graph."
    except Exception as e:
        return f"Neo4j Fetch Error: {str(e)}"

def fetch_pubmed_context(disease_name):
    try:
        handle = Entrez.esearch(db="pubmed", term=f"{disease_name}[Title/Abstract]", retmax=3, sort="pub date")
        record = Entrez.read(handle)
        handle.close()
        id_list = record["IdList"]
        if not id_list: return ""
        handle = Entrez.efetch(db="pubmed", id=id_list, retmode="xml")
        papers = Entrez.read(handle)
        handle.close()
        return "\n".join([f"PMID-{p['MedlineCitation']['PMID']}: {p['MedlineCitation']['Article']['ArticleTitle']}" for p in papers['PubmedArticle']])
    except: 
        return ""

def calculate_metrics(ai_ans, context, query):
    ans_w = set(nltk.word_tokenize(ai_ans.lower())) if ai_ans else set()
    ctx_w = set(nltk.word_tokenize(context.lower())) if context else set()
    q_w = set(nltk.word_tokenize(query.lower())) if query else set()
    consistency = len(ans_w & ctx_w) / len(ans_w) if ans_w else 0
    relevancy = min(len(ans_w & q_w) / len(q_w), 1.0) if q_w else 0
    ctx_rel = min(len(ctx_w & q_w) / len(q_w), 1.0) if q_w else 0
    tokens = nltk.word_tokenize(ai_ans)
    diversity = len(set(tokens)) / len(tokens) if tokens else 0
    smoothie = SmoothingFunction().method1
    bleu = sentence_bleu([list(ctx_w)], list(ans_w), smoothing_function=smoothie) if ctx_w and ans_w else 0
    try: readability = textstat.flesch_reading_ease(ai_ans)
    except: readability = 0
    return {"factual_consistency": round(consistency, 2), "relevancy": round(relevancy, 2), "context_relevance": round(ctx_rel, 2), "lexical_diversity": round(diversity, 2), "bleu_score": round(bleu, 4), "flesch_reading_ease": round(readability, 1)}

# --- 4. DATA MODELS ---
class PatientInput(BaseModel):
    patient_text: str

class ChatInput(BaseModel):
    context: str
    question: str

# --- 5. FASTAPI APP SETUP ---
app = FastAPI(title="Diagnostic Odyssey Enterprise API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.post("/analyze-patient")
async def analyze_patient(data: PatientInput):
    try:
        patient_text = data.patient_text
        res_extract = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": f"Reply ONLY with the primary disease or medical condition in this text (1-3 words). Do not say anything else: {patient_text[:1000]}"}], 
            model="llama-3.3-70b-versatile", temperature=0.1
        )
        disease = res_extract.choices[0].message.content.strip()
        save_to_neo4j(patient_text, disease)
        
        local_data = fetch_neo4j_context(disease)
        global_data = fetch_pubmed_context(disease)
        total_context = f"Current Patient:\n{patient_text}\n\nPast Hospital Graph History:\n{local_data}\n\nGlobal Literature:\n{global_data}"
        
        report_prompt = f"""Act as an Expert Clinical AI. Analyze this patient's data comprehensively. 
        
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
        
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": report_prompt}], 
            model="llama-3.3-70b-versatile", temperature=0.2
        )
        ai_answer = response.choices[0].message.content
        metrics = calculate_metrics(ai_answer, total_context, f"Diagnosis and treatment for {disease}")
        
        return {"status": "success", "disease_detected": disease, "ai_report": ai_answer, "metrics": metrics, "raw_context": total_context}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat_with_report(data: ChatInput):
    try:
        chat_prompt = f"Background Context (Patient + Literature):\n{data.context}\n\nDoctor's Follow-up Question: {data.question}\n\nProvide a concise, direct medical answer based ONLY on the context."
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": chat_prompt}], model="llama-3.3-70b-versatile", temperature=0.3
        )
        return {"reply": response.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- NEW FEATURE: GRAPH VISUALIZATION ENDPOINT ---
@app.get("/graph-data")
async def get_graph_data():
    """Fetches nodes and edges from Neo4j to visualize on frontend"""
    query = """
    MATCH (p:Patient)-[:HAS_NOTE]->(:ClinicalNote)-[:MENTIONS]->(e:MedicalEntity)
    
    WITH p, e ORDER BY id(p) DESC LIMIT 25
    
    RETURN DISTINCT id(p) AS source_id, labels(p)[0] AS source_label, properties(p) AS source_props,
           "DIAGNOSED_WITH" AS rel_type,
           id(e) AS target_id, labels(e)[0] AS target_label, properties(e) AS target_props
    """
    nodes_dict = {}
    edges = []
    
    def get_label(lbl, props):
        if lbl == "MedicalEntity": return props.get("name", "Disease").capitalize()
        if lbl == "Patient": return f"Patient {props.get('id', '')}"
        if lbl == "ClinicalNote": return "Clinical Note"
        return lbl

    try:
        with driver.session() as session:
            result = session.run(query)
            for record in result:
                s_id = record["source_id"]
                s_lbl = record["source_label"]
                if s_id not in nodes_dict:
                    nodes_dict[s_id] = {"id": s_id, "label": get_label(s_lbl, record["source_props"]), "group": s_lbl}
                
                t_id = record["target_id"]
                t_lbl = record["target_label"]
                if t_id not in nodes_dict:
                    nodes_dict[t_id] = {"id": t_id, "label": get_label(t_lbl, record["target_props"]), "group": t_lbl}
                
                edges.append({"from": s_id, "to": t_id, "label": record["rel_type"]})
                
        return {"nodes": list(nodes_dict.values()), "edges": edges}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))