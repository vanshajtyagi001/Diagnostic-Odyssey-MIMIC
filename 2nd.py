html_content = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Chapter 1</title>
    <style>
        body { font-family: 'Times New Roman', Times, serif; line-height: 1.6; margin: 40px; }
        h1 { text-align: center; }
        h3 { margin-top: 20px; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; font-family: Arial, sans-serif; font-size: 11pt; }
        th, td { border: 1px solid #000; padding: 8px; text-align: left; vertical-align: top; }
        th { background-color: #f2f2f2; }
        ul { margin-top: 0; padding-left: 20px; }
    </style>
</head>
<body>

<h1>CHAPTER 1<br>INTRODUCTION</h1>

<h3>1.1 Background</h3>
<p>The modern healthcare system generates an unprecedented volume of clinical data daily. It is estimated that nearly 80% of medical data remains trapped in unstructured formats, such as typed clinical notes, discharge summaries, and patient histories. For medical professionals, synthesizing this vast amount of unstructured text to reach a precise diagnosis is highly time-consuming and cognitively demanding.</p>

<p>While the advent of Artificial Intelligence—specifically Large Language Models (LLMs)—has introduced new possibilities for automating clinical documentation, standard generative AI poses a severe risk in healthcare. Traditional LLMs act as "black boxes" and are prone to "hallucinations" (generating plausible but factually incorrect medical advice) because they lack a persistent, grounded memory of local hospital records and verified global literature.</p>

<p>To bridge this gap, modern enterprise architectures are moving towards <b>Retrieval-Augmented Generation (RAG)</b> combined with <b>Knowledge Graphs</b>. By mapping patient data into non-linear, interconnected graph databases (like Neo4j) and cross-referencing it with real-time, peer-reviewed biomedical literature (like PubMed), AI can be constrained to answer only based on verified facts. This paradigm shift from <i>generative guessing</i> to <i>retrieval-based reasoning</i> forms the technological backbone of the "Diagnostic Odyssey" project.</p>

<h3>1.2 Problem Statement</h3>
<p>The primary problem addressed by this project is the <b>fragmentation of patient data and the inherent unreliability of standard generative AI in clinical diagnostic settings.</b></p>
<p>Currently, when assessing a patient, physicians must manually parse unstructured text files and rely on human memory to connect current symptoms with rare diseases, past similar hospital cases, or recent global research. This manual process is susceptible to fatigue-based errors and subjective biases. Conversely, simply feeding this data into a standard AI chatbot is unsafe, as the AI cannot provide transparent source citations, calculate its own factual consistency, or actively learn from the hospital's evolving patient network.</p>
<p>Therefore, there is a critical need for an automated, enterprise-grade system capable of extracting core medical entities, connecting them to historical records, fusing them with global literature, and evaluating its own generated clinical reports using mathematical NLP metrics.</p>

<h3>1.3 Scope</h3>
<p>To ensure the project remains focused, rigorous, and achievable, the scope of Diagnostic Odyssey is clearly defined by the following inclusions and exclusions:</p>
<p><b>In-Scope (What the project does):</b></p>
<ul>
    <li>Ingestion and preprocessing of unstructured, text-based clinical notes.</li>
    <li><b>Highly accurate extraction of medical entities (symptoms, diseases) utilizing the specialized BioBERT model.</b></li>
    <li>Construction and dynamic updating of a local Neo4j Knowledge Graph to map relationships between patients and extracted entities.</li>
    <li>Generation of strictly formatted clinical reports using Llama-3 driven by graph embeddings.</li>
    <li>Mathematical evaluation of AI outputs using NLP metrics.</li>
</ul>

<p><b>Out-of-Scope (What the project does not do):</b></p>
<ul>
    <li><b>No Autonomous Prescription:</b> The system is designed strictly as a "Clinical Decision Support System" (CDSS). It does not autonomously prescribe medication or override a human physician's judgment.</li>
    <li><b>No Medical Imaging:</b> Exclusively focused on Natural Language Processing (NLP) and text-based medical records.</li>
</ul>

<h3>1.4 Brief Description of the Solution Approach</h3>
<p>Diagnostic Odyssey implements a comprehensive, end-to-end AI pipeline designed to extract, connect, and evaluate medical intelligence from raw text. As per our system architecture, the solution approach is divided into the following sequential phases:</p>
<ol>
    <li><b>Data Ingestion & Preprocessing:</b> Raw unstructured clinical text undergoes rigorous preprocessing to remove noise and standardize medical abbreviations.</li>
    <li><b>BioBERT Entity Extraction:</b> To ensure high clinical accuracy, we utilize <b>BioBERT</b>. Pre-trained on large-scale biomedical corpora (like PubMed abstracts), it accurately identifies and extracts critical medical entities such as diseases and symptoms.</li>
    <li><b>Knowledge Graph Creation (Neo4j):</b> The extracted entities are mapped into a structured Neo4j Graph Database. The system creates dynamic relationships between patient nodes and medical entity nodes, forming a robust local hospital memory.</li>
    <li><b>Embedding & Llama-3 Generation (Graph-RAG):</b> The structured graph data is converted into vector embeddings. These embeddings, combined with global literature, are fed into the <b>Llama-3</b> model, which synthesizes the knowledge to generate the final, strictly formatted clinical diagnostic report.</li>
</ol>

<h3>1.5 Prompt Engineering Ablation Study</h3>
<p>To scientifically validate our choice of prompt for the Llama-3 generation engine, we conducted an ablation study using the extracted Graph Entities (Approach B). We tested four different prompt architectures to determine which yielded the highest factual consistency and structured output. The results dictate our selection of the "PCTF Prompt" for the final production environment.</p>

<table>
    <thead>
        <tr>
            <th>Prompt Style</th>
            <th>Input Prompt Template</th>
            <th>Approach B (Graph Entities -> Llama-3)</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><b>1. The Perfect PCTF Prompt</b><br><i>(Used in Project)</i></td>
            <td><code>Act as a Senior Diagnostician. Base reasoning ONLY on these graph markers: {graph_data}. Identify the primary disease and assess rare risks. Output strictly as a bulleted list.</code></td>
            <td><b>Primary Disease:</b><br>&bull; Hepatitis C Virus (HCV) Cirrhosis<br><b>Other Conditions:</b><br>&bull; Portal Hypertension & Ascites<br>&bull; HIV (on ART)<br><b>Rare Risks:</b><br>&bull; Portosystemic Encephalopathy... <i>[truncated]</i></td>
        </tr>
        <tr>
            <td><b>2. The Zero-Shot Prompt</b><br><i>(Minimalist)</i></td>
            <td><code>What is the diagnosis for this patient based on these verified graph entities?<br><br>{graph_data}</code></td>
            <td>Based on the provided graph entities, the diagnosis for the patient is Hepatitis C (HCV) and Cirrhosis, complicated by Portal Hypertension and Ascites...</td>
        </tr>
        <tr>
            <td><b>3. Chain-of-Thought (COT)</b><br><i>(Step-by-Step)</i></td>
            <td><code>Review these verified graph entities: {graph_data}. Think step-by-step. First, analyze findings. Second, correlate diseases.</code></td>
            <td>Step 1: Analyze findings. Graph shows HCV, Cirrhosis, Ascites.<br>Step 2: Correlate diseases. HCV causes cirrhosis...<br>Final Diagnosis: HCV Cirrhosis.</td>
        </tr>
        <tr>
            <td><b>4. Strict JSON Prompt</b><br><i>(For Backend API)</i></td>
            <td><code>Diagnose using ONLY these graph entities: {graph_data}. Return output strictly in JSON format.</code></td>
            <td><code>{<br> "Diagnosis": "HCV Cirrhosis",<br> "Symptoms_Found": ["Ascites"],<br> "Confidence_Level": 0.95<br>}</code></td>
        </tr>
    </tbody>
</table>

</body>
</html>
"""

with open('Diagnostic_Odyssey_Chapter1.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("File created successfully.")