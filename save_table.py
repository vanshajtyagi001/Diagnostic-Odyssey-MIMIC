# A professional HTML Report Generator
html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Prompt Evaluation Results</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 30px; background-color: #f4f7f6; }
        h1 { text-align: center; color: #2c3e50; }
        p { text-align: center; color: #555; margin-bottom: 30px; }
        table { border-collapse: collapse; width: 100%; background-color: white; box-shadow: 0 4px 8px rgba(0,0,0,0.1); }
        th, td { border: 1px solid #dddddd; padding: 15px; text-align: left; vertical-align: top; white-space: pre-wrap; word-wrap: break-word; line-height: 1.5; }
        th { background-color: #2c3e50; color: white; font-size: 16px; }
        .col-prompt { width: 15%; font-weight: bold; background-color: #ecf0f1; }
        .col-input { width: 25%; background-color: #fafafa; font-style: italic; }
        .col-a { width: 30%; background-color: #fff4f4; border-left: 2px solid #e74c3c; } /* Light Red for Hallucination */
        .col-b { width: 30%; background-color: #f4fff4; border-left: 2px solid #2ecc71; } /* Light Green for Factual */
    </style>
</head>
<body>

    <h1>Llama-3 Prompt Evaluation Pipeline</h1>
    <p>Comparing Approach A (Raw Text) vs Approach B (Graph-RAG) using different prompting frameworks.</p>

    <table>
        <tr>
            <th>Prompt Style</th>
            <th>Input Prompt Template</th>
            <th> Approach A (Raw Text -> Llama-3)</th>
            <th> Approach B (Graph Entities -> Llama-3)</th>
        </tr>
        <tr>
            <td class="col-prompt">1. The Perfect PCTF Prompt<br><br><span style="font-weight:normal; font-size:12px;">(Strict & Structured)</span></td>
            <td class="col-input">Act as a Senior Diagnostician. [Analyze this raw clinical note / Base reasoning ONLY on these graph markers]: {data}. Identify the primary disease and assess any rare risks. Output your findings strictly as a bulleted list with clear headings.</td>
            <td class="col-a">Primary Disease:
• Cirrhosis (HCV-related): The patient has a history of hepatitis C virus cirrhosis...

Other Relevant Conditions:
• Ascites...
• HIV on ART...
• Co-occurring Conditions: COPD, Bipolar Disorder, PTSD.

Rare Risks:
• Portosystemic Encephalopathy
• Sepsis</td>
            <td class="col-b">Primary Disease:
* HCV (Hepatitis C Virus): Based on the presence of multiple Knowledge Graph markers...

Rare Risks:
* Adverse Drug Reactions
* Bleeding and Stenosis

Other Findings:
* Abnormal Lab Values
* Confusion and Vital Signs</td>
        </tr>
        <tr>
            <td class="col-prompt">2. The Zero-Shot Prompt<br><br><span style="font-weight:normal; font-size:12px;">(Minimalist/Lazy)</span></td>
            <td class="col-input">What is the diagnosis for this patient based on this [text / these symptoms]? {data}</td>
            <td class="col-a">Based on this text, the patient's diagnosis is:
1. Hepatitis C virus (HCV) cirrhosis
2. Ascites
3. Compensatory portal hypertension

Comorbidities:
4. HIV
5. COPD
6. Bipolar disorder
7. PTSD</td>
            <td class="col-b">Based on the provided symptoms, diagnoses can be made as follows:
1. Patient has Hepatitis C Virus (HCV) infection...
2. Patient also has Cirrhosis of the Liver (CI)...
3. Patient has adverse drug reactions...
16. Patient's diagnosis is likely Hepatitis C Virus infection with liver cirrhosis...</td>
        </tr>
        <tr>
            <td class="col-prompt">3. Chain-of-Thought (CoT) Prompt<br><br><span style="font-weight:normal; font-size:12px;">(Step-by-Step)</span></td>
            <td class="col-input">Review this [patient note / verified graph entities]: {data}. Think step-by-step. First, analyze/list findings. Second, correlate/eliminate diseases. Finally, provide the most likely diagnosis.</td>
            <td class="col-a">Abnormal Findings:
1. Worsening abdominal distension and pain
2. Ascites

Correlation to Potential Diseases:
1. Cirrhosis-related complications
2. Diabetic ketoacidosis
3. Inflammatory bowel disease

Most Likely Diagnosis:
Complicated Cirrhosis</td>
            <td class="col-b">Step 1: Analyze logical connections
1. Adverse drug reactions... 
2. Diseases/disorders...

Step 2: Eliminate common diseases...

Step 3: Provide the most likely diagnosis based on these markers
The most likely diagnosis is: Hepatitis C-related liver disease with complications from medication.</td>
        </tr>
        <tr>
            <td class="col-prompt">4. Strict JSON Prompt<br><br><span style="font-weight:normal; font-size:12px;">(For API/Backend)</span></td>
            <td class="col-input">[Extract diagnosis from text / Diagnose using ONLY these graph entities]: {data}. Return the output strictly in JSON format with exact keys: 'Diagnosis', 'Symptoms/Entities', and 'Confidence_Level'.</td>
            <td class="col-a">{
  "Diagnosis": "HCV Cirrhosis, Ascites",
  "Symptoms_Found": [
    "Worsening abdominal distension",
    "Pain"
  ],
  "Confidence_Level": null
}</td>
            <td class="col-b">{
  "Diagnosis": "Patient has a history of Hepatitis C (HCV), Cirrhosis...",
  "Matched_Graph_Entities": [
    "hcv", "ci", "stension", "pain", "bleeding"
  ],
  "Confidence_Level": 0.8
}</td>
        </tr>
    </table>

</body>
</html>
"""

# HTML file save karna
file_name = "Evaluation_Report.html"
with open(file_name, "w", encoding="utf-8") as file:
    file.write(html_content)

print(f" Magic done! '{file_name}' ban gayi hai.")
print("👉 Apne folder mein ja kar is file par double-click kijiye. Yeh direct browser mein khulegi aur ekdum perfect dikhegi!")