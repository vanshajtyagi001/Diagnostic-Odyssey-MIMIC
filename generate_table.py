from groq import Groq
import os

# --- 1. SETUP ---
api_key = os.environ.get("GROQ_API_KEY") 
client = Groq(api_key=GROQ_API_KEY)
target_model = 'llama-3.3-70b-versatile'

# --- 2. THE GRAPH CONTEXT (APPROACH B) ---
# We use the extracted graph entities for Patient 10000032-DS-21 instead of the raw text.
graph_context = """
Graph Entities Found:
- Patient Node: ID 10000032-DS-21
- Condition Nodes: Hepatitis C (HCV), Cirrhosis, Portal Hypertension, Ascites
- Medication Nodes: ART (Antiretroviral therapy)
- History Nodes: HIV positive, COPD, Bipolar disorder, PTSD
"""

# --- 3. THE 4 DISTINCT PROMPTS ---
prompts = {
    "1. The Zero-Shot Prompt": 
        f"What is the diagnosis based on this data?\n\n{graph_context}",
        
    "2. The Persona Prompt": 
        f"Act as a Senior Clinical Diagnostician. Analyze these graph markers and provide a diagnosis.\n\n{graph_context}",
        
    "3. Chain-of-Thought (CoT) Prompt": 
        f"Review these graph markers. Think step-by-step. First, analyze symptoms. Second, correlate diseases. Finally, provide the most likely diagnosis.\n\n{graph_context}",
        
    "4. Structured Clinical Prompt (PCTF)": 
        f"Act as an Expert Clinical AI. Analyze this data. CRITICAL: Structure your report EXACTLY with these headings: 1. Primary Disease, 2. Co-occurring Conditions, 3. Rare Risks.\n\n{graph_context}"
}

def format_for_table(text):
    """Cleans up the LLM output so it fits perfectly inside a Markdown table cell."""
    # Remove newlines and pipe characters that break Markdown tables
    clean_text = text.replace('\n', ' <br> ').replace('|', '')
    # Truncate to ~250 characters so it fits neatly in a report page
    if len(clean_text) > 250:
        return clean_text[:250] + "... *[truncated for report]*"
    return clean_text

# --- 4. EXECUTE AND GENERATE TABLE ---
print("Generating Report Table via Groq LPUs... Please wait 5 seconds.\n")

# Table Header
print("| Prompt Style | Input Prompt Template | Approach B (Graph Entities -> Llama-3) |")
print("| :--- | :--- | :--- |")

for prompt_name, prompt_text in prompts.items():
    # Call Groq
    response = client.chat.completions.create(
        messages=[{'role': 'user', 'content': prompt_text}],
        model=target_model,
        temperature=0.1
    )
    
    # Clean and truncate the result
    raw_result = response.choices[0].message.content.strip()
    table_ready_result = format_for_table(raw_result)
    
    # Format the prompt template text for the table
    clean_prompt = format_for_table(prompt_text.replace(graph_context, "{graph_data}"))
    
    # Print the table row
    print(f"| **{prompt_name}** | `{clean_prompt}` | {table_ready_result} |")

print("\n[SUCCESS] Table generated! Copy the Markdown table above directly into your report or Notion/Typora.")