import pandas as pd
import os

csv_path = "../mtsamples.csv" 

try:
    df = pd.read_csv(csv_path)
    # Filter out empty transcriptions
    df = df.dropna(subset=['transcription'])
    
    os.makedirs("test_patients", exist_ok=True)
    
    # Safety check
    num_patients = min(100, len(df))
    
    # Generate 100 test patient files
    for i in range(num_patients):
        text = str(df.iloc[i]['transcription'])
        disease_category = str(df.iloc[i]['medical_specialty']).strip()
        
        with open(f"test_patients/patient_{i+1}.txt", "w") as f:
            f.write(f"Category: {disease_category}\n\nClinical Note:\n{text}")
            
    print(f" Successfully created {num_patients} Patient TXT files in 'test_patients' folder!")
except Exception as e:
    print("Error:", e)